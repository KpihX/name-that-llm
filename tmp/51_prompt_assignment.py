"""Exp51 — Prompt-group assignment decision transform on calibrated holdout probs.

Discovery: official train has 150 prompts x 18 models and EVERY prompt has exactly
one passage per model (2699 rows). The APEX SOTA kernel exploits this via
`--sinkhorn 0.30` + `decide_scores()` (soft assignment) / Hungarian exact assignment.
Our local pipeline predicts each row INDEPENDENTLY (argmax of calibrated probs).

Hypothesis: enforcing "each model predicted exactly once per prompt" via
Hungarian / Sinkhorn on the calibrated probs may lift balanced accuracy on the
539-row prompt-disjoint holdout above the 0.480204 baseline.

This is a PURE DECISION TRANSFORM — no calibration/training on holdout labels.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets/outputs"
EPS = 1e-12
TARGET = 0.765
BASELINE = 0.48020434227330777


def balanced_accuracy(y_true, y_pred, n_classes=18):
    recalls = []
    for c in range(n_classes):
        mask = y_true == c
        recalls.append((y_pred[mask] == c).mean() if mask.any() else np.nan)
    return float(np.nanmean(recalls))


def hungarian_assign(Pg):
    """Exact one-to-one assignment on -log(p); scipy handles n_rows<=n_cols
    rectangular matrices (one column left unassigned when a prompt has 17 rows)."""
    cost = -np.log(np.maximum(Pg, EPS))
    r, c = linear_sum_assignment(cost)
    pred = np.empty(Pg.shape[0], dtype=int)
    pred[r] = c
    return pred


def sinkhorn_normalize(Pg, n_iter=100):
    """Sinkhorn-Knopp IPF to uniform marginals: rows sum to 1, cols sum to n/m.
    For square (18x18) this is the classic doubly-stochastic normalization."""
    n, m = Pg.shape
    r_target = np.ones((n, 1))
    c_target = np.full((1, m), n / m)
    Q = np.maximum(Pg.astype(np.float64), EPS)
    for _ in range(n_iter):
        Q = Q * (r_target / (Q.sum(axis=1, keepdims=True) + EPS))
        Q = Q * (c_target / (Q.sum(axis=0, keepdims=True) + EPS))
    return Q


def sinkhorn_assign(Pg, alpha, n_iter=100):
    """apex decide_scores style: (1-a)*log(P) + a*log(Q), then argmax per row."""
    Q = sinkhorn_normalize(Pg, n_iter=n_iter)
    score = (1.0 - alpha) * np.log(np.maximum(Pg, EPS)) + alpha * np.log(np.maximum(Q, EPS))
    return score.argmax(axis=1), Q, score


def main():
    print("=" * 78)
    print("EXP51 — prompt-group assignment decision transform (539-row holdout)")
    print("=" * 78)

    # --- 1. Load canonical leak-free baseline probs (the 0.480204 one) ---
    d = np.load(OUT / "linearsvc_decontam_probs.npz", allow_pickle=True)
    src_name = "linearsvc_decontam_probs__exp28_charwb_lowerF.npz::probs_holdout"
    P = np.load(OUT / "linearsvc_decontam_probs__exp28_charwb_lowerF.npz")["probs_holdout"].astype(
        np.float64
    )
    y = d["y_holdout"].astype(int)
    hold_idx = d["hold_idx"].astype(int)
    labels = [str(x) for x in d["labels"]]
    assert P.shape == (539, 18) and y.shape == (539,)

    base_ba = balanced_accuracy(y, P.argmax(axis=1))
    print(f"[load] probs source        : {src_name}")
    print(f"[load] baseline argmax BA  : {base_ba:.6f} (expect {BASELINE:.6f})")
    assert abs(base_ba - BASELINE) < 1e-4, "baseline mismatch — wrong probs file"

    # --- 2. Map each holdout row -> prompt_id + true model (from official train) ---
    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    sub = train.iloc[hold_idx].reset_index(drop=True)
    prompts = sub["prompt_id"].values
    label2int = {m: i for i, m in enumerate(labels)}
    y_from_train = np.array([label2int[m] for m in sub["model"]])
    assert np.array_equal(y, y_from_train), "y_holdout != train model at hold_idx"

    groups = {}
    for i, p in enumerate(prompts):
        groups.setdefault(p, []).append(i)
    n_prompts = len(groups)
    sizes = {p: len(ix) for p, ix in groups.items()}
    size_counts = Counter_sizes(sizes)
    print(f"[data] holdout rows        : {len(y)} across {n_prompts} prompts")
    print(
        f"[data] rows_per_prompt     : "
        + " + ".join(f"{v} prompts x {k} rows" for k, v in sorted(size_counts.items()))
    )

    # --- 3. Apply transforms GROUP BY GROUP (constraint is per prompt) ---
    preds = {
        "baseline_argmax": P.argmax(axis=1).copy(),
        "hungarian_exact": np.empty(len(y), dtype=int),
        **{
            f"sinkhorn_a{str(a).replace('.', '')}": np.empty(len(y), dtype=int)
            for a in (0.1, 0.3, 0.5, 1.0)
        },
    }
    # store transformed score matrices for the best-method artifact
    sinkhorn_Q_by_alpha = {}
    sinkhorn_S_by_alpha = {}
    for alpha in (0.1, 0.3, 0.5, 1.0):
        sinkhorn_Q_by_alpha[alpha] = np.zeros_like(P)
        sinkhorn_S_by_alpha[alpha] = np.zeros_like(P)

    for p, ix in sorted(groups.items()):
        Pg = P[ix]
        preds["hungarian_exact"][ix] = hungarian_assign(Pg)
        for alpha in (0.1, 0.3, 0.5, 1.0):
            pr, Q, S = sinkhorn_assign(Pg, alpha)
            key = f"sinkhorn_a{str(alpha).replace('.', '')}"
            preds[key][ix] = pr
            sinkhorn_Q_by_alpha[alpha][ix] = Q
            sinkhorn_S_by_alpha[alpha][ix] = S

    # --- 4. Report ABSOLUTE BA on 539 holdout for each method ---
    print()
    print(f"{'method':<22} {'BA':>9} {'delta_vs_base':>14} {'>=0.765?':>9}")
    print("-" * 58)
    results = {}
    for name, pr in preds.items():
        ba = balanced_accuracy(y, pr)
        delta = ba - base_ba
        results[name] = {
            "ba": round(ba, 6),
            "delta_vs_baseline": round(delta, 6),
            "ge_target_0_765": bool(ba >= TARGET),
        }
        flag = "YES" if ba >= TARGET else "no"
        print(f"{name:<22} {ba:>9.6f} {delta:>+14.6f} {flag:>9}")

    best_name = max(results, key=lambda k: results[k]["ba"])
    best_ba = results[best_name]["ba"]
    print("-" * 58)
    print(
        f"[best] method={best_name}  BA={best_ba:.6f}  "
        f"delta={best_ba - base_ba:+.6f}  >=0.765={best_ba >= TARGET}"
    )

    # --- 5. Save best transformed probs artifact + meta ---
    # softmax the best score matrix into a valid probs array (same argmax as preds)
    if best_name == "hungarian_exact":
        # one-hot assignment probs
        best_probs = np.zeros_like(P)
        for i, c in enumerate(preds[best_name]):
            best_probs[i, c] = 1.0
        best_desc = "one-hot Hungarian exact-assignment probs"
    elif best_name == "baseline_argmax":
        best_probs = P.copy()
        best_desc = "unmodified baseline probs"
    else:
        alpha = float(
            best_name.replace("sinkhorn_a", "")[:1] + "." + best_name.replace("sinkhorn_a", "")[1:]
        )
        S = sinkhorn_S_by_alpha[alpha]
        S = S - S.max(axis=1, keepdims=True)
        best_probs = np.exp(S)
        best_probs /= best_probs.sum(axis=1, keepdims=True)
        best_desc = f"softmax((1-a)log(P)+a log(Q)), alpha={alpha}, 100 Sinkhorn iters"
    assert np.array_equal(best_probs.argmax(axis=1), preds[best_name])
    np.save(OUT / "probs_assignment_holdout.npy", best_probs.astype(np.float32))

    meta = {
        "experiment": 51,
        "title": "Prompt-group one-per-model assignment (Hungarian/Sinkhorn) decision transform",
        "hypothesis": (
            "Official train has exactly one passage per model per prompt; "
            "enforcing that constraint on calibrated probs may lift holdout BA "
            "above 0.480204 toward the 0.765 top-3 target."
        ),
        "probs_source": src_name,
        "baseline_ba": round(base_ba, 6),
        "baseline_ba_expected": BASELINE,
        "n_holdout_rows": int(len(y)),
        "n_holdout_prompts": int(n_prompts),
        "prompt_row_sizes": {str(k): v for k, v in sorted(Counter_sizes(sizes).items())},
        "methods": results,
        "best": {
            "method": best_name,
            "ba": best_ba,
            "delta_vs_baseline": round(best_ba - base_ba, 6),
            "ge_target_0_765": bool(best_ba >= TARGET),
        },
        "saved_probs": {
            "path": "assets/outputs/probs_assignment_holdout.npy",
            "shape": list(best_probs.shape),
            "description": best_desc,
            "note": "argmax reproduces the best method's per-row predictions",
        },
        "caveats": [
            "PURE decision transform: NO calibration/training on holdout labels.",
            "Holdout is 30 prompts x ~18 rows, prompt-disjoint from training (539 rows).",
            "One prompt (p002) has 17 rows; Hungarian handles the 17x18 rectangular "
            "cost matrix (one column left unassigned), Sinkhorn uses col target n/m.",
            "Sinkhorn uses 100 IPF iterations to uniform marginals; alpha blends "
            "log(P) with log(Q) per apex decide_scores: (1-a)log P + a log Q.",
            "Hidden test.csv is a 3-row smoke stub with NO prompt_id column; the "
            "one-per-prompt structure of the REAL private test is UNVERIFIED.",
            "If the hidden test is NOT grouped into exactly-one-per-model prompts, "
            "this transform is inapplicable / could hurt. Grouping requires a "
            "prompt_id or equivalent key at inference time.",
        ],
    }
    with open(OUT / "prompt_assignment_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[save] {OUT / 'probs_assignment_holdout.npy'}")
    print(f"[save] {OUT / 'prompt_assignment_meta.json'}")
    print("=" * 78)


def Counter_sizes(sizes):
    from collections import Counter

    return Counter(sizes.values())


if __name__ == "__main__":
    main()
