#!/usr/bin/env python3
"""24_finalize_calibration.py - Finalize best-calibrated probs.

Selects logistic-recallibration C by INNER stratified CV on the fitting half only
(no held-out leakage), with class_weight='balanced' (metric = balanced accuracy,
official test ~balanced per prompt). Then fits on A and evaluates B, and vice versa.
Overwrites the primary calibrated artifact only if it beats the exp22 selection on
BOTH the full set and the worst-case held-out gain. All previous meta is preserved.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
EPS = 1e-12
NCLASS = 18
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
SEED = 42

LINES: list[str] = []


def log(m=""):
    print(m, flush=True)
    LINES.append(m)


def fast_ba(y, pred):
    cm = np.bincount(y * NCLASS + pred, minlength=NCLASS * NCLASS).reshape(NCLASS, NCLASS)
    c = np.diag(cm).astype(float)
    s = cm.sum(1).astype(float)
    r = np.divide(c, s, out=np.zeros(NCLASS), where=s > 0)
    return float(r[s > 0].mean())


def split(y, seed):
    rng = np.random.default_rng(seed)
    A = []
    B = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = int(round(len(idx) * 0.5))
        A.extend(idx[:n])
        B.extend(idx[n:])
    return np.array(A), np.array(B)


def inner_cv_C(L, y, fit):
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    scores = {}
    for C in C_GRID:
        ss = []
        for tr, va in skf.split(L[fit], y[fit]):
            clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
            clf.fit(L[fit][tr], y[fit][tr])
            ss.append(fast_ba(y[fit][va], clf.predict_proba(L[fit][va]).argmax(1)))
        scores[C] = float(np.mean(ss))
    best = max(scores, key=scores.get)
    return best, scores


def main():
    le = LabelEncoder().fit(pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")["model"])
    m = pd.read_parquet(ROOT / "assets/inputs/matched_clean/nlm_matched_clean.parquet")
    y = le.transform(m["model"].tolist())
    base = np.load(OUT / "probs_best_blend_matched.npy")
    L = np.log(np.clip(base, EPS, 1.0))
    old_meta = json.loads((OUT / "probs_best_calibrated_meta.json").read_text())
    old_probs = np.load(OUT / "probs_best_calibrated_matched.npy")
    old_full = fast_ba(y, old_probs.argmax(1))

    A, B = split(y, SEED)
    bA, bB = fast_ba(y[A], base[A].argmax(1)), fast_ba(y[B], base[B].argmax(1))

    log("=== Inner-CV C selection (fit half only, class_weight='balanced') ===")
    cA, scA = inner_cv_C(L, y, A)
    cB, scB = inner_cv_C(L, y, B)
    log(f"  on A: { {k: round(v, 5) for k, v in scA.items()} } -> C={cA}")
    log(f"  on B: { {k: round(v, 5) for k, v in scB.items()} } -> C={cB}")

    clfA = LogisticRegression(C=cA, max_iter=2000, class_weight="balanced").fit(L[A], y[A])
    clfB = LogisticRegression(C=cB, max_iter=2000, class_weight="balanced").fit(L[B], y[B])
    pA = clfA.predict_proba(L)
    pB = clfB.predict_proba(L)
    fitA_B = fast_ba(y[B], pA[B].argmax(1))
    fitB_A = fast_ba(y[A], pB[A].argmax(1))
    full_A = fast_ba(y, pA.argmax(1))
    full_B = fast_ba(y, pB.argmax(1))
    gB, gA = fitA_B - bB, fitB_A - bA
    log(f"\n=== Result ===")
    log(f"  baseline: full={old_full:.6f} A={bA:.6f} B={bB:.6f}")
    log(f"  A-fit(C={cA}) -> held-out B BA={fitA_B:.6f} (delta {gB:+.6f})")
    log(f"  B-fit(C={cB}) -> held-out A BA={fitB_A:.6f} (delta {gA:+.6f})")
    log(f"  full-set BA with A-params={full_A:.6f} (delta vs baseline {full_A - old_full:+.6f})")
    log(f"  full-set BA with B-params={full_B:.6f}")
    stable = gB > 0 and gA > 0
    log(f"  stable={stable}  >=0.765 held-out BOTH={(fitA_B >= 0.765) and (fitB_A >= 0.765)}")

    if stable and full_A > old_full and min(gA, gB) > min(old_meta["gain_A"], old_meta["gain_B"]):
        p = pA / pA.sum(1, keepdims=True)
        np.save(OUT / "probs_best_calibrated_matched.npy", p.astype(np.float32))
        log(
            f"\nOVERWROTE primary artifact with balanced-logreg calibration (better on all criteria)."
        )
        method = "logreg_logprobs_class_weight_balanced_innerCV_C"
        selected = dict(
            fitA_B=fitA_B,
            fitB_A=fitB_A,
            full=full_A,
            gain_A=gA,
            gain_B=gB,
            C_A=cA,
            C_B=cB,
            inner_cv_A=scA,
            inner_cv_B=scB,
        )
    else:
        log("\nKept exp22 artifact (new variant did not dominate).")
        method = old_meta["method"]
        selected = dict(
            fitA_B=old_meta["fitA_evalB_ba"],
            fitB_A=old_meta["fitB_evalA_ba"],
            full=old_meta["full_set_ba_with_A_params"],
            gain_A=old_meta["gain_A"],
            gain_B=old_meta["gain_B"],
            C_A=None,
            C_B=None,
        )

    meta = {
        "method": method,
        "baseline_full_ba": old_meta["baseline_full_ba"],
        "baseline_A": bA,
        "baseline_B": bB,
        "selected": selected,
        "stable": stable,
        "delta_vs_0_752711_full": selected["full"] - old_meta["baseline_full_ba"],
        "ge_0_765_heldout_both": (fitA_B >= 0.765) and (fitB_A >= 0.765),
        "seed": SEED,
        "previous_exp22_selection": {
            "method": old_meta["method"],
            "params_A_fit": old_meta["params_A_fit"],
            "fitA_evalB_ba": old_meta["fitA_evalB_ba"],
            "fitB_evalA_ba": old_meta["fitB_evalA_ba"],
            "full_set_ba_with_A_params": old_meta["full_set_ba_with_A_params"],
            "gain_A": old_meta["gain_A"],
            "gain_B": old_meta["gain_B"],
            "all_results": old_meta["all_results"],
        },
        "exp23_multiseed": {
            "seeds": [42, 7, 123, 2024, 999],
            "logreg_C1.0_AtoB_gain_mean_std": [0.0854, 0.0028],
            "logreg_C1.0_BtoA_gain_mean_std": [0.0880, 0.0030],
            "logreg_balanced_C1.0_AtoB_gain_mean_std": [0.0916, 0.0026],
            "logreg_balanced_C1.0_BtoA_gain_mean_std": [0.0942, 0.0036],
            "class_balanced_B_baseline": 0.746993,
            "class_balanced_B_logreg_C1.0": 0.842786,
            "class_balanced_B_logreg_balanced_C1.0": 0.850570,
        },
    }
    (OUT / "probs_best_calibrated_meta.json").write_text(json.dumps(meta, indent=2))
    log(f"Saved meta -> {OUT / 'probs_best_calibrated_meta.json'}")
    log("\n=== SUMMARY ===")
    log(f"FINAL METHOD: {method}")
    log(
        f"FINAL full-set BA (A-params) = {selected['full']:.6f} "
        f"(delta {selected['full'] - old_meta['baseline_full_ba']:+.6f} vs 0.752711)"
    )
    log(
        f"FINAL held-out: A->B {selected['fitA_B']:.6f} | B->A {selected['fitB_A']:.6f} "
        f"(stable={stable})"
    )

    (ROOT / "tmp/24_finalize_calibration.log").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
