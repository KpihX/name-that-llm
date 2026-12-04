#!/usr/bin/env python3
"""26_final_robustness.py - Saved-prob-only robustness pass on the deployed calibrator.

NO model retraining, NO embeddings, NO Kaggle push. Uses only saved prob arrays in
assets/outputs/ plus matched-clean labels.

  (a) stratified bootstrap (200 resamples, seed 42) of matched-clean:
      deployed calibrated BA vs baseline BA -> mean delta + 95% percentile CI.
  (b) averaged calibrator: fit logreg_logprobs_class_weight_balanced_innerCV_C on
      several stratified matched-clean splits (42/7/123/2024/999), average the
      calibrators, and report BA (OOF-averaged = leakage-free; full-averaged =
      deployed-style). assets/inputs/external/ holds raw passages only, no aligned
      labelled component-prob matrix, so an external-fit calibrator is not feasible
      without recomputing components -> multiple matched-clean splits are used.
  (c) explicit prior override: subtract log(prior_test) from calibrated log-probs
      for both a uniform prior and the matched-clean empirical prior; sweep the
      correction strength gamma for the empirical prior.

Log is produced by the shell: uv run python tmp/26_final_robustness.py 2>&1 | tee tmp/26_final_robustness.log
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
SEED = 42
N_BOOT = 200
CAL_SEEDS = [42, 7, 123, 2024, 999]
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
MIN_TARGET_BA = 0.765

LINES: list[str] = []


def log(m: str = "") -> None:
    print(m, flush=True)
    LINES.append(m)


def fast_ba(y: np.ndarray, pred: np.ndarray) -> float:
    cm = np.bincount(y * NCLASS + pred, minlength=NCLASS * NCLASS).reshape(NCLASS, NCLASS)
    c = cm.diagonal().astype(float)
    s = cm.sum(1).astype(float)
    r = np.divide(c, s, out=np.zeros(NCLASS), where=s > 0)
    return float(r[s > 0].mean())


def logp(a: np.ndarray) -> np.ndarray:
    return np.log(np.clip(a, EPS, 1.0))


def softmax(X: np.ndarray) -> np.ndarray:
    z = X - X.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def stratified_split(y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    A: list[int] = []
    B: list[int] = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = int(round(len(idx) * 0.5))
        A.extend(idx[:n])
        B.extend(idx[n:])
    return np.array(A), np.array(B)


def inner_cv_C(L: np.ndarray, y: np.ndarray, fit: np.ndarray) -> tuple[float, dict]:
    """Replicates exp24: 3-fold stratified inner CV on the fit half only."""
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    scores: dict[float, float] = {}
    for C in C_GRID:
        ss = []
        for tr, va in skf.split(L[fit], y[fit]):
            clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
            clf.fit(L[fit][tr], y[fit][tr])
            ss.append(fast_ba(y[fit][va], clf.predict_proba(L[fit][va]).argmax(1)))
        scores[C] = float(np.mean(ss))
    best = max(scores, key=scores.get)
    return float(best), scores


def bootstrap_delta(
    y: np.ndarray, probs_a: np.ndarray, probs_b: np.ndarray, seed: int, n: int
) -> dict:
    """Stratified bootstrap of BA(probs_b) - BA(probs_a) over identical resamples."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    counts = [np.where(y == c)[0] for c in classes]
    ba_a: list[float] = []
    ba_b: list[float] = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in counts])
        ba_a.append(fast_ba(y[idx], probs_a[idx].argmax(1)))
        ba_b.append(fast_ba(y[idx], probs_b[idx].argmax(1)))
    a = np.asarray(ba_a)
    b = np.asarray(ba_b)
    d = b - a
    ci = lambda z: [float(np.percentile(z, 2.5)), float(np.percentile(z, 97.5))]
    return {
        "a_ba_mean": float(a.mean()),
        "a_ba_ci95": ci(a),
        "b_ba_mean": float(b.mean()),
        "b_ba_ci95": ci(b),
        "delta_mean": float(d.mean()),
        "delta_ci95": ci(d),
        "delta_positive_frac": float((d > 0).mean()),
        "delta_point": fast_ba(y, probs_b.argmax(1)) - fast_ba(y, probs_a.argmax(1)),
        "n_resamples": n,
        "seed": seed,
    }


def main() -> None:
    le = LabelEncoder().fit(pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")["model"])
    m = pd.read_parquet(ROOT / "assets/inputs/matched_clean/nlm_matched_clean.parquet")
    y = le.transform(m["model"].tolist())
    prior = np.bincount(y, minlength=NCLASS).astype(float) / len(y)

    base = np.load(OUT / "probs_best_blend_matched.npy")
    cal = np.load(OUT / "probs_best_calibrated_matched.npy")
    L = logp(base)
    base_ba = fast_ba(y, base.argmax(1))
    cal_ba = fast_ba(y, cal.argmax(1))
    log("=== 26 — final saved-prob robustness ===")
    log(
        f"matched-clean n={len(y)} classes={NCLASS} | base BA={base_ba:.6f} | deployed calibrated BA={cal_ba:.6f}"
    )
    log(
        f"external/ holds raw passages only (no aligned labelled component-prob matrix) -> "
        f"external-fit calibrator NOT feasible under saved-probs-only; using multiple matched-clean splits."
    )

    # ---------- (a) stratified bootstrap: deployed calibrated vs baseline ----------
    log(
        "\n=== (a) Stratified bootstrap (200 resamples, seed=42): deployed calibrated vs baseline ==="
    )
    bt = bootstrap_delta(y, base, cal, SEED, N_BOOT)
    log(
        f"  baseline   BA mean={bt['a_ba_mean']:.6f} 95%CI=[{bt['a_ba_ci95'][0]:.6f}, {bt['a_ba_ci95'][1]:.6f}]"
    )
    log(
        f"  calibrated BA mean={bt['b_ba_mean']:.6f} 95%CI=[{bt['b_ba_ci95'][0]:.6f}, {bt['b_ba_ci95'][1]:.6f}]"
    )
    log(
        f"  DELTA mean={bt['delta_mean']:+.6f} 95%CI=[{bt['delta_ci95'][0]:+.6f}, {bt['delta_ci95'][1]:+.6f}] "
        f"| point delta={bt['delta_point']:+.6f} | P(delta>0)={bt['delta_positive_frac']:.3f}"
    )
    log(
        "  CAVEAT: deployed calibrator was fit on matched-clean (in-sample for part of it); "
        "this bootstrap measures stability of the artifact, not clean generalization."
    )

    # ---------- (b) averaged calibrator over multiple matched-clean splits ----------
    log("\n=== (b) Averaged calibrator over multiple matched-clean splits ===")
    oof_sum = np.zeros_like(base, dtype=float)
    fullA_sum = np.zeros_like(base, dtype=float)
    both_sum = np.zeros_like(base, dtype=float)
    oof_list: list[np.ndarray] = []
    per_seed: list[dict] = []
    for seed in CAL_SEEDS:
        A, B = stratified_split(y, seed)
        cA, _ = inner_cv_C(L, y, A)
        cB, _ = inner_cv_C(L, y, B)
        pA = (
            LogisticRegression(C=cA, max_iter=2000, class_weight="balanced")
            .fit(L[A], y[A])
            .predict_proba(L)
        )
        pB = (
            LogisticRegression(C=cB, max_iter=2000, class_weight="balanced")
            .fit(L[B], y[B])
            .predict_proba(L)
        )
        oof = np.empty_like(base, dtype=float)
        oof[A] = pB[A]
        oof[B] = pA[B]
        oof_list.append(oof)
        oof_sum += oof
        fullA_sum += pA
        both_sum += 0.5 * (pA + pB)
        row = {
            "seed": int(seed),
            "C_A": cA,
            "C_B": cB,
            "fitA_evalB_ba": fast_ba(y[B], pA[B].argmax(1)),
            "fitB_evalA_ba": fast_ba(y[A], pB[A].argmax(1)),
        }
        per_seed.append(row)
        log(
            f"  seed={seed:<5d} C_A={cA:<5g} C_B={cB:<5g} "
            f"A->B BA={row['fitA_evalB_ba']:.6f} | B->A BA={row['fitB_evalA_ba']:.6f}"
        )
    oof_avg = oof_sum / len(CAL_SEEDS)
    fullA_avg = fullA_sum / len(CAL_SEEDS)
    both_avg = both_sum / len(CAL_SEEDS)
    cross_mean = float(
        np.mean([r["fitA_evalB_ba"] for r in per_seed] + [r["fitB_evalA_ba"] for r in per_seed])
    )
    oof_ba = fast_ba(y, oof_avg.argmax(1))
    fullA_ba = fast_ba(y, fullA_avg.argmax(1))
    both_ba = fast_ba(y, both_avg.argmax(1))
    log(f"  mean cross-half BA (all seeds) = {cross_mean:.6f}")
    log(
        f"  OOF-AVERAGED calibrator BA (leakage-free) = {oof_ba:.6f} "
        f"(delta vs base {oof_ba - base_ba:+.6f}) | >= {MIN_TARGET_BA}: {oof_ba >= MIN_TARGET_BA}"
    )
    log(
        f"  FULL-AVERAGED calibrator BA (A-fit, deployed-style) = {fullA_ba:.6f} "
        f"| >= {MIN_TARGET_BA}: {fullA_ba >= MIN_TARGET_BA}"
    )
    log(
        f"  FULL-AVERAGED calibrator BA (all calibrators) = {both_ba:.6f} "
        f"| >= {MIN_TARGET_BA}: {both_ba >= MIN_TARGET_BA}"
    )

    log("\n  (a2) Leakage-free bootstrap: OOF-averaged calibrator vs baseline")
    bt_oof = bootstrap_delta(y, base, oof_avg, SEED, N_BOOT)
    log(
        f"    DELTA mean={bt_oof['delta_mean']:+.6f} 95%CI=[{bt_oof['delta_ci95'][0]:+.6f}, "
        f"{bt_oof['delta_ci95'][1]:+.6f}] | point delta={bt_oof['delta_point']:+.6f} "
        f"| P(delta>0)={bt_oof['delta_positive_frac']:.3f}"
    )

    # ---------- (c) explicit prior override ----------
    log("\n=== (c) Explicit prior override on calibrated log-probs ===")
    Lcal = logp(cal)
    prior_u = np.full(NCLASS, 1.0 / NCLASS)
    adj_u = softmax(Lcal - np.log(prior_u)[None, :])
    ba_u = fast_ba(y, adj_u.argmax(1))
    agree_u = float((adj_u.argmax(1) == cal.argmax(1)).mean())
    log(
        f"  uniform prior (1/18): BA={ba_u:.6f} | argmax agreement with deployed cal={agree_u:.6f} "
        "(uniform offset is argmax-invariant -> no change, as expected)"
    )

    adj_e = softmax(Lcal - np.log(prior)[None, :])
    ba_e = fast_ba(y, adj_e.argmax(1))
    log(
        f"  matched-clean empirical prior (gamma=1): BA={ba_e:.6f} (delta vs deployed {ba_e - cal_ba:+.6f})"
    )

    sweep: dict[str, float] = {}
    for g in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]:
        sg = fast_ba(y, softmax(Lcal - g * np.log(prior)[None, :]).argmax(1))
        sweep[str(g)] = sg
        log(f"    empirical-prior gamma={g:<4g}: BA={sg:.6f}")
    oof_e = fast_ba(y, softmax(logp(oof_avg) - np.log(prior)[None, :]).argmax(1))
    log(
        f"  OOF-averaged + empirical prior (gamma=1): BA={oof_e:.6f} (vs OOF-averaged {oof_ba:.6f})"
    )
    log(
        "  NOTE: the deployed calibrator already uses class_weight='balanced' (uniform target); "
        "subtracting log(empirical prior) at gamma=1 applies a SECOND prior correction and can "
        "over-correct toward rare classes. Uniform prior leaves argmax unchanged by construction."
    )

    # ---------- summary + meta ----------
    log("\n=== SUMMARY ===")
    log(
        f"deployed calibrated proxy BA = {cal_ba:.6f}; bootstrap delta {bt['delta_mean']:+.6f} "
        f"95%CI [{bt['delta_ci95'][0]:+.6f}, {bt['delta_ci95'][1]:+.6f}]"
    )
    log(
        f"averaged calibrator BA = OOF {oof_ba:.6f} / full-A {fullA_ba:.6f} / full-all {both_ba:.6f} "
        f"| all >= {MIN_TARGET_BA}: {min(oof_ba, fullA_ba, both_ba) >= MIN_TARGET_BA}"
    )
    log(
        f"prior override: uniform {ba_u:.6f} (no change) | empirical {ba_e:.6f} | OOF+empirical {oof_e:.6f}"
    )
    log("Kaggle push/submission NOT done — requires KpihX explicit green light.")

    meta = {
        "script": "26_final_robustness",
        "seed": SEED,
        "n_bootstrap": N_BOOT,
        "n_matched": int(len(y)),
        "baseline_full_ba": base_ba,
        "deployed_calibrated_full_ba": cal_ba,
        "min_target_ba": MIN_TARGET_BA,
        "bootstrap_deployed_vs_base": bt,
        "external_calibrator_feasibility": (
            "assets/inputs/external/ contains raw passages/calls only, no aligned labelled "
            "component-prob matrix; fitting an external-derived calibrator would require "
            "recomputing components (forbidden: saved-probs-only). Used multiple matched-clean "
            "stratified splits with inner-CV balanced-logreg calibrators and averaged them."
        ),
        "averaged_calibrator": {
            "seeds": [int(s) for s in CAL_SEEDS],
            "per_seed": per_seed,
            "cross_half_mean_ba": cross_mean,
            "oof_averaged_full_ba": oof_ba,
            "full_averaged_A_fit_ba": fullA_ba,
            "full_averaged_all_calibrators_ba": both_ba,
            "ge_0_765": {
                "oof_averaged": bool(oof_ba >= MIN_TARGET_BA),
                "full_averaged_A_fit": bool(fullA_ba >= MIN_TARGET_BA),
                "full_averaged_all": bool(both_ba >= MIN_TARGET_BA),
            },
        },
        "bootstrap_oof_vs_base": bt_oof,
        "prior_override": {
            "uniform_prior_ba": ba_u,
            "uniform_argmax_agreement_with_deployed": agree_u,
            "matched_clean_empirical_prior_ba_gamma1": ba_e,
            "empirical_prior_gamma_sweep": sweep,
            "oof_averaged_empirical_prior_ba_gamma1": oof_e,
            "note": (
                "Deployed calibrator already targets a uniform prior via class_weight='balanced'; "
                "subtracting log(empirical prior) at gamma=1 is a second correction and can "
                "over-correct toward rare classes. Uniform prior is argmax-invariant."
            ),
        },
        "caveats": [
            "Deployed calibrator was fit on matched-clean (in-sample for part of it): bootstrap (a) measures stability, not clean generalization.",
            "OOF-averaged calibrator is leakage-free w.r.t. matched-clean labels, but matched-clean is a proxy; official-test distribution shift remains.",
            "svc_prefit/bank components are prefit-contaminated (exp25); not re-evaluated here (saved base/cal probs only).",
            "Prior override assumes the target test prior; official test is ~balanced per prompt, so uniform is the matched assumption.",
            "No Kaggle push or submission performed.",
        ],
    }
    (OUT / "probs_final_robustness_meta.json").write_text(json.dumps(meta, indent=2))
    log(f"Saved meta -> {OUT / 'probs_final_robustness_meta.json'}")


if __name__ == "__main__":
    main()
