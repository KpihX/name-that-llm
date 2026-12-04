#!/usr/bin/env python3
"""29_prior_intercept_sweep.py - Test the "over-predicts gpt-5.6-luna" hypothesis.

Saved-prob-only, ZERO model retraining. Work in log space and sweep a bounded
per-class intercept delta (gamma_c) added to the calibrated log-probs before
argmax. Tune gammas on one stratified half (seed 42), evaluate on the other,
and vice versa. A gain is "stable" only if it is positive on BOTH A->B and B->A.

No Kaggle push / submission. No edits to any existing file. Inputs read-only.

Inputs (read-only):
  assets/outputs/probs_best_calibrated_matched.npy  (24443x18, BA 0.847966)
  assets/inputs/matched_clean/nlm_matched_clean.parquet  (column `model`)
  canonical labels = LabelEncoder fit on train.csv `model`.

Outputs (new files only):
  tmp/29_prior_intercept_sweep.log                 (via shell tee)
  assets/outputs/probs_prior_sweep_matched.npy     (best stable probs, A-fitted gammas)
  assets/outputs/probs_prior_sweep_meta.json       (method / gammas / BA / deltas)

Run:
  uv run python tmp/29_prior_intercept_sweep.py 2>&1 | tee tmp/29_prior_intercept_sweep.log
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
NCLASS = 18
EPS = 1e-12
SEED = 42
GRID = np.round(np.arange(-0.5, 0.5001, 0.05), 4)  # |gamma| <= 0.5
BASELINE_BA = 0.8479657340274781
TARGET_BA = 0.765  # ">= top-3" gate from AGENTS.md

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
le = LabelEncoder().fit(pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")["model"])
CLASSES = list(le.classes_)
CIDX = {name: i for i, name in enumerate(CLASSES)}
m = pd.read_parquet(ROOT / "assets/inputs/matched_clean/nlm_matched_clean.parquet")
y = le.transform(m["model"].tolist())

CAL = np.load(OUT / "probs_best_calibrated_matched.npy")
assert CAL.shape == (len(y), NCLASS), (CAL.shape, len(y))
LOGITS = np.log(np.clip(CAL, EPS, 1.0))  # work in log space; argmax invariant to softmax


def balanced_accuracy(y_true: np.ndarray, logits: np.ndarray, g: np.ndarray) -> float:
    """BA of argmax(logits + g) on the given rows. (softmax would not change argmax.)"""
    pred = (logits + g).argmax(1)
    cm = np.bincount(y_true * NCLASS + pred, minlength=NCLASS * NCLASS).reshape(NCLASS, NCLASS)
    diag = cm.diagonal().astype(float)
    sup = cm.sum(1).astype(float)
    rec = np.divide(diag, sup, out=np.zeros(NCLASS), where=sup > 0)
    return float(rec[sup > 0].mean())


def stratified_split(labels: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Same split as exp24/25: per-class shuffle, round(n*0.5), seed fixed."""
    rng = np.random.default_rng(seed)
    A: list[int] = []
    B: list[int] = []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n = int(round(len(idx) * 0.5))
        A.extend(idx[:n])
        B.extend(idx[n:])
    return np.array(A), np.array(B)


def coordinate_search(
    y_fit: np.ndarray, logits_fit: np.ndarray, coords: list[int], passes: int = 2
) -> np.ndarray:
    """Greedy coordinate search on the FIT half only.

    For each class coordinate, scan GRID and keep the gamma maximizing fit-half
    BA. Ties (BA equal to 1e-12) break toward the smaller |gamma| as a light
    anti-overfit regularizer. Gammas stay bounded by the grid (|gamma|<=0.5).
    """
    g = np.zeros(NCLASS)
    for _ in range(passes):
        changed = False
        for c in coords:
            best_ba = -1.0
            best_gamma = 0.0
            for cand in GRID:
                g[c] = cand
                ba = balanced_accuracy(y_fit, logits_fit, g)
                if (ba > best_ba + 1e-12) or (
                    abs(ba - best_ba) <= 1e-12 and abs(cand) < abs(best_gamma)
                ):
                    best_ba, best_gamma = ba, float(cand)
            g[c] = best_gamma
            changed |= abs(best_gamma) > 1e-12
        if not changed:
            break
    return g


def gammas_dict(g: np.ndarray) -> dict[str, float]:
    return {CLASSES[i]: round(float(g[i]), 4) for i in range(NCLASS) if abs(g[i]) > 1e-12}


def sec(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ---------------------------------------------------------------------------
# Setup / headline
# ---------------------------------------------------------------------------
A, B = stratified_split(y, SEED)
full_ba_zeros = balanced_accuracy(y, LOGITS, np.zeros(NCLASS))
base_A = balanced_accuracy(y[A], LOGITS[A], np.zeros(NCLASS))
base_B = balanced_accuracy(y[B], LOGITS[B], np.zeros(NCLASS))
assert abs(full_ba_zeros - BASELINE_BA) < 1e-9, (full_ba_zeros, BASELINE_BA)

sec("0. SETUP / HEADLINE")
print(f"rows={len(y)}  classes={NCLASS}  seed={SEED}")
print(f"full-set calibrated BA (reproduced) = {full_ba_zeros:.6f}")
print(f"half A n={len(A)}  BA_A(gamma=0)={base_A:.6f}")
print(f"half B n={len(B)}  BA_B(gamma=0)={base_B:.6f}")
print(f"grid = {GRID.tolist()}")
print("target gate (>= top-3 proxy) =", TARGET_BA)

# ---------------------------------------------------------------------------
# (a) single-class luna: scan gamma on BOTH halves to test the SIGN
# ---------------------------------------------------------------------------
sec("1a. SINGLE-CLASS SWEEP: gpt-5.6-luna (sign test, no fitting)")
print(f"{'gamma_luna':>11}{'BA_A':>10}{'BA_B':>10}")
luna_curve = []
for gval in GRID:
    g = np.zeros(NCLASS)
    g[CIDX["gpt-5.6-luna"]] = gval
    ba_a = balanced_accuracy(y[A], LOGITS[A], g)
    ba_b = balanced_accuracy(y[B], LOGITS[B], g)
    luna_curve.append((float(gval), ba_a, ba_b))
    print(f"{gval:>11.2f}{ba_a:>10.6f}{ba_b:>10.6f}")
gA_luna = max(luna_curve, key=lambda t: t[1])
gB_luna = max(luna_curve, key=lambda t: t[2])
# tie-break toward smaller |gamma| for the chosen fit-half gamma
fit_on_A_luna = min(
    [t for t in luna_curve if abs(t[1] - gA_luna[1]) <= 1e-12], key=lambda t: abs(t[0])
)[0]
fit_on_B_luna = min(
    [t for t in luna_curve if abs(t[2] - gB_luna[2]) <= 1e-12], key=lambda t: abs(t[0])
)[0]
print(f"A-fitted gamma_luna = {fit_on_A_luna:+.2f} (BA_A={max(t[1] for t in luna_curve):.6f})")
print(f"B-fitted gamma_luna = {fit_on_B_luna:+.2f} (BA_B={max(t[2] for t in luna_curve):.6f})")
print("sign test: negative gamma = suppress luna; positive = boost luna")

# ---------------------------------------------------------------------------
# (b-d) group variants: greedy coordinate search, fit on A and on B
# ---------------------------------------------------------------------------
VARIANTS = {
    "luna_only": {
        "desc": "single gpt-5.6-luna intercept (grid search, 1 pass)",
        "coords": [CIDX["gpt-5.6-luna"]],
        "passes": 1,
    },
    "gpt_5_6_flavors": {
        "desc": "gpt-5.6 luna/sol/terra group (greedy coords)",
        "coords": [CIDX["gpt-5.6-luna"], CIDX["gpt-5.6-sol"], CIDX["gpt-5.6-terra"]],
        "passes": 2,
    },
    "gemini_flash_trio": {
        "desc": "gemini 3.6/3.7/3.8 flash group (greedy coords)",
        "coords": [CIDX["gemini-3.6-flash"], CIDX["gemini-3.7-flash"], CIDX["gemini-3.8-flash"]],
        "passes": 2,
    },
    "luna_plus_gemini": {
        "desc": "luna + gemini 3.6/3.7/3.8 flash combined (greedy coords)",
        "coords": [
            CIDX["gpt-5.6-luna"],
            CIDX["gemini-3.6-flash"],
            CIDX["gemini-3.7-flash"],
            CIDX["gemini-3.8-flash"],
        ],
        "passes": 2,
    },
}

results: dict[str, dict] = {}
sec("2. GROUP VARIANTS - fit on A -> eval B, fit on B -> eval A, full-set w/ A-fitted")
for name, spec in VARIANTS.items():
    gA = coordinate_search(y[A], LOGITS[A], spec["coords"], spec["passes"])
    gB = coordinate_search(y[B], LOGITS[B], spec["coords"], spec["passes"])

    ba_AB = balanced_accuracy(y[B], LOGITS[B], gA)  # A-fitted, held-out B
    ba_BA = balanced_accuracy(y[A], LOGITS[A], gB)  # B-fitted, held-out A
    d_AB = ba_AB - base_B
    d_BA = ba_BA - base_A

    ba_full_A = balanced_accuracy(y, LOGITS, gA)  # full set, A-fitted params
    ba_full_B = balanced_accuracy(y, LOGITS, gB)  # full set, B-fitted params
    d_full_A = ba_full_A - BASELINE_BA
    d_full_B = ba_full_B - BASELINE_BA

    stable = bool(d_AB > 0 and d_BA > 0)
    worst = min(d_AB, d_BA)
    results[name] = {
        "desc": spec["desc"],
        "coords": [CLASSES[c] for c in spec["coords"]],
        "passes": spec["passes"],
        "gammas_A": gammas_dict(gA),
        "gammas_B": gammas_dict(gB),
        "gamma_vector_A": [round(float(v), 4) for v in gA],
        "gamma_vector_B": [round(float(v), 4) for v in gB],
        "ba_AB": ba_AB,
        "delta_AB": d_AB,
        "ba_BA": ba_BA,
        "delta_BA": d_BA,
        "ba_full_A_fitted": ba_full_A,
        "delta_full_A_fitted": d_full_A,
        "ba_full_B_fitted": ba_full_B,
        "delta_full_B_fitted": d_full_B,
        "worst_heldout_delta": worst,
        "stable": stable,
    }
    print(f"\n[{name}] {spec['desc']}")
    print(f"  coords       : {results[name]['coords']}")
    print(f"  gammas A-fit : {gammas_dict(gA)}")
    print(f"  gammas B-fit : {gammas_dict(gB)}")
    print(f"  A->B: BA_B={ba_AB:.6f}  delta_AB={d_AB:+.6f}")
    print(f"  B->A: BA_A={ba_BA:.6f}  delta_BA={d_BA:+.6f}")
    print(f"  full (A-fit): BA={ba_full_A:.6f}  delta_vs_0.847966={d_full_A:+.6f}")
    print(f"  full (B-fit): BA={ba_full_B:.6f}  delta_vs_0.847966={d_full_B:+.6f}")
    print(f"  stable(>0 on BOTH) = {stable}   worst held-out delta = {worst:+.6f}")

# ---------------------------------------------------------------------------
# 3. Select best STABLE variant (robust = max worst-case held-out gain)
# ---------------------------------------------------------------------------
sec("3. SELECTION (best stable by worst-case held-out delta)")
stable_names = [n for n, r in results.items() if r["stable"]]
print("stable variants:", stable_names if stable_names else "NONE")
pool = stable_names if stable_names else list(results)
best_name = max(
    pool, key=lambda n: (results[n]["worst_heldout_delta"], results[n]["delta_full_A_fitted"])
)
best = results[best_name]
print(f"selected = '{best_name}'  (worst held-out delta {best['worst_heldout_delta']:+.6f})")

# ---------------------------------------------------------------------------
# 4. Save best stable probs (A-fitted gammas applied to full set) + meta
# ---------------------------------------------------------------------------
g_best_A = np.array(best["gamma_vector_A"], dtype=float)
adj = LOGITS + g_best_A
adj -= adj.max(axis=1, keepdims=True)
probs = np.exp(adj)
probs /= probs.sum(axis=1, keepdims=True)
probs_path = OUT / "probs_prior_sweep_matched.npy"
np.save(probs_path, probs)
saved_ba = balanced_accuracy(y, LOGITS, g_best_A)
assert abs(saved_ba - best["ba_full_A_fitted"]) < 1e-9

meta = {
    "method": (
        "Saved-prob-only log-space per-class intercept sweep; "
        "logits=log(p+1e-12), add bounded gamma_c, argmax. "
        "Gammas tuned by greedy coordinate search on one stratified half "
        "(seed 42, per-class shuffle, round(n/2)); held-out eval on the other "
        "half and vice versa. Gain counts only if positive on BOTH A->B and B->A. "
        "Tie-break toward smaller |gamma|; |gamma|<=0.5; passes<=2."
    ),
    "inputs": {
        "probs": "assets/outputs/probs_best_calibrated_matched.npy",
        "labels": "assets/inputs/matched_clean/nlm_matched_clean.parquet",
        "label_order": "LabelEncoder on train.csv model",
    },
    "classes": CLASSES,
    "seed": SEED,
    "gamma_grid": GRID.tolist(),
    "baseline_ba": BASELINE_BA,
    "base_A": base_A,
    "base_B": base_B,
    "n_A": int(len(A)),
    "n_B": int(len(B)),
    "target_ba": TARGET_BA,
    "luna_single_sign_test": {
        "A_fitted_gamma_luna": fit_on_A_luna,
        "B_fitted_gamma_luna": fit_on_B_luna,
        "curve": [{"gamma": a, "ba_A": b, "ba_B": c} for a, b, c in luna_curve],
    },
    "variants": results,
    "stable_variants": stable_names,
    "selected_variant": best_name,
    "selected_gammas_A": best["gammas_A"],
    "selected_gammas_B": best["gammas_B"],
    "selected_ba_full_A_fitted": saved_ba,
    "selected_delta_vs_baseline": saved_ba - BASELINE_BA,
    "selected_stable": best["stable"],
    "gate_ge_0_765": bool(saved_ba >= TARGET_BA),
    "saved_probs": "assets/outputs/probs_prior_sweep_matched.npy",
}
meta_path = OUT / "probs_prior_sweep_meta.json"
meta_path.write_text(json.dumps(meta, indent=2))
print(f"\nsaved probs -> {probs_path}")
print(f"saved meta  -> {meta_path}")

# ---------------------------------------------------------------------------
# 5. Final summary
# ---------------------------------------------------------------------------
sec("4. FINAL SUMMARY")
print(f"best stable variant      : {best_name}")
print(f"selected gammas (A-fit)  : {best['gammas_A']}")
print(f"A->B delta               : {best['delta_AB']:+.6f} (BA {best['ba_AB']:.6f})")
print(f"B->A delta               : {best['delta_BA']:+.6f} (BA {best['ba_BA']:.6f})")
print(f"full-set BA (A-fitted)   : {saved_ba:.6f}")
print(f"delta vs 0.847966        : {saved_ba - BASELINE_BA:+.6f}")
print(f">= 0.765 still true?     : {saved_ba >= TARGET_BA}")
print(f"A/B consistency (stable) : {best['stable']}")
