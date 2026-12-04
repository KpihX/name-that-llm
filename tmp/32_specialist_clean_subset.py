#!/usr/bin/env python3
"""32_specialist_clean_subset.py - does exp30's GPT-5.6 soft-blend add-on survive
on the LEAKAGE-CLEAN subset defined by exp31?

READ-ONLY on all inputs (saved .npy probs + parquet + clean mask). No retraining.
Only writes its own artifacts:
    assets/outputs/specialist_clean_subset_meta.json
    (log via shell tee: tmp/32_specialist_clean_subset.log)

Method
------
* exp30 saved `probs_gpt56_specialist_matched.npy` = final policy = blend_0.40
  of canonical CAL and a trio-only EXP distribution (w0 = 0.40).  On S rows
  (true-in-trio OR cal-top1-in-trio) P = (1-w0)*CAL + w0*EXP, so
      EXP[S] = (P[S] - (1-w0)*CAL[S]) / w0
  and outside S EXP = 0.  Reconstruction is verified to reproduce P at w0.
* Any blend weight is then policy(w) = normalize((1-w)*CAL + w*EXP), so the
  clean-subset A/B sweep needs no model retraining.
* Stability gate: a weight w>0 is a "stable win" only if the balanced-accuracy
  delta vs w=0 is strictly positive on BOTH halves of a stratified split of the
  clean subset.  Repeated for seeds 42/7/123/2024; a claim needs stability on
  both halves (reported per seed and across seeds).

Run: uv run python tmp/32_specialist_clean_subset.py 2>&1 | tee tmp/32_specialist_clean_subset.log
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
TRIO = ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"]
W0 = 0.40  # exp30 saved blend weight
SEEDS = [42, 7, 123, 2024]
GRID_W = [round(float(w), 2) for w in np.linspace(0.0, 1.0, 21)]  # 0,0.05,...,1.0
EPS = 1e-12


def sec(title: str) -> None:
    print("\n" + "=" * 84)
    print(title)
    print("=" * 84)


def ba(y_true: np.ndarray, pred: np.ndarray) -> float:
    return float(balanced_accuracy_score(y_true, pred))


# ---------------------------------------------------------------------------
sec("0. SETUP / LOAD (read-only)")
CAL = np.load(OUT / "probs_best_calibrated_matched.npy")
P40 = np.load(OUT / "probs_gpt56_specialist_matched.npy")  # exp30 saved blend (w=0.40)
clean = np.load(OUT / "clean_subset_indices.npy").astype(int)
meta31 = json.loads((OUT / "clean_subset_meta.json").read_text())

matched = pd.read_parquet(ROOT / "assets/inputs/matched_clean/nlm_matched_clean.parquet")
official = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
le = LabelEncoder().fit(official["model"])
CLASSES = list(le.classes_)
y = le.transform(matched["model"].tolist())

assert CAL.shape == (len(y), 18) == P40.shape
assert clean.ndim == 1 and len(np.unique(clean)) == len(clean)
assert clean.min() >= 0 and clean.max() < len(y)
print(f"matched rows={len(y)}  CAL={CAL.shape}  P40={P40.shape}")
print(f"clean mask n={len(clean)} (expect 7079)  unique={len(np.unique(clean))}")
print(f"classes (LabelEncoder on official train): {CLASSES}")

trio_idx = [CLASSES.index(t) for t in TRIO]
print(f"trio global indices={trio_idx} -> {TRIO}")

# ---------------------------------------------------------------------------
sec("1. VERIFY CLEAN MASK: SIZE + CLASS COVERAGE")
n_clean = len(clean)
assert n_clean == meta31["clean_subset"]["n_clean"] == 7079
uval, ucnt = np.unique(y[clean], return_counts=True)
per_class_clean = {CLASSES[int(c)]: int(n) for c, n in zip(uval, ucnt)}
meta_pc = meta31["clean_subset"]["per_class_counts"]
coverage_ok = set(per_class_clean) == set(CLASSES)
print(f"n_clean={n_clean}  classes present={len(uval)}/18  full_coverage={coverage_ok}")
print(f"per-class clean counts match exp31 meta: {per_class_clean == meta_pc}")
for c in CLASSES:
    print(f"  {c:<26} clean={per_class_clean.get(c, 0):>4}  (exp31={meta_pc.get(c, 0):>4})")
assert coverage_ok, "clean subset missing classes"

# ---------------------------------------------------------------------------
sec("2. FULL vs CLEAN BA: CALIBRATED BASELINE AND SPECIALIST BLEND w=0.40")
cal_pred = CAL.argmax(1)
p40_pred = P40.argmax(1)
full_ba_cal = ba(y, cal_pred)
full_ba_p40 = ba(y, p40_pred)
clean_ba_cal = ba(y[clean], cal_pred[clean])
clean_ba_p40 = ba(y[clean], p40_pred[clean])
print(
    f"calibrated baseline : full BA={full_ba_cal:.6f} (ref 0.847966)  clean BA={clean_ba_cal:.6f} (exp31 0.834754)"
)
print(
    f"specialist w=0.40   : full BA={full_ba_p40:.6f} (exp30 0.850000)  clean BA={clean_ba_p40:.6f}"
)
print(
    f"blend delta: full={full_ba_p40 - full_ba_cal:+.6f}   clean={clean_ba_p40 - clean_ba_cal:+.6f}"
)
print(
    f"clean accuracy: {(cal_pred[clean] == y[clean]).mean():.6f} -> "
    f"{(p40_pred[clean] == y[clean]).mean():.6f}"
)
assert abs(full_ba_cal - 0.847966) < 2e-3, "CAL full BA mismatch"
assert abs(full_ba_p40 - 0.850000) < 2e-3, "P40 full BA mismatch"

# ---------------------------------------------------------------------------
sec("3. RECONSTRUCT TRIO-ONLY EXP FROM SAVED BLEND (w0=0.40)")
S = np.isin(y, trio_idx) | np.isin(cal_pred, trio_idx)  # exp30's S union
srows = np.where(S)[0]
EXP = np.zeros_like(CAL)
EXP[srows] = (P40[srows] - (1 - W0) * CAL[srows]) / W0
# sanity: EXP on S is a valid trio distribution and reproduces P40 at w0
nontrio = [i for i in range(18) if i not in trio_idx]
exp_nontrio_max = float(np.abs(EXP[srows][:, nontrio]).max())
exp_sum_min = float(EXP[srows].sum(1).min())
exp_sum_max = float(EXP[srows].sum(1).max())
P_repro = (1 - W0) * CAL + W0 * EXP
P_repro /= P_repro.sum(1, keepdims=True)
repro_err = float(np.abs(P_repro - P40).max())
print(
    f"S union rows={S.sum()}  EXP non-trio mass max={exp_nontrio_max:.2e}  "
    f"EXP row-sums=[{exp_sum_min:.6f},{exp_sum_max:.6f}]"
)
print(f"reconstruct P40 at w=0.40: max abs error={repro_err:.2e} (float32 ok)")
assert repro_err < 1e-4 and exp_nontrio_max < 1e-4, "EXP reconstruction failed"

CLEAN_S = clean[np.isin(clean, srows)]  # clean rows touched by blend
print(f"clean rows touched by blend (in S)={len(CLEAN_S)} / {n_clean}")


def policy_probs(w: float) -> np.ndarray:
    if w == 0.0:
        return CAL
    P = (1 - w) * CAL + w * EXP
    rs = P.sum(1, keepdims=True)
    return np.divide(P, rs, out=np.zeros_like(P), where=rs > EPS)


PROBS = {w: policy_probs(w) for w in GRID_W}
PRED = {w: PROBS[w].argmax(1) for w in GRID_W}
assert np.array_equal(PRED[W0], p40_pred), "w=0.40 policy must match saved file"

# ---------------------------------------------------------------------------
sec("4. STRATIFIED A/B SWEEP ON CLEAN SUBSET (seeds 42/7/123/2024)")
# For each seed and weight: delta on each half vs w=0 baseline.
# A "stable win" at w>0 requires delta_A>0 AND delta_B>0.
ab_all: dict[int, dict] = {}
w040_seed_delta = {}
for seed in SEEDS:
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    A_loc, B_loc = next(sss.split(np.zeros(n_clean), y[clean]))
    A_idx, B_idx = clean[A_loc], clean[B_loc]
    dA, dB = {}, {}
    for w in GRID_W:
        predw = PRED[w]
        dA[w] = ba(y[A_idx], predw[A_idx]) - ba(y[A_idx], PRED[0.0][A_idx])
        dB[w] = ba(y[B_idx], predw[B_idx]) - ba(y[B_idx], PRED[0.0][B_idx])
    stable_w = [w for w in GRID_W if w > 0 and dA[w] > 0 and dB[w] > 0]
    best_min = max(stable_w, key=lambda w: min(dA[w], dB[w])) if stable_w else None
    best_sum = max(stable_w, key=lambda w: dA[w] + dB[w]) if stable_w else None
    # exp30-style: tune on A -> eval B, and tune on B -> eval A
    wA = max(GRID_W, key=lambda w: ba(y[A_idx], PRED[w][A_idx]))
    wB = max(GRID_W, key=lambda w: ba(y[B_idx], PRED[w][B_idx]))
    tuneA_evalB = ba(y[B_idx], PRED[wA][B_idx]) - ba(y[B_idx], PRED[0.0][B_idx])
    tuneB_evalA = ba(y[A_idx], PRED[wB][A_idx]) - ba(y[A_idx], PRED[0.0][A_idx])
    w040_seed_delta[seed] = (dA[W0], dB[W0])
    ab_all[seed] = dict(
        n_A=int(len(A_idx)),
        n_B=int(len(B_idx)),
        delta_A={f"{w:.2f}": float(dA[w]) for w in GRID_W},
        delta_B={f"{w:.2f}": float(dB[w]) for w in GRID_W},
        stable_w=stable_w,
        best_stable_by_min=best_min,
        best_stable_by_sum=best_sum,
        tune_on_A_pick_w=wA,
        tuneA_evalB_delta=float(tuneA_evalB),
        tune_on_B_pick_w=wB,
        tuneB_evalA_delta=float(tuneB_evalA),
        tune_both_positive=bool(tuneA_evalB > 0 and tuneB_evalA > 0),
    )
    print(f"seed {seed}: n_A={len(A_idx)} n_B={len(B_idx)}")
    print(
        f"  w=0.40 delta: A={dA[W0]:+.6f}  B={dB[W0]:+.6f}  "
        f"{'BOTH POSITIVE' if dA[W0] > 0 and dB[W0] > 0 else 'NOT both positive'}"
    )
    print(f"  stable w>0 (both halves): {stable_w}")
    print(f"  best stable by min-delta={best_min}, by sum-delta={best_sum}")
    print(
        f"  tune-A({wA:.2f})->B delta={tuneA_evalB:+.6f} | "
        f"tune-B({wB:.2f})->A delta={tuneB_evalA:+.6f} | "
        f"both_positive={tuneA_evalB > 0 and tuneB_evalA > 0}"
    )

# Universal stability: a w>0 stable on both halves in ALL four seeds.
common_stable = set(GRID_W)
for seed in SEEDS:
    common_stable &= set(ab_all[seed]["stable_w"])
common_stable.discard(0.0)
w040_all_seeds_stable = all(a > 0 and b > 0 for a, b in w040_seed_delta.values())
print(f"\nw=0.40 both-positive in ALL seeds: {w040_all_seeds_stable}")
print(f"w>0 stable on both halves in ALL 4 seeds: {sorted(common_stable)}")
any_universal_stable = len(common_stable) > 0

# ---------------------------------------------------------------------------
sec("5. CLASS-LEVEL CHECK ON CLEAN SUBSET (w=0 vs w=0.40)")
p0_clean, p40c_clean = PRED[0.0][clean], PRED[W0][clean]
rec0 = np.bincount(
    y[clean], weights=(p0_clean == y[clean]).astype(float), minlength=18
) / np.bincount(y[clean], minlength=18)
rec40 = np.bincount(
    y[clean], weights=(p40c_clean == y[clean]).astype(float), minlength=18
) / np.bincount(y[clean], minlength=18)
per_class_delta = {}
print(f"{'class':<26}{'rec_w0':>10}{'rec_w40':>10}{'delta':>10}")
for i, cn in enumerate(CLASSES):
    per_class_delta[cn] = float(rec40[i] - rec0[i])
    flag = "  <-- changed" if abs(rec40[i] - rec0[i]) > 1e-12 else ""
    print(f"{cn:<26}{rec0[i]:>10.4f}{rec40[i]:>10.4f}{rec40[i] - rec0[i]:>+10.4f}{flag}")
nontrio_changed = {c: d for c, d in per_class_delta.items() if c not in TRIO and abs(d) > 1e-12}
trio_changed = {c: per_class_delta[c] for c in TRIO}
other15_unchanged = len(nontrio_changed) == 0
print(f"\n'other 15 classes unchanged' claim holds on clean: {other15_unchanged}")
if nontrio_changed:
    print(f"  non-trio classes that changed: {nontrio_changed}")
print(f"trio class recall deltas: {trio_changed}")

# ---------------------------------------------------------------------------
sec("6. INTRA-TRIO CONFUSION ON CLEAN SUBSET (w=0 vs w=0.40)")
mask_true_trio_clean = np.isin(y[clean], trio_idx)


def trio_stats(pred_clean: np.ndarray) -> dict:
    mt = mask_true_trio_clean
    yt = y[clean][mt]
    pr = pred_clean[mt]
    correct_trio = int((pr == yt).sum())
    wrong_trio = int(
        (np.isin(pr, trio_idx) & (pr != yt)).sum()
    )  # predicted a DIFFERENT trio flavor
    predicted_nontrio = int((~np.isin(pr, trio_idx)).sum())
    return dict(
        n_true_trio=int(mt.sum()),
        correct_trio=correct_trio,
        wrong_trio_flavor=wrong_trio,
        predicted_nontrio=predicted_nontrio,
    )


t0 = trio_stats(p0_clean)
t40 = trio_stats(p40c_clean)
print(f"w=0.00 : {t0}")
print(f"w=0.40 : {t40}")
print(
    f"intra-trio WRONG-flavor count: {t0['wrong_trio_flavor']} -> {t40['wrong_trio_flavor']} "
    f"(delta={t40['wrong_trio_flavor'] - t0['wrong_trio_flavor']:+d})"
)
print(f"  [exp30 full-set reference: cal=528 -> final=734, +206]")
print(
    f"correct trio preds: {t0['correct_trio']} -> {t40['correct_trio']} "
    f"(delta={t40['correct_trio'] - t0['correct_trio']:+d})"
)
intra_worse = t40["wrong_trio_flavor"] > t0["wrong_trio_flavor"]

# specialist is intrinsically weaker than calibration on true-trio rows (exp30: 0.58 vs 0.79)
# -> boosting it tends to inflate trio mass rather than genuinely disambiguate.

# 6b. Is the confusion worsening specific to w=0.40, or intrinsic to any boost?
sec("6b. CONFUSION vs BLEND WEIGHT ON CLEAN SUBSET")
confusion_curve = {}
for w in [0.0, 0.10, 0.20, 0.25, 0.30, 0.40]:
    st = trio_stats(PRED[w][clean])
    g = ba(y[clean], PRED[w][clean]) - clean_ba_cal
    confusion_curve[f"{w:.2f}"] = dict(clean_gain=g, **st)
    print(
        f"w={w:.2f}  clean_gain={g:+.6f}  correct_trio={st['correct_trio']:>4}  "
        f"wrong_flavor={st['wrong_trio_flavor']:>4}  predicted_nontrio={st['predicted_nontrio']:>4}"
    )
w_gt0 = [v for k, v in confusion_curve.items() if float(k) > 0]
all_w_worse_confusion = all(
    v["wrong_trio_flavor"] > confusion_curve["0.00"]["wrong_trio_flavor"] for v in w_gt0
)
print(f"every tested w>0 worsens intra-trio confusion vs w=0: {all_w_worse_confusion}")

# ---------------------------------------------------------------------------
sec("7. FINAL VERDICT")
# Gate: a legitimate add-on needs (a) a stable clean gain on BOTH halves
# (ideally across all seeds), (b) no worsening of intra-trio confusion,
# (c) no regression on the other 15 classes.
clean_gain = clean_ba_p40 - clean_ba_cal
strong_stable = any_universal_stable and w040_all_seeds_stable
no_regression = (not intra_worse) and other15_unchanged
if strong_stable and clean_gain > 0 and no_regression:
    verdict = "INTEGRATE"
    reason = (
        "stable clean gain on both halves across all seeds, no intra-trio or non-trio regression"
    )
else:
    verdict = "DROP"
    why = []
    if not w040_all_seeds_stable:
        why.append("w=0.40 not positive on both clean halves in every seed")
    if not any_universal_stable:
        why.append("no w>0 stable on both halves across all 4 seeds")
    if clean_gain <= 0:
        why.append("non-positive clean BA gain")
    if intra_worse:
        why.append("intra-trio confusion worsened")
    if not other15_unchanged:
        why.append("non-trio class regression")
    reason = "; ".join(why) if why else "no stable clean gain"

print(f"clean BA gain at w=0.40 : {clean_gain:+.6f}")
print(f"full BA gain at w=0.40  : {full_ba_p40 - full_ba_cal:+.6f}")
print(f"w=0.40 stable both halves all seeds : {w040_all_seeds_stable}")
print(f"any universally-stable w>0          : {any_universal_stable}")
print(f"intra-trio confusion worsened       : {intra_worse}")
print(f"other-15-classes unchanged          : {other15_unchanged}")
print(f"\n>>> VERDICT: {verdict}  ({reason})")

reason_text = (
    f"{verdict} — exp30's GPT-5.6 soft-blend (w=0.40) gains +{full_ba_p40 - full_ba_cal:.6f} BA on "
    f"full matched-clean but only {clean_gain:+.6f} on the {n_clean}-row leakage-clean subset. "
    f"Stability: w=0.40 positive on both halves in "
    f"{sum(1 for a, b in w040_seed_delta.values() if a > 0 and b > 0)}/{len(SEEDS)} seeds; "
    f"universally-stable w>0 = {sorted(common_stable) if common_stable else 'none'}. "
    f"Intra-trio wrong-flavor count on clean {t0['wrong_trio_flavor']}->{t40['wrong_trio_flavor']} "
    f"({'WORSENED' if intra_worse else 'not worsened'}); every tested w>0 worsens confusion="
    f"{all_w_worse_confusion}; "
    f"other-15-classes unchanged={other15_unchanged}. Cause: {reason}. "
    + (
        "Integrate the w=0.40 blend into the canonical pipeline."
        if verdict == "INTEGRATE"
        else "Drop the add-on from the canonical pipeline; keep calibrated probs unchanged."
    )
)

# ---------------------------------------------------------------------------
sec("8. SAVE META (own artifact)")
meta = dict(
    script="32_specialist_clean_subset.py",
    inputs=dict(
        calibrated="assets/outputs/probs_best_calibrated_matched.npy",
        specialist_blend="assets/outputs/probs_gpt56_specialist_matched.npy",
        clean_mask="assets/outputs/clean_subset_indices.npy",
        clean_meta="assets/outputs/clean_subset_meta.json",
        matched="assets/inputs/matched_clean/nlm_matched_clean.parquet",
    ),
    w0_saved_blend=W0,
    seeds=SEEDS,
    grid_w=GRID_W,
    trio=TRIO,
    clean_mask=dict(
        n_clean=int(n_clean),
        classes_present=len(uval),
        full_coverage=coverage_ok,
        per_class_counts=per_class_clean,
        matches_exp31_meta=per_class_clean == meta_pc,
    ),
    full_vs_clean_ba=dict(
        calibrated_full=full_ba_cal,
        calibrated_clean=clean_ba_cal,
        specialist_w040_full=full_ba_p40,
        specialist_w040_clean=clean_ba_p40,
        blend_delta_full=full_ba_p40 - full_ba_cal,
        blend_delta_clean=clean_ba_p40 - clean_ba_cal,
    ),
    exp_reconstruction=dict(
        S_rows=int(S.sum()),
        exp_nontrio_mass_max=exp_nontrio_max,
        repro_max_abs_err=repro_err,
        clean_rows_touched=int(len(CLEAN_S)),
    ),
    ab_sweep=ab_all,
    stability=dict(
        w040_positive_both_all_seeds=w040_all_seeds_stable,
        universally_stable_w=sorted(common_stable),
        any_universal_stable=any_universal_stable,
    ),
    class_level=dict(
        per_class_recall_delta=per_class_delta,
        trio_delta=trio_changed,
        other15_unchanged=other15_unchanged,
        nontrio_changed=nontrio_changed,
    ),
    intra_trio=dict(
        w0=t0,
        w040=t40,
        wrong_flavor_delta=t40["wrong_trio_flavor"] - t0["wrong_trio_flavor"],
        exp30_full_reference=dict(cal=528, final=734, delta=206),
        worsened=intra_worse,
        confusion_curve=confusion_curve,
        all_tested_w_gt0_worse=all_w_worse_confusion,
    ),
    verdict=dict(
        decision=verdict,
        reason=reason_text,
        gate=dict(
            stable_both_halves=strong_stable,
            clean_gain_positive=bool(clean_gain > 0),
            no_regression=no_regression,
        ),
    ),
    kaggle_action="NO push / NO submission without explicit KpiX green light.",
)
(OUT / "specialist_clean_subset_meta.json").write_text(json.dumps(meta, indent=2, default=float))
print("Saved ->", OUT / "specialist_clean_subset_meta.json")
print("\nExperiment 32 complete.")
