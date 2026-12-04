#!/usr/bin/env python3
"""27_error_analysis.py - Error analysis of the final calibrated model.

Saved-prob-only, read-only on inputs. Locates where the remaining ~15% BA loss
sits and proposes targeted fixes. NO retraining, NO Kaggle push, NO edits to any
existing file.

Inputs (read-only):
  assets/outputs/probs_best_calibrated_matched.npy  (24443x18, BA 0.847966)
  assets/outputs/probs_best_blend_matched.npy       (same rows, BA 0.752711)
  assets/inputs/matched_clean/nlm_matched_clean.parquet  (column `model`)
  canonical labels = LabelEncoder fit on train.csv `model`.

Outputs (new files only):
  tmp/27_error_analysis.log                  (via shell tee)
  assets/outputs/error_analysis_meta.json    (structured summary)
  assets/outputs/confusion_calibrated.npy    (18x18 int confusion matrix)

Run: uv run python tmp/27_error_analysis.py 2>&1 | tee tmp/27_error_analysis.log
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
N = 18
EPS = 1e-12

BASE = np.load(OUT / "probs_best_blend_matched.npy")
CAL = np.load(OUT / "probs_best_calibrated_matched.npy")
le = LabelEncoder().fit(pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")["model"])
CLASSES = list(le.classes_)
m = pd.read_parquet(ROOT / "assets/inputs/matched_clean/nlm_matched_clean.parquet")
y = le.transform(m["model"].tolist())

assert BASE.shape == CAL.shape == (len(y), N), (BASE.shape, CAL.shape, len(y))

pb = BASE.argmax(1)
pc = CAL.argmax(1)
conf_b = BASE.max(1)
conf_c = CAL.max(1)


def cm_of(pred: np.ndarray) -> np.ndarray:
    return np.bincount(y * N + pred, minlength=N * N).reshape(N, N)


CMB = cm_of(pb)
CMC = cm_of(pc)


def recalls(cm: np.ndarray):
    diag = cm.diagonal().astype(float)
    sup = cm.sum(1).astype(float)
    rec = np.divide(diag, sup, out=np.zeros(N), where=sup > 0)
    return rec, sup


rec_b, sup = recalls(CMB)
rec_c, _ = recalls(CMC)
ba_b = float(rec_b.mean())
ba_c = float(rec_c.mean())


def sec(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ---------------------------------------------------------------------------
sec("0. SETUP / HEADLINE")
print(f"rows={len(y)}  classes={N}  baseline BA={ba_b:.6f}  calibrated BA={ba_c:.6f}")
print(
    f"BA gain from calibration = {ba_c - ba_b:+.6f}; "
    f"remaining loss to 1.0 = {1 - ba_c:.6f} (BA points)"
)
print(f"baseline accuracy = {(pb == y).mean():.6f}  calibrated accuracy = {(pc == y).mean():.6f}")
print("class order:", CLASSES)

# ---------------------------------------------------------------------------
sec("1. PER-CLASS RECALL / BA CONTRIBUTION")
print(
    f"{'class':<28}{'sup':>6}{'rec_base':>10}{'rec_cal':>10}{'gain':>9}{'resid_loss':>11}{'BAcontrib':>11}"
)
per_class = []
for i, name in enumerate(CLASSES):
    gain = rec_c[i] - rec_b[i]
    resid = 1.0 - rec_c[i]
    per_class.append(
        dict(
            cls=name,
            support=int(sup[i]),
            recall_base=float(rec_b[i]),
            recall_cal=float(rec_c[i]),
            gain=float(gain),
            residual_loss=float(resid),
            ba_contribution=float(rec_c[i] / N),
        )
    )

# rank by gain (descending: calibration helped these most)
by_gain = sorted(per_class, key=lambda d: d["gain"], reverse=True)
print("\n-- Ranked by CALIBRATION GAIN (most helped first) --")
for d in by_gain[:8]:
    print(
        f"{d['cls']:<28}{d['support']:>6}{d['recall_base']:>10.4f}{d['recall_cal']:>10.4f}"
        f"{d['gain']:>+9.4f}{d['residual_loss']:>11.4f}{d['ba_contribution']:>11.4f}"
    )

by_loss = sorted(per_class, key=lambda d: d["residual_loss"], reverse=True)
print("\n-- Ranked by RESIDUAL LOSS (worst recall after calibration first) --")
for d in by_loss[:8]:
    print(
        f"{d['cls']:<28}{d['support']:>6}{d['recall_base']:>10.4f}{d['recall_cal']:>10.4f}"
        f"{d['gain']:>+9.4f}{d['residual_loss']:>11.4f}{d['ba_contribution']:>11.4f}"
    )

hurt_classes = [d for d in per_class if d["gain"] < 0]
print(f"\nclasses whose recall DECLINED after calibration: {len(hurt_classes)}")

# ---------------------------------------------------------------------------
sec("2. TOP CONFUSION PAIRS (true -> pred), counts before vs after calibration")
pairs = []
for t in range(N):
    for p in range(N):
        if t == p:
            continue
        cb, cc = int(CMB[t, p]), int(CMC[t, p])
        pairs.append(
            dict(true=CLASSES[t], pred=CLASSES[p], t=t, p=p, base=cb, cal=cc, delta=cc - cb)
        )


def show_pair(d) -> str:
    return (
        f"{d['true']:<26} -> {d['pred']:<26}"
        f" base={d['base']:>4} cal={d['cal']:>4} delta={d['delta']:+4}"
    )


print("\n-- Top 12 residual confusions AFTER calibration (by cal count) --")
for d in sorted(pairs, key=lambda z: z["cal"], reverse=True)[:12]:
    print("  " + show_pair(d))

print("\n-- Top 12 confusions BEFORE calibration (by base count) --")
for d in sorted(pairs, key=lambda z: z["base"], reverse=True)[:12]:
    print("  " + show_pair(d))

fixed = sorted(pairs, key=lambda z: z["delta"])  # most negative = most reduced
worse = sorted(pairs, key=lambda z: z["delta"], reverse=True)
print("\n-- Pairs calibration FIXED (biggest count reductions) --")
for d in fixed[:12]:
    print("  " + show_pair(d))
print("\n-- Pairs calibration made WORSE (biggest count increases) --")
for d in worse[:12]:
    print("  " + show_pair(d))

# ---------------------------------------------------------------------------
sec("3. FLIP ANALYSIS (samples whose argmax changed)")
flip = pb != pc
n_flip = int(flip.sum())
base_right_cal_wrong = int((flip & (pb == y)).sum())  # regressions
base_wrong_cal_right = int((flip & (pc == y)).sum())  # recoveries
both_wrong = int((flip & (pb != y) & (pc != y)).sum())  # changed to another wrong class
assert n_flip == base_right_cal_wrong + base_wrong_cal_right + both_wrong
net_correct = base_wrong_cal_right - base_right_cal_wrong
print(f"argmax flips = {n_flip} ({n_flip / len(y) * 100:.2f}% of rows)")
print(f"  recovered (base wrong -> cal right): {base_wrong_cal_right}")
print(f"  regressed  (base right -> cal wrong): {base_right_cal_wrong}")
print(f"  both wrong (flipped to another wrong class): {both_wrong}")
print(
    f"  net correct gain = {net_correct:+d}  "
    f"(matches accuracy delta {(pc == y).sum() - (pb == y).sum():+d})"
)
print(
    f"  flip accuracy on flipped subset: base={(pb[flip] == y[flip]).mean():.4f} "
    f"cal={(pc[flip] == y[flip]).mean():.4f}"
)

# concentration by TRUE class (source) of flips, and by new pred (target)
flip_src = np.bincount(y[flip], minlength=N)
flip_dst = np.bincount(pc[flip], minlength=N)
print("\n-- Flip concentration by TRUE class (source) --")
for i in np.argsort(flip_src)[::-1][:8]:
    print(
        f"  {CLASSES[i]:<26} flips={flip_src[i]:>4} "
        f"({flip_src[i] / max(sup[i], 1) * 100:5.1f}% of that class)"
    )
print("-- Flip concentration by CALIBRATED prediction (target) --")
for i in np.argsort(flip_dst)[::-1][:8]:
    print(f"  {CLASSES[i]:<26} received={flip_dst[i]:>4}")

# ---------------------------------------------------------------------------
sec("4. CONFIDENCE CALIBRATION / RELIABILITY")


# ECE with 10 equal-width bins on max-prob
def ece(conf: np.ndarray, correct: np.ndarray, bins: np.ndarray) -> float:
    e = 0.0
    for k in range(len(bins) - 1):
        mask = (conf >= bins[k]) & (conf < bins[k + 1])
        if mask.sum():
            e += mask.sum() / len(conf) * abs(correct[mask].mean() - conf[mask].mean())
    return float(e)


bins = np.linspace(0, 1, 11)
corr_b = (pb == y).astype(float)
corr_c = (pc == y).astype(float)
print(
    f"ECE (10 equal-width bins): baseline={ece(conf_b, corr_b, bins):.5f}  "
    f"calibrated={ece(conf_c, corr_c, bins):.5f}"
)
print(f"mean max-prob: baseline={conf_b.mean():.4f}  calibrated={conf_c.mean():.4f}")

# decile (quantile) reliability: enough samples per bin
print("\n-- Decile reliability by max-prob (calibrated) --")
print(f"{'decile':>7}{'n':>7}{'conf':>9}{'acc':>9}{'gap':>9}")
dec = np.quantile(conf_c, np.linspace(0, 1, 11))
dec[0], dec[-1] = -EPS, 1 + EPS
rel = []
for k in range(10):
    mask = (conf_c >= dec[k]) & (conf_c <= dec[k + 1])
    n, cf, ac = int(mask.sum()), float(conf_c[mask].mean()), float(corr_c[mask].mean())
    rel.append(dict(decile=k, n=n, conf=cf, acc=ac, gap=ac - cf))
    print(f"{k:>7}{n:>7}{cf:>9.4f}{ac:>9.4f}{ac - cf:>+9.4f}")

print("\n-- Decile reliability by max-prob (baseline) --")
dec_b = np.quantile(conf_b, np.linspace(0, 1, 11))
dec_b[0], dec_b[-1] = -EPS, 1 + EPS
rel_b = []
for k in range(10):
    mask = (conf_b >= dec_b[k]) & (conf_b <= dec_b[k + 1])
    n, cf, ac = int(mask.sum()), float(conf_b[mask].mean()), float(corr_b[mask].mean())
    rel_b.append(dict(decile=k, n=n, conf=cf, acc=ac, gap=ac - cf))
    print(f"{k:>7}{n:>7}{cf:>9.4f}{ac:>9.4f}{ac - cf:>+9.4f}")

# ---------------------------------------------------------------------------
sec("5. RANKED TARGETS FOR A PAIRWISE SPECIALIST / FEATURE")
# ROI score: residual confusion volume weighted by per-class BA impact (1/support).
# This is the BA-loss-equivalent mass still sitting on each true->pred pair.
roi = []
for d in pairs:
    residual = d["cal"]
    if residual <= 0:
        continue
    roi_contrib = residual / max(sup[d["t"]], 1) / N  # BA points still lost to this pair
    roi.append(
        dict(
            **d,
            residual_rate=residual / max(sup[d["t"]], 1),
            roi_ba=roi_contrib,
            score=residual / max(sup[d["t"]], 1) * np.sqrt(residual),
        )
    )
roi.sort(key=lambda z: z["score"], reverse=True)
print("-- Top pairs by ROI (residual volume x per-class BA impact) --")
print(f"{'true':<26} -> {'pred':<26}{'cal':>5}{'rate':>8}{'BApts':>8}{'delta':>7}")
for d in roi[:12]:
    print(
        f"{d['true']:<26} -> {d['pred']:<26}{d['cal']:>5}"
        f"{d['residual_rate']:>8.3f}{d['roi_ba']:>8.4f}{d['delta']:>+7}"
    )

# consolidate into concrete class-level targets: sum residual confusion out of
# each class, plus note its worst single pair and how much calibration helped.
targets = []
for i, name in enumerate(CLASSES):
    out = int(CMC[i].sum() - CMC[i, i])
    out_b = int(CMB[i].sum() - CMB[i, i])
    j = int(np.argmax(np.where(np.arange(N) == i, -1, CMC[i])))
    targets.append(
        dict(
            cls=name,
            support=int(sup[i]),
            recall=float(rec_c[i]),
            residual_errors=out,
            residual_err_base=out_b,
            ba_loss=float((1 - rec_c[i]) / N),
            worst_pair=f"{name}->{CLASSES[j]}",
            worst_pair_n=int(CMC[i, j]),
            gain=float(rec_c[i] - rec_b[i]),
        )
    )
targets.sort(key=lambda d: d["ba_loss"], reverse=True)
print("\n-- Class-level targets (BA points still lost) --")
print(f"{'class':<26}{'sup':>6}{'rec':>7}{'errs':>6}{'BApts':>8}{'worst_pair':<58}{'n':>5}")
for d in targets[:8]:
    print(
        f"{d['cls']:<26}{d['support']:>6}{d['recall']:>7.3f}{d['residual_errors']:>6}"
        f"{d['ba_loss']:>8.4f}{d['worst_pair']:<58}{d['worst_pair_n']:>5}"
    )

# ---------------------------------------------------------------------------
# Persist structured summary (new file only)
meta = dict(
    n_rows=int(len(y)),
    n_class=N,
    classes=CLASSES,
    baseline_ba=ba_b,
    calibrated_ba=ba_c,
    ba_gain=ba_c - ba_b,
    remaining_ba_loss=1 - ba_c,
    baseline_accuracy=float((pb == y).mean()),
    calibrated_accuracy=float((pc == y).mean()),
    per_class=per_class,
    top_residual_confusions_after=[
        dict(d) for d in sorted(pairs, key=lambda z: z["cal"], reverse=True)[:15]
    ],
    top_confusions_before=[
        dict(d) for d in sorted(pairs, key=lambda z: z["base"], reverse=True)[:15]
    ],
    pairs_fixed=[dict(d) for d in fixed[:15]],
    pairs_worse=[dict(d) for d in worse[:15]],
    flips=dict(
        n=int(n_flip),
        frac=n_flip / len(y),
        recovered=int(base_wrong_cal_right),
        regressed=int(base_right_cal_wrong),
        both_wrong=int(both_wrong),
        net_correct=int(net_correct),
        flip_src_counts={CLASSES[i]: int(flip_src[i]) for i in range(N)},
        flip_dst_counts={CLASSES[i]: int(flip_dst[i]) for i in range(N)},
    ),
    reliability=dict(
        ece_baseline=ece(conf_b, corr_b, bins),
        ece_calibrated=ece(conf_c, corr_c, bins),
        mean_maxprob_baseline=float(conf_b.mean()),
        mean_maxprob_calibrated=float(conf_c.mean()),
        calibrated_deciles=rel,
        baseline_deciles=rel_b,
    ),
    roi_pairs=[dict(d) for d in roi[:12]],
    class_targets=targets,
)
(OUT / "error_analysis_meta.json").write_text(json.dumps(meta, indent=2, default=float))
np.save(OUT / "confusion_calibrated.npy", CMC)

print("\nSaved -> assets/outputs/error_analysis_meta.json")
print("Saved -> assets/outputs/confusion_calibrated.npy")

# ---------------------------------------------------------------------------
sec("RECOMMENDATION (highest ROI next experiment)")
top_roi = roi[:5]
print("Pairwise specialists/features should target these residual pairs (true->pred):")
for d in top_roi:
    print(
        f"  - {d['true']} -> {d['pred']}: {d['cal']} residual errs "
        f"({d['residual_rate'] * 100:.1f}% of class), {d['roi_ba'] * 100:.2f} BA pts, "
        f"calibration delta {d['delta']:+d}"
    )
worst = ", ".join("%s (%.2f)" % (d["cls"], d["recall"]) for d in targets[:3])
print(f"Worst-recall classes: {worst}")
