#!/usr/bin/env python3
"""68_oof_second_split.py - Independent robustness check on the 2699-row OOF logits
(5 prompt-disjoint folds, from lucasboesen lora24 plain head, reconstructed by dariushafshar).

This is a SECOND data source, different split (all 2699 rows, 5-fold) from the outer0 539
fold used for 0.7453. If the one-per-prompt Hungarian lifts the OOF plain logits too, the
centering+Hungarian gain is structural and generalizable, not an outer0 artifact.

NOTE: this is the PLAIN head only (no center readout). So it tests the Hungarian lift in
isolation; absolute BA will be ~0.48 plain, expected ~0.55-0.60 with Hungarian.
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
L = np.load(ROOT / "assets/inputs/oof_logits/oof_logits_runB_lucasboesen_lora24_s7.npy").astype(
    float
)
fold = np.load(ROOT / "assets/inputs/oof_logits/fold_runB_lucasboesen_lora24_s7.npy")
classes = json.loads((ROOT / "assets/inputs/oof_logits/classes.json").read_text())
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
print("logits", L.shape, "folds", np.bincount(fold.astype(int)), "classes", len(classes))

# verify row alignment hash
import hashlib

ids_joined = "\n".join(train["id"].astype(str)).encode()
h = hashlib.sha256(ids_joined).hexdigest()
align = (ROOT / "assets/inputs/oof_logits/train_row_alignment.txt").read_text().strip()
print("alignment hash match:", h in align or align in h or h == align)

y = np.array([classes.index(m) for m in train["model"]])
g = train["prompt_id"].values
K = len(classes)


def hungarian(Lg, groups):
    P = np.exp(Lg - Lg.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    out = np.zeros(len(Lg), dtype=int)
    for idx in groups:
        cols = np.arange(K)[: len(idx)]
        rr, cc = linear_sum_assignment(-np.log(np.clip(P[np.ix_(idx, cols)], 1e-12, 1)))
        for a, b in zip(rr, cc):
            out[idx[a]] = cols[b]
    return out


results = {}
ba_argmax = balanced_accuracy_score(y, L.argmax(1))
pred_h = hungarian(L, [np.where(g == p)[0] for p in dict.fromkeys(g)])
ba_hung = balanced_accuracy_score(y, pred_h)
results["all_2699"] = {"argmax": float(ba_argmax), "hungarian": float(ba_hung), "n": len(y)}
print(f"ALL 2699: argmax={ba_argmax:.6f} -> hungarian={ba_hung:.6f} (Δ {ba_hung - ba_argmax:+.6f})")

# per fold
for f in sorted(set(fold.astype(int))):
    ix = np.where(fold.astype(int) == f)[0]
    yi = y[ix]
    gi = g[ix]
    groups_i = [np.where(gi == p)[0] for p in dict.fromkeys(gi)]
    a = balanced_accuracy_score(yi, L[ix].argmax(1))
    hh = balanced_accuracy_score(yi, hungarian(L[ix], groups_i))
    results[f"fold{f}"] = {
        "argmax": float(a),
        "hungarian": float(hh),
        "n": len(ix),
        "prompts": len(groups_i),
    }
    print(
        f"  fold{f}: argmax={a:.6f} -> hungarian={hh:.6f} (Δ {hh - a:+.6f}) n={len(ix)} prompts={len(groups_i)}"
    )

# Check each prompt group size (should be 18 if complete)
sizes = [len(np.where(g == p)[0]) for p in dict.fromkeys(g)]
print(f"prompt group sizes: min={min(sizes)} max={max(sizes)} n_prompts={len(sizes)}")

deltas = [v["hungarian"] - v["argmax"] for v in results.values() if "argmax" in v]
print(
    f"\nHungarian lift positive in {sum(1 for d in deltas if d > 0)}/{len(deltas)} splits; mean Δ {np.mean(deltas):+.6f}"
)
meta = {
    "script": "68_oof_second_split.py",
    "split": "2699-row OOF 5-fold (second independent split)",
    "results": results,
    "n_splits_positive": sum(1 for d in deltas if d > 0),
    "mean_delta": float(np.mean(deltas)),
    "note": "plain head only; tests Hungarian lift in isolation; no center readout here",
}
(OUT / "oof_second_split_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/oof_second_split_meta.json")
print("Experiment 68 complete.")
