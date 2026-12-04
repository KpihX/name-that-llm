#!/usr/bin/env python3
"""52_hungarian_ensemble.py - Apply Hungarian/Sinkhorn assignment to the strongest leak-free ensemble base."""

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
SEED = 42

HOLD_IDS = [
    "p000",
    "p002",
    "p003",
    "p004",
    "p020",
    "p024",
    "p025",
    "p027",
    "p033",
    "p037",
    "p070",
    "p078",
    "p079",
    "p081",
    "p082",
    "p085",
    "p087",
    "p090",
    "p091",
    "p105",
    "p111",
    "p120",
    "p123",
    "p124",
    "p125",
    "p126",
    "p129",
    "p130",
    "p134",
    "p143",
]

train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
hold = train[train["prompt_id"].isin(HOLD_IDS)].copy().reset_index(drop=True)
y = hold["model"].values
groups = hold["prompt_id"].values
classes = np.array(sorted(train["model"].unique()))
cidx = {c: i for i, c in enumerate(classes)}
y_idx = np.array([cidx[c] for c in y])
print(f"holdout rows={len(hold)} prompts={len(set(groups))} classes={len(classes)}")

# Candidate bases (all leak-free, canonical class order)
candidates = {
    "best_linear_holdout": OUT / "linearsvc_decontam_probs__exp28_charwb_lowerF.npz",
    "leakfree_ensemble": OUT / "probs_leakfree_ensemble_holdout.npy",
    "prvsiyan_fullpool": OUT / "probs_prvsiyan_fullpool_holdout.npy",
}


def load_probs(p):
    if p.suffix == ".npz":
        z = np.load(p)
        key = [k for k in z.files if z[k].ndim == 2 and z[k].shape[0] == len(hold)][0]
        return z[key]
    a = np.load(p)
    if a.ndim == 3:
        a = a[0]  # first method
    return a


def hungarian(P, group_ids, cost_mode="neglog"):
    out = np.zeros(P.shape[0], dtype=np.int64)
    C = -np.log(np.clip(P, 1e-12, 1.0))
    for gid in np.unique(group_ids):
        idx = np.where(group_ids == gid)[0]
        n = len(idx)
        cols = list(range(len(classes)))
        sub = C[np.ix_(idx, cols)]
        if n <= len(cols):
            r, c = (
                linear_sum_assignment(sub[: len(cols), :])
                if n == len(cols)
                else linear_sum_assignment(sub)
            )
            # handle rectangular: linear_sum_assignment works on rectangular
            r, c = linear_sum_assignment(sub)
            for rr, cc in zip(r, c):
                out[idx[rr]] = cc
        else:
            # more rows than classes: repeat columns in cycles (rare; 17/18 case here)
            reps = (n + len(cols) - 1) // len(cols)
            ccols = np.arange(n) % len(cols)
            r, c = linear_sum_assignment(sub[:, ccols])
            for rr, cc in zip(r, c):
                out[idx[rr]] = ccols[cc]
    return out


results = []
for name, path in candidates.items():
    if not path.exists():
        print(f"skip {name}: absent")
        continue
    try:
        P = load_probs(path)
    except Exception as e:
        print(f"skip {name}: {e}")
        continue
    if P.shape[0] != len(hold) or P.shape[1] != len(classes):
        print(f"skip {name}: shape {P.shape}")
        continue
    base_ba = balanced_accuracy_score(y_idx, P.argmax(1))
    pred = hungarian(P, groups)
    ba = balanced_accuracy_score(y_idx, pred)
    delta = ba - base_ba
    print(
        f"{name}: base={base_ba:.6f} hungarian={ba:.6f} delta={delta:+.6f} >=0.765? {ba >= 0.765}"
    )
    results.append(
        {
            "base": name,
            "base_ba": float(base_ba),
            "hungarian_ba": float(ba),
            "delta": float(delta),
            "ge_target": bool(ba >= 0.765),
        }
    )

meta = {
    "script": "52_hungarian_ensemble.py",
    "goal": "overlay Hungarian one-per-prompt assignment on strongest leak-free bases",
    "holdout_rows": len(hold),
    "holdout_prompts": len(set(groups)),
    "results": results,
    "best": max((r["hungarian_ba"] for r in results), default=None),
    "ge_target": any(r["ge_target"] for r in results),
    "caveat": "test.csv visible is 3-row stub with no prompt_id; real hidden test grouping unverified",
}
(OUT / "hungarian_ensemble_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/hungarian_ensemble_meta.json")
print("Experiment 52 complete.")
