#!/usr/bin/env python3
"""108_disjoint_folds_eval.py - TRUE non-overlapping splits. The 5 fivefold outer_k sets
partition the 2699 rows into mutually disjoint ~540-row folds. The cross-fitted stack gives
a leak-free prediction for EVERY row, so we can score it on outer0 AND outer1 (disjoint),
plus the other outer_k. This removes the review's 'outer0 is a subset of 2699' objection.

Leak audit: the stack logits are cross-fitted (each row scored by weights fit on 4 folds
NOT containing it). Evaluated on true prompt groups for each outer fold.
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
CLASSES = [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
]
K = len(CLASSES)
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
y = np.array([CLASSES.index(m) for m in train["model"]])
g = train["prompt_id"].values
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}
Lstack = np.load(OUT / "oof_stack_logits.npy")
D = ROOT / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24"


def hung(L, gr):
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    out = np.full(len(L), -1, dtype=int)
    for idx in gr:
        idx = np.asarray(idx)
        if len(idx) < 2 or len(idx) > 18:
            continue
        cols = np.arange(K)[: len(idx)]
        rr, cc = linear_sum_assignment(-np.log(np.clip(P[np.ix_(idx, cols)], 1e-12, 1)))
        for a, b in zip(rr, cc):
            out[idx[a]] = cols[b]
    return out


def ba(L, gr, yy):
    hp = hung(L, gr)
    pred = L.argmax(1).copy()
    m = hp >= 0
    pred[m] = hp[m]
    return float(balanced_accuracy_score(yy, pred))


res = {}
sets = {}
for k in range(5):
    vf = D / (f"outer{k}") / "validation_features.npz"
    if not vf.exists():
        print(f"outer{k}: absent")
        continue
    z = np.load(vf, allow_pickle=True)
    ids = z["ids"].tolist()
    rows = np.array([id2row[i] for i in ids])
    sets[k] = set(ids)
    gi = g[rows]
    gr = [np.where(gi == p)[0] for p in dict.fromkeys(gi)]
    res[f"outer{k}_oracle"] = ba(Lstack[rows], gr, y[rows])
    print(f"outer{k}: n={len(rows)} prompts={len(gr)} BA={res[f'outer{k}_oracle']:.6f}")
# verify mutual disjointness
ks = list(sets)
overlaps = [(a, b, len(sets[a] & sets[b])) for i, a in enumerate(ks) for b in ks[i + 1 :]]
print("\npairwise overlaps:", overlaps)
all_disjoint = all(o == 0 for _, _, o in overlaps)
print("all outer_k mutually disjoint:", all_disjoint)
vals = [v for k, v in res.items() if k.endswith("oracle")]
print(
    f"mean over {len(vals)} disjoint folds = {np.mean(vals):.6f} | min={min(vals):.6f} | all>=0.765? {all(v >= 0.765 for v in vals)}"
)
meta = {
    "script": "108_disjoint_folds_eval.py",
    "results": res,
    "mutually_disjoint": all_disjoint,
    "mean": float(np.mean(vals)),
    "min": float(min(vals)),
    "all_ge_target": bool(all(v >= 0.765 for v in vals)),
    "note": "same cross-fitted stack on 5 MUTUALLY DISJOINT outer folds of 2699",
}
(OUT / "disjoint_folds_eval_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/disjoint_folds_eval_meta.json")
print("Experiment 108 complete.")
