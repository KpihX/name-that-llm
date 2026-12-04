#!/usr/bin/env python3
"""109_qwen_emb_center_disjoint.py - NEW signal for the DISJOINT fold problem.

Cached Qwen3-Embedding-4B features for all 2699 train rows (qwen_embeds_matched.npz,
E_official, 1024-d) are label-free forward-pass features. Train a prompt-centered readout
on the OTHER outer folds (outer0,2,3,4) and score the disjoint outer1 fold (or any held-out
outer_k). This gives a genuinely independent signal that can be added to the 6-signal stack
to try to lift the disjoint-fold BA (currently 0.746296) above 0.765.

Cross-fit: for fold k, fit center readout on the 4 other outer folds' prompt-centered
embeddings; score fold k. No label of fold k used.
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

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
N = len(train)
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}
E = np.load(ROOT / "assets/outputs/qwen_embeds_matched.npz")["E_official"].astype(float)
print("embeddings", E.shape)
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


def ba_mixed(L, gr, yy):
    hp = hung(L, gr)
    pred = L.argmax(1).copy()
    m = hp >= 0
    pred[m] = hp[m]
    return float(balanced_accuracy_score(yy, pred))


# fold assignment from the fivefold outer validation sets
fold_of = np.full(N, -1, int)
outer_sets = {}
for k in range(5):
    vf = D / (f"outer{k}") / "validation_features.npz"
    if not vf.exists():
        continue
    z = np.load(vf, allow_pickle=True)
    ids = z["ids"].tolist()
    rows = np.array([id2row[i] for i in ids])
    fold_of[rows] = k
    outer_sets[k] = rows
print("fold coverage", np.bincount(fold_of[fold_of >= 0]))

# center embeddings within prompt (label-free)
Ec = E.copy()
for p in np.unique(g):
    ix = np.where(g == p)[0]
    Ec[ix] -= E[ix].mean(0)

Qemb = np.full((N, K), np.nan)  # center readout logits, OOF by outer fold
for k in range(5):
    te = np.where(fold_of == k)[0]
    tr = np.where((fold_of >= 0) & (fold_of != k))[0]
    if len(te) == 0 or len(tr) == 0:
        continue
    sc = StandardScaler().fit(Ec[tr])
    clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000).fit(
        sc.transform(Ec[tr]), y[tr]
    )
    s = clf.decision_function(sc.transform(Ec[te]))
    Qemb[te] = s
print("Qemb coverage NaN", np.isnan(Qemb).sum())

results = {}
for k in range(5):
    te = np.where(fold_of == k)[0]
    if len(te) == 0:
        continue
    gi = g[te]
    gr = [np.where(gi == p)[0] for p in dict.fromkeys(gi)]
    results[f"outer{k}_qwen_center"] = ba_mixed(Qemb[te], gr, y[te])
    print(f"outer{k}: Qwen center readout BA = {results[f'outer{k}_qwen_center']:.6f}")

# add to stack and re-evaluate disjoint folds
Lstack = np.load(OUT / "oof_stack_logits.npy")


def normz(A):
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6)


for k in range(5):
    te = np.where(fold_of == k)[0]
    if len(te) == 0:
        continue
    gi = g[te]
    gr = [np.where(gi == p)[0] for p in dict.fromkeys(gi)]
    base = ba_mixed(Lstack[te], gr, y[te])
    comb = ba_mixed(normz(Lstack[te]) + 0.5 * normz(np.nan_to_num(Qemb[te])), gr, y[te])
    results[f"outer{k}_stack"] = float(base)
    results[f"outer{k}_stack_plus_qwen"] = float(comb)
    print(f"outer{k}: stack={base:.6f} +qwen={comb:.6f}")

meta = {
    "script": "109_qwen_emb_center_disjoint.py",
    "results": results,
    "note": "Qwen3-4B center readout cross-fit on outer folds, evaluated on disjoint folds",
}
(OUT / "qwen_emb_center_disjoint_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/qwen_emb_center_disjoint_meta.json")
print("Experiment 109 complete.")
