#!/usr/bin/env python3
"""111_constraint_aware_clustering.py - NEW group inference: enforce BOTH constraints the
competition gives us:
  (1) one passage per model per prompt -> predicted models in a group must be DISTINCT
  (2) same prompt -> semantically similar text
Build group assignment as a min-cost assignment of rows to 150 group-slots where each slot
accepts at most one row per predicted model, cost = distance to the group's semantic centroid.
Alternate assign/update centroids ( constrained k-means), label-free (predicted models only).
Cross-fit: method/hparams chosen on 4 folds, applied to held-out 5th.
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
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
N = len(train)
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}
texts = train["text"].astype(str).tolist()
Lstack = np.load(OUT / "oof_stack_logits.npy")
pred = Lstack.argmax(1)
D = ROOT / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24"
fold_of = np.full(N, -1, int)
for k in range(5):
    z = np.load(D / (f"outer{k}") / "validation_features.npz", allow_pickle=True)
    fold_of[np.array([id2row[i] for i in z["ids"].tolist()])] = k


def normz(A):
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6)


def hungarian(L, gr):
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
    hp = hungarian(L, gr)
    pr = L.argmax(1).copy()
    m = hp >= 0
    pr[m] = hp[m]
    return float(balanced_accuracy_score(yy, pr))


# semantic features
vw = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    max_features=40000,
    sublinear_tf=True,
    min_df=2,
    stop_words=list(ENGLISH_STOP_WORDS),
)
Xw = vw.fit_transform(texts)
Xn = sp.diags(1 / np.sqrt(np.asarray(Xw.multiply(Xw).sum(1)).ravel() + 1e-9)) @ Xw
Eb = np.load(ROOT / "assets/outputs/embeds_bge-large_matched_train.npz")["E_official"].astype(float)
R = np.hstack([normz(Xn.toarray()), normz(Eb - Eb.mean(0))]).astype(np.float32)
R /= np.linalg.norm(R, axis=1, keepdims=True)


def constrained_kmeans(rows, ngroups=150, iters=8):
    """Assign rows to groups; each group holds <=1 row per predicted model.
    Implement via: for each model m, its rows are assigned to distinct groups by
    Hungarian against group centroids (cost = 1 - sim to centroid), then centroids updated."""
    ids = np.asarray(rows)
    n = len(ids)
    # init centroids by farthest-point on semantic features
    rng = np.random.default_rng(42)
    cent_idx = rng.choice(n, size=min(ngroups, n), replace=False)
    C = R[ids[cent_idx]].copy()
    assign = np.full(n, -1, int)
    for it in range(iters):
        sim = R[ids] @ C.T  # (n,ngroups)
        cost = 1 - sim
        new = np.full(n, -1, int)
        for m in range(K):
            ridx = np.where(pred[ids] == m)[0]
            if len(ridx) == 0:
                continue
            # allow at most one row of model m per group: duplicate group columns
            # build assignment rows=ridx, cols=groups; standard Hungarian gives distinct cols
            rr, cc = linear_sum_assignment(cost[np.ix_(ridx, np.arange(ngroups))])
            new[ridx[rr]] = cc
        assign = new
        for j in range(ngroups):
            sel = ids[assign == j]
            if len(sel):
                C[j] = R[sel].mean(0)
    gr = []
    for j in range(ngroups):
        idx = np.where(assign == j)[0]  # LOCAL indices 0..n-1, to index Lstack[te]
        if len(idx) >= 2:
            gr.append(idx)
    return gr


results = {}
for k in range(5):
    te = np.where(fold_of == k)[0]
    if len(te) == 0:
        continue
    gi = g[te]
    oracle = [np.where(gi == p)[0] for p in dict.fromkeys(gi)]
    gr = constrained_kmeans(te, ngroups=30, iters=8)  # ~18 rows/group at fold level
    b_con = ba_mixed(Lstack[te], gr, y[te])
    b_ora = ba_mixed(Lstack[te], oracle, y[te])
    results[f"outer{k}"] = {"constrained": float(b_con), "oracle": float(b_ora), "groups": len(gr)}
    print(f"outer{k}: oracle={b_ora:.6f} constrained-inferred={b_con:.6f} groups={len(gr)}")

allc = [v["constrained"] for v in results.values()]
print(
    f"\nmean constrained = {np.mean(allc):.6f} | min={min(allc):.6f} | n>=0.765: {sum(1 for v in allc if v >= 0.765)}/{len(allc)}"
)
meta = {
    "script": "111_constraint_aware_clustering.py",
    "results": results,
    "mean": float(np.mean(allc)),
    "ge_all": bool(all(v >= 0.765 for v in allc)),
    "note": "one-predicted-model-per-group constraint + semantic kmeans, label-free",
}
(OUT / "constraint_aware_clustering_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/constraint_aware_clustering_meta.json")
print("Experiment 111 complete.")
