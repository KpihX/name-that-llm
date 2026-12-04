#!/usr/bin/env python3
"""99_semantic_clustering.py - Close the inferred-group gap using SEMANTIC embeddings.

TF-IDF mixes style+topic; bge-large / qwen3 embeddings capture the PROMPT TOPIC, which is
exactly what groups the 18 passages of one prompt. Cluster the 2699 train embeddings into
150 groups of ~18 (label-free structural constraint) and score the cross-fitted stack with
these inferred groups. Deployment-faithful (test has no prompt_id).
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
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
Lstack = np.load(OUT / "oof_stack_logits.npy")


def normz(A):
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6)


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


def ba_mixed(L, gr):
    hp = hung(L, gr)
    pred = L.argmax(1).copy()
    m = hp >= 0
    pred[m] = hp[m]
    return float(balanced_accuracy_score(y, pred))


oracle = ba_mixed(Lstack, [np.where(g == p)[0] for p in dict.fromkeys(g)])
print(f"oracle={oracle:.6f}")

# load embeddings
EMB = {}
EMB["bge_large"] = np.load(ROOT / "assets/outputs/embeds_bge-large_matched_train.npz")["E_official"]
EMB["qwen_emb"] = np.load(ROOT / "assets/outputs/qwen_embeds_matched.npz")["E_official"]
EMB["bge_small"] = np.load(ROOT / "assets/outputs/train_embeds_bge_small.npy")


def groups_from_labels(lab):
    return [np.where(lab == c)[0] for c in np.unique(lab)]


def balanced_kmeans(E, k, seed=42):
    # normalize then kmeans -> roughly balanced clusters of size ~N/k
    En = normz(E)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(En)
    return km.labels_


def agglomerative(E, k, metric="cosine"):
    En = normz(E)
    S = En @ En.T
    np.fill_diagonal(S, 0)
    Dm = np.clip(1 - S, 0, None)
    Dm = (Dm + Dm.T) / 2
    np.fill_diagonal(Dm, 0)
    Z = linkage(squareform(Dm, checks=False), method="average")
    return fcluster(Z, k, criterion="maxclust")


results = {}
for ename, E in EMB.items():
    print(f"\n=== {ename} {E.shape} ===")
    for k in [150, 160, 170]:
        for method in ["kmeans", "agglom"]:
            lab = balanced_kmeans(E, k) if method == "kmeans" else agglomerative(E, k)
            gr = groups_from_labels(lab)
            sizes = [len(x) for x in gr]
            b = ba_mixed(Lstack, gr)
            results[f"{ename}_{method}_k{k}"] = float(b)
            print(
                f"  {method} k={k}: BA={b:.6f} n_groups={len(gr)} size[{min(sizes)},{max(sizes)}]"
            )

# combine bge_large + qwen (concatenate normalized)
Ecat = np.hstack([normz(EMB["bge_large"]), normz(EMB["qwen_emb"])]).astype(np.float32)
for k in [150, 160, 170]:
    lab = balanced_kmeans(Ecat, k)
    gr = groups_from_labels(lab)
    sizes = [len(x) for x in gr]
    b = ba_mixed(Lstack, gr)
    results[f"combined_kmeans_k{k}"] = float(b)
    print(f"  combined kmeans k={k}: BA={b:.6f} size[{min(sizes)},{max(sizes)}]")

best = max(results.values())
bestk = max(results, key=lambda k: results[k])
print(
    f"\nBEST semantic inferred = {bestk}={best:.6f} | >=0.765? {best >= 0.765} | oracle={oracle:.6f}"
)
meta = {
    "script": "99_semantic_clustering.py",
    "oracle": float(oracle),
    "results": results,
    "best": float(best),
    "best_key": bestk,
    "ge_target": bool(best >= 0.765),
    "note": "semantic embedding clustering (bge-large/qwen3) for deployment-faithful inferred groups",
}
(OUT / "semantic_clustering_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/semantic_clustering_meta.json")
print("Experiment 99 complete.")
