#!/usr/bin/env python3
"""104_balanced_local_search.py - Close the last 0.0026 gap on inferred groups.

Best inferred-group BA so far: 0.762411 (exp101). The blocker is clustering quality: KMeans
k=150 produces sizes [4,36] (two prompts merged / split). Enforce the EXACT competition
structure (150 prompts, 17-18 rows each) via balanced local search maximizing intra-cluster
similarity. Label-free (text similarity only + the 18-models-per-prompt rule).
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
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
texts = train["text"].astype(str).tolist()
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

# combined row embedding
vw = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    max_features=80000,
    sublinear_tf=True,
    min_df=2,
    stop_words=list(ENGLISH_STOP_WORDS),
)
Xw = vw.fit_transform(texts)
Xn = sp.diags(1 / np.sqrt(np.asarray(Xw.multiply(Xw).sum(1)).ravel() + 1e-9)) @ Xw
Eb = np.load(ROOT / "assets/outputs/embeds_bge-large_matched_train.npz")["E_official"].astype(float)
Ec = normz(Eb - Eb.mean(0))
R = np.hstack([normz(Xn.toarray()), Ec]).astype(np.float32)
Rn = R / np.linalg.norm(R, axis=1, keepdims=True)
Sim = Rn @ Rn.T
np.fill_diagonal(Sim, 0)

KCLU = 150
CAP = 18


def groups_from_labels(lab):
    return [np.where(lab == c)[0] for c in np.unique(lab)]


results = {}
# init: KMeans 150
km = KMeans(n_clusters=KCLU, n_init=10, random_state=42).fit(Rn)
lab = km.labels_.copy()
b0 = ba_mixed(Lstack, groups_from_labels(lab))
results["kmeans_raw"] = float(b0)
print(f"kmeans raw BA={b0:.6f} sizes[{min(np.bincount(lab))},{max(np.bincount(lab))}]")

# balanced local search: target sizes 17-18, maximize intra-cluster similarity
for it in range(30):
    sizes = np.bincount(lab, minlength=KCLU)
    # centroids
    cents = np.zeros((KCLU, R.shape[1]))
    for c in range(KCLU):
        idx = np.where(lab == c)[0]
        if len(idx):
            cents[c] = R[idx].mean(0)
    cents_n = cents / (np.linalg.norm(cents, axis=1, keepdims=True) + 1e-9)
    sim2c = Rn @ cents_n.T  # (N,KCLU)
    changed = 0
    # move rows from oversized to undersized clusters if it improves similarity
    order = np.argsort(-sizes)
    for c in order:
        if sizes[c] <= CAP:
            continue
        idx = np.where(lab == c)[0]
        # rows in c with lowest similarity to c
        score = sim2c[idx, c]
        for i in idx[np.argsort(score)[: max(1, len(idx) - CAP)]]:
            # find undersized cluster with best sim for this row
            cand = [d for d in range(KCLU) if d != c and sizes[d] < CAP]
            if not cand:
                break
            d = cand[int(np.argmax(sim2c[i, cand]))]
            if sim2c[i, d] > sim2c[i, c]:
                lab[i] = d
                sizes[c] -= 1
                sizes[d] += 1
                changed += 1
    if changed == 0:
        break
gr = groups_from_labels(lab)
sizes = [len(x) for x in gr]
b = ba_mixed(Lstack, gr)
results["balanced_local_search"] = float(b)
print(f"balanced local search it={it}: groups={len(gr)} size[{min(sizes)},{max(sizes)}] BA={b:.6f}")

# also: constrained agglomerative (exp98 best) for comparison, then local-search polish
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

Dm = np.clip(1 - Sim, 0, None)
np.fill_diagonal(Dm, 0)
Z = linkage(squareform(Dm, checks=False), method="average")
lab2 = fcluster(Z, 140, criterion="maxclust")
gr2 = groups_from_labels(lab2)
# split >18
out = []
for gp in gr2:
    gp = list(gp)
    while len(gp) > CAP:
        sub = Sim[np.ix_(gp, gp)]
        l = fcluster(
            linkage(squareform(np.clip(1 - sub, 0, 2), checks=False), method="average"),
            2,
            criterion="maxclust",
        )
        a = np.array(gp)[l == 1]
        bb = np.array(gp)[l == 2]
        if len(a) == 0 or len(bb) == 0:
            break
        out.append(a)
        gp = bb.tolist()
    if len(gp) >= 2:
        out.append(np.array(gp))
b2 = ba_mixed(Lstack, out)
results["agglom_constrained"] = float(b2)
print(f"agglomerative constrained: groups={len(out)} BA={b2:.6f}")

best = max(results.values())
bestk = max(results, key=lambda k: results[k])
print(f"\nBEST={bestk}={best:.6f} >=0.765? {best >= 0.765} oracle={oracle:.6f}")
meta = {
    "script": "104_balanced_local_search.py",
    "oracle": float(oracle),
    "results": results,
    "best": float(best),
    "best_key": bestk,
    "ge_target": bool(best >= 0.765),
    "note": "balanced local search enforcing 17-18 rows/group, label-free",
}
(OUT / "balanced_local_search_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/balanced_local_search_meta.json")
print("Experiment 104 complete.")
