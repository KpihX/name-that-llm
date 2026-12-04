#!/usr/bin/env python3
"""87_structural_k.py - LABEL-FREE k estimation via the competition's structural constraint.

The train has exactly 18 models per prompt (17-18 rows). In the agglomerative clustering,
k=30 yields group sizes [17,18] (correct); k=31+ yields [1,18] (a singleton appears).
So estimate k = largest number of clusters with min cluster size >= threshold, using ONLY
the cluster sizes (no labels, no BA). Test thresholds 2, 8, 12, 15 and see which recovers 30.

If k_hat=30 is recovered, the proxy LB for the 0.771 ensemble becomes 0.771264 robustly.
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import TfidfVectorizer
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
tidx = train.set_index("id")
y_all = np.array([CLASSES.index(m) for m in train["model"]])
g_all = train["prompt_id"].values
N = len(train)
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
ref = np.load(ROOT / "assets/inputs/lora_heads/fold0/validation_features.npz", allow_pickle=True)[
    "ids"
].tolist()
ref_rows = np.array([tidx.index.get_loc(i) for i in ref])
y = y_all[ref_rows]
g = g_all[ref_rows]
groups = [np.where(g == p)[0] for p in dict.fromkeys(g)]
texts = [str(tidx.loc[i, "text"]) for i in ref]


def hung(L, groups):
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    out = np.full(len(L), -1, dtype=int)
    for idx in groups:
        idx = np.asarray(idx)
        if len(idx) < 2 or len(idx) > 18:
            continue
        cols = np.arange(K)[: len(idx)]
        rr, cc = linear_sum_assignment(-np.log(np.clip(P[np.ix_(idx, cols)], 1e-12, 1)))
        for a, b in zip(rr, cc):
            out[idx[a]] = cols[b]
    return out


def ba_mixed(L, groups):
    hp = hung(L, groups)
    pred = L.argmax(1).copy()
    m = hp >= 0
    pred[m] = hp[m]
    return balanced_accuracy_score(y, pred)


def load(base):
    z = np.load(Path(base) / "validation_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(Path(base) / "readouts.npz", allow_pickle=True)
    pp = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([tidx.loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    return (
        ids,
        F,
        Fc,
        r["center_coef"][pp],
        r["center_intercept"][pp],
        r["plain_coef"][pp],
        r["plain_intercept"][pp],
    )


i1, F1, Fc1, cc1, ci1, pc1, pi1 = load(ROOT / "assets/inputs/lora_heads/fold0")
i2, F2, Fc2, cc2, ci2, pc2, pi2 = load(ROOT / "assets/inputs/lora_instyle/fold0")
pos = {i: k for k, i in enumerate(i2)}
o = [pos[i] for i in i1]
F2 = F2[o]
Fc2 = Fc2[o]
Lcent = np.full((N, K), np.nan)
Lplain24 = np.full((N, K), np.nan)
for j in range(5):
    z = np.load(D / ("job_%d" % j) / "valid_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(D / ("job_%d" % j) / "readouts.npz", allow_pickle=True)
    pp = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([tidx.loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    id2row = {str(rr.id): k for k, rr in enumerate(train.itertuples())}
    rows_ = np.array([id2row[i] for i in ids])
    Lcent[rows_] = (Fc @ r["center_coef"].T + r["center_intercept"])[:, pp]
    Lplain24[rows_] = (F @ r["plain_coef"].T + r["plain_intercept"])[:, pp]
Loof = np.load(ROOT / "assets/inputs/oof_logits/oof_logits_runB_lucasboesen_lora24_s7.npy").astype(
    float
)
S = [
    Fc1 @ cc1.T + ci1,
    Fc2 @ cc1.T + ci1,
    ((Fc1 + Fc2) / 2) @ ((cc1 + cc2) / 2).T + (ci1 + ci2) / 2,
    Lcent[ref_rows],
    Fc2 @ cc2.T + ci2,
]
PLAIN = [F1 @ pc1.T + pi1, F2 @ pc2.T + pi2, Loof[[id2row[i] for i in i1]], Lplain24[ref_rows]]
E = np.mean(S + PLAIN, axis=0)

vw = TfidfVectorizer(
    analyzer="word", ngram_range=(1, 2), max_features=40000, sublinear_tf=True, min_df=2
)
vc = TfidfVectorizer(
    analyzer="char_wb", ngram_range=(3, 5), max_features=40000, sublinear_tf=True, min_df=2
)
X = sp.hstack([vw.fit_transform(texts), vc.fit_transform(texts)]).tocsr().astype(np.float32)
norm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel() + 1e-9)
Xn = sp.diags(1 / norm) @ X
Sm = (Xn @ Xn.T).toarray()
np.fill_diagonal(Sm, 0)
Dm = 1 - Sm
Dm = (Dm + Dm.T) / 2
np.fill_diagonal(Dm, 0)
Z = linkage(squareform(Dm, checks=False), method="average")


def sizes_at(k):
    lab = fcluster(Z, k, criterion="maxclust")
    return lab, [np.where(lab == c)[0] for c in np.unique(lab)]


res = {}
print("k : min_size  max_size  singleton?  BA")
for k in range(20, 45):
    lab, inf = sizes_at(k)
    sizes = [len(x) for x in inf]
    b = ba_mixed(E, inf)
    res[k] = {
        "min": min(sizes),
        "max": max(sizes),
        "n_singletons": sum(1 for s in sizes if s < 2),
        "ba": float(b),
    }
    print(
        f"{k:2d}: {min(sizes):4d} {max(sizes):7d}  {sum(1 for s in sizes if s < 2):4d}      {b:.6f}"
    )

# structural k-hat: largest k with min size >= threshold (no labels)
for thr in [2, 8, 12, 15]:
    ks = [k for k in range(15, 45) if res.get(k, {}).get("min", 0) >= thr]
    khat = max(ks) if ks else None
    lab, inf = sizes_at(khat)
    b = ba_mixed(E, inf)
    print(f"threshold {thr}: k_hat={khat} BA={b:.6f} | >=0.765? {b >= 0.765}")
    res[f"khat_thr{thr}"] = {"khat": khat, "ba": float(b)}

true_k = len(set(g))
print(f"\ntrue k={true_k}; k=30 BA={res[30]['ba']:.6f}")
meta = {
    "script": "87_structural_k.py",
    "true_prompts": true_k,
    "sweep": {str(k): res[k] for k in res if isinstance(k, int)},
    "note": "label-free k via cluster-size structure (18 models/prompt constraint)",
}
(OUT / "structural_k_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/structural_k_meta.json")
print("Experiment 87 complete.")
