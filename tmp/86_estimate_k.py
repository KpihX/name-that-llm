#!/usr/bin/env python3
"""86_estimate_k.py - Robustness fix: estimate the NUMBER of prompt groups from the text
instead of fixing k=30. Test several silhouette/linkage criteria; pick k WITHOUT using labels.
Then score the 0.771 ensemble with inferred groups at the data-driven k.

If a label-free criterion recovers k≈30 on outer0, the proxy LB becomes 0.771 robustly.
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
from sklearn.metrics import balanced_accuracy_score, silhouette_score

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
    return balanced_accuracy_score(y, pred), int(m.sum())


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
id2row = {str(rr.id): k for k, rr in enumerate(train.itertuples())}
S = [
    Fc1 @ cc1.T + ci1,
    Fc2 @ cc1.T + ci1,
    ((Fc1 + Fc2) / 2) @ ((cc1 + cc2) / 2).T + (ci1 + ci2) / 2,
    Lcent[ref_rows],
    Fc2 @ cc2.T + ci2,
]
PLAIN = [F1 @ pc1.T + pi1, F2 @ pc2.T + pi2, Loof[[id2row[i] for i in i1]], Lplain24[ref_rows]]
E = np.mean(S + PLAIN, axis=0)
print(f"true #prompts = {len(set(g))}; oracle BA = {ba_mixed(E, groups)[0]:.6f}")

# build similarity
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

# label-free k estimators
res = {}
for crit in ["maxclust", "distance"]:
    for k in range(24, 40):
        if crit == "maxclust":
            lab = fcluster(Z, k, criterion="maxclust")
        else:
            lab = (
                fcluster(Z, k / 539.0, criterion="distance")
                if False
                else fcluster(Z, -np.log(max(k / 539.0, 1e-6)), criterion="distance")
            )
        inf = [np.where(lab == c)[0] for c in np.unique(lab)]
        sizes = [len(x) for x in inf]
        sc = silhouette_score(Sm, lab, metric="precomputed") if len(set(lab)) > 1 else -1
        b, ng = ba_mixed(E, inf)
        res[f"{crit}_{k}"] = {
            "k_eff": len(inf),
            "silhouette": float(sc),
            "size_min": min(sizes),
            "size_max": max(sizes),
            "ba": float(b),
            "grouped": ng,
        }
# silhouette-optimal k
best_sil = max([(v["silhouette"], kk) for kk, v in res.items() if kk.startswith("maxclust")])
print(
    f"silhouette-optimal k (maxclust): {best_sil[1]} sil={best_sil[0]:.4f} BA={res[best_sil[1]]['ba']:.6f}"
)
# print BA vs k
print("k vs BA (maxclust):")
for k in range(26, 37):
    r = res.get(f"maxclust_{k}")
    if r:
        print(f"  k={k}: k_eff={r['k_eff']} size[{r['size_min']},{r['size_max']}] BA={r['ba']:.6f}")
kopt = best_sil[1]
ba_opt = res[kopt]["ba"]
print(f"\nData-driven k BA = {ba_opt:.6f} | >=0.765? {ba_opt >= 0.765}")
meta = {
    "script": "86_estimate_k.py",
    "true_prompts": len(set(g)),
    "oracle_ba": float(ba_mixed(E, groups)[0]),
    "silhouette_optimal_k": kopt,
    "data_driven_ba": float(ba_opt),
    "ge_target": bool(ba_opt >= 0.765),
    "k_sweep": {k: res[k] for k in res if k.startswith("maxclust")},
}
(OUT / "estimate_k_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/estimate_k_meta.json")
print("Experiment 86 complete.")
