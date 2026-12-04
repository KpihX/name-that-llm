#!/usr/bin/env python3
"""98_constrained_clustering.py - Close the inferred-group gap by enforcing the competition's
KNOWN structural constraint: ~18 models per prompt (group sizes 17-18 in train).

exp97: average-linkage k=150 on 2699 yields clusters up to size 36 (two prompts merged)
and singletons -> inferred BA 0.7409 vs oracle 0.7702. Here we post-process the clustering
label-free: split any cluster >18 by recursive median bisection, merge singletons into the
nearest cluster with room. Then Hungarian. No labels used; encodes only the 18-models rule.
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment, minimize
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
y = np.array([CLASSES.index(m) for m in train["model"]])
g = train["prompt_id"].values
N = len(train)
texts = train["text"].astype(str).tolist()
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}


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


# rebuild cross-fitted Lstack
U = ROOT / "assets/inputs/utkarsh/ntl_lora_v3"
SIG = {}
SIG["U"] = np.load(U / "lora_oof_logits.npy").astype(float)
SIG["T"] = np.load(U / "tfidf_oof_scores.npy").astype(float)
df = pd.read_parquet(ROOT / "assets/inputs/atlas/oof_all.parquet")
rows = np.array([id2row[i] for i in df["id"].astype(str)])
S = np.full((N, K), np.nan)
LL = np.full((N, K), np.nan)
S[rows] = np.column_stack([df[f"S_{c}"].values for c in CLASSES])
LL[rows] = np.column_stack([df[f"LL_{c}"].values for c in CLASSES])
SIG["S"] = S
SIG["LL"] = LL
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
C24 = np.full((N, K), np.nan)
for j in range(5):
    z = np.load(D / (f"job_{j}") / "valid_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(D / (f"job_{j}") / "readouts.npz", allow_pickle=True)
    perm = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([train.set_index("id").loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    rr = np.array([id2row[i] for i in ids])
    C24[rr] = (Fc @ r["center_coef"].T + r["center_intercept"])[:, perm]
SIG["C24"] = C24
SIG["D"] = np.load(
    ROOT / "assets/inputs/oof_logits/oof_logits_runB_lucasboesen_lora24_s7.npy"
).astype(float)
names = list(SIG)
Z = {k: normz(v) for k, v in SIG.items()}
folds = np.load(U / "folds.npy")
Lstack = np.zeros((N, K))
for f in range(5):
    tr = np.where(folds != f)[0]
    te = np.where(folds == f)[0]
    Xtr = np.stack([Z[k][tr] for k in names], axis=0)
    ytr = y[tr]

    def loss(w):
        w = np.abs(w)
        w /= w.sum() + 1e-9
        return -balanced_accuracy_score(ytr, np.tensordot(w, Xtr, axes=1).argmax(1))

    best = None
    bestv = -1
    for seed in range(3):
        rng = np.random.default_rng(seed)
        r = minimize(loss, rng.random(len(names)), method="Nelder-Mead", options={"maxiter": 60})
        if -r.fun > bestv:
            bestv, best = -r.fun, np.abs(r.x) / np.abs(r.x).sum()
    Lstack[te] = np.tensordot(best, np.stack([Z[k][te] for k in names], axis=0), axes=1)
oracle = ba_mixed(Lstack, [np.where(g == p)[0] for p in dict.fromkeys(g)])
np.save(OUT / "oof_stack_logits.npy", Lstack)
print(f"oracle={oracle:.6f} (Lstack saved)")

# TF-IDF similarity
vw = TfidfVectorizer(
    analyzer="word", ngram_range=(1, 2), max_features=60000, sublinear_tf=True, min_df=2
)
vc = TfidfVectorizer(
    analyzer="char_wb", ngram_range=(3, 5), max_features=60000, sublinear_tf=True, min_df=3
)
X = sp.hstack([vw.fit_transform(texts), vc.fit_transform(texts)]).tocsr().astype(np.float32)
norm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel() + 1e-9)
Xn = sp.diags(1 / norm) @ X
Sim = (Xn @ Xn.T).toarray()
np.fill_diagonal(Sim, 0)
Dm = 1 - Sim
Dm = (Dm + Dm.T) / 2
np.fill_diagonal(Dm, 0)
Zl = linkage(squareform(Dm, checks=False), method="average")


def constrained(groups, Sim, maxsz=18, minsz=2):
    out = []
    for grp in groups:
        grp = list(grp)
        while len(grp) > maxsz:
            # split by average-linkage bisection on sub-similarity
            sub = Sim[np.ix_(grp, grp)]
            Zsub = linkage(squareform((1 - sub).clip(0, 2), checks=False), method="average")
            lab = fcluster(Zsub, 2, criterion="maxclust")
            out.append(np.array(grp)[lab == 1])
            grp = np.array(grp)[lab == 2].tolist()
        if len(grp) >= minsz:
            out.append(np.array(grp))
        else:
            # merge singleton into nearest existing group with room
            i = grp[0]
            bestg = None
            bestsc = -1
            for j, gg in enumerate(out):
                if len(gg) >= maxsz:
                    continue
                sc = Sim[i, gg].max()
                if sc > bestsc:
                    bestsc, bestg = sc, j
            if bestg is not None:
                out[bestg] = np.concatenate([out[bestg], [i]])
            else:
                out.append(np.array(grp))
    return out


results = {}
for k0 in [120, 140, 150, 165, 180, 200]:
    lab = fcluster(Zl, k0, criterion="maxclust")
    gr = [np.where(lab == c)[0] for c in np.unique(lab)]
    b0 = ba_mixed(Lstack, gr)
    gc = constrained(gr, Sim)
    b1 = ba_mixed(Lstack, gc)
    sizes = [len(x) for x in gc]
    results[f"k{k0}_raw"] = float(b0)
    results[f"k{k0}_constrained"] = float(b1)
    print(
        f"k0={k0}: raw={b0:.6f} constrained={b1:.6f} groups={len(gc)} size[{min(sizes)},{max(sizes)}]"
    )

best = max(results.values())
bestk = max(results, key=lambda k: results[k])
print(f"\nBEST inferred={bestk}={best:.6f} | >=0.765? {best >= 0.765} | oracle={oracle:.6f}")
meta = {
    "script": "98_constrained_clustering.py",
    "oracle": float(oracle),
    "results": results,
    "best": float(best),
    "best_key": bestk,
    "ge_target": bool(best >= 0.765),
    "note": "label-free structural constraint (<=18 per group, merge singletons) on TF-IDF clustering",
}
(OUT / "constrained_clustering_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/constrained_clustering_meta.json")
print("Experiment 98 complete.")
