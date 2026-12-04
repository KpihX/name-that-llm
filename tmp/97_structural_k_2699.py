#!/usr/bin/env python3
"""97_structural_k_2699.py - Close the inferred-group gap on the 2699 OOF stacking.

exp96 showed oracle groups 0.7702 but fixed-k TF-IDF inferred groups only 0.7409.
On outer0, the STRUCTURAL k criterion (max #clusters before a singleton appears) recovered
exactly the 30 true prompts. Apply it here on 2699 (150 prompts), and ALSO try clustering
in the LoRA feature space (style signal) vs TF-IDF. Goal: inferred-group proxy >= 0.765.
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


# rebuild cross-fitted Lstack (deterministic)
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
print(f"oracle = {oracle:.6f}")

results = {}
# ---- similarity sources ----
sims = {}
vw = TfidfVectorizer(
    analyzer="word", ngram_range=(1, 2), max_features=60000, sublinear_tf=True, min_df=2
)
vc = TfidfVectorizer(
    analyzer="char_wb", ngram_range=(3, 5), max_features=60000, sublinear_tf=True, min_df=3
)
X = sp.hstack([vw.fit_transform(texts), vc.fit_transform(texts)]).tocsr().astype(np.float32)
norm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel() + 1e-9)
Xn = sp.diags(1 / norm) @ X
Stf = (Xn @ Xn.T).toarray()
np.fill_diagonal(Stf, 0)
sims["tfidf"] = Stf
# lora24 raw features similarity (mean-pool 8 layers) over all 2699
Fall = np.zeros((N, C24.shape[1]) if False else (N, 32768), dtype=np.float32)
# reload features to build similarity
for j in range(5):
    z = np.load(D / (f"job_{j}") / "valid_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(np.float32)
    rr = np.array([id2row[i] for i in ids])
    Fall[rr] = F
Fn = normz(Fall)
Slf = (Fn @ Fn.T) / Fn.shape[1]
np.fill_diagonal(Slf, 0)
sims["lora_feat"] = Slf


def structural_k(Sim, name):
    Dm = 1 - Sim
    Dm = (Dm + Dm.T) / 2
    np.fill_diagonal(Dm, 0)
    Zl = linkage(squareform(Dm, checks=False), method="average")
    # candidate k near expected 150 (#prompts); structural = largest k before singleton
    out = {}
    for k in range(140, 201):
        lab = fcluster(Zl, k, criterion="maxclust")
        gr = [np.where(lab == c)[0] for c in np.unique(lab)]
        mn = min(len(x) for x in gr)
        mx = max(len(x) for x in gr)
        if mn >= 2 and mx <= 18:
            out[k] = (gr, mn, mx)
    return out


for sname, Sim in sims.items():
    cand = structural_k(Sim, sname)
    print(
        f"\n{sname}: structural candidates (min>=2,max<=18): {[k for k in cand][:8]} ... {[k for k in cand][-5:] if cand else []}"
    )
    for k, (gr, mn, mx) in list(cand.items())[:3] + list(cand.items())[-3:]:
        b = ba_mixed(Lstack, gr)
        results[f"{sname}_struct_k{k}"] = float(b)
        print(f"  k={k} size[{mn},{mx}] BA={b:.6f}")
    # also fixed k=150 for reference
    Dm = 1 - Sim
    Dm = (Dm + Dm.T) / 2
    np.fill_diagonal(Dm, 0)
    Zl = linkage(squareform(Dm, checks=False), method="average")
    lab = fcluster(Zl, 150, criterion="maxclust")
    gr = [np.where(lab == c)[0] for c in np.unique(lab)]
    b = ba_mixed(Lstack, gr)
    results[f"{sname}_fixed150"] = float(b)
    print(f"  fixed k=150: BA={b:.6f}")

best = max(results.values())
bestk = max(results, key=lambda k: results[k])
print(f"\nBEST inferred = {bestk}={best:.6f} | >=0.765? {best >= 0.765} | oracle={oracle:.6f}")
meta = {
    "script": "97_structural_k_2699.py",
    "oracle": float(oracle),
    "results": results,
    "best": float(best),
    "best_key": bestk,
    "ge_target": bool(best >= 0.765),
    "note": "structural label-free k + LoRA-feature clustering for deployment-faithful groups on 2699",
}
(OUT / "structural_k_2699_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/structural_k_2699_meta.json")
print("Experiment 97 complete.")
