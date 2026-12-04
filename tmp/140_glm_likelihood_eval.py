#!/usr/bin/env python3
"""140 - Evaluate GLM likelihood token-statistics as a NEW signal family.
Train GLM log-probs (2699 rows, 25 features x2 models) -> LogisticRegression OOF
(prompt-grouped 5-fold), then outer0 guard + correlation + direct cross-fit gain.
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
GL = ROOT / "assets/inputs/glm_like"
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


def normz(A):
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6)


# aggregate features per model
FEAT = {}
for nm in ["glm53", "glm53flash"]:
    d = pd.read_csv(GL / f"{nm}_train_part000_features.csv").set_index("id")
    cols = [c for c in d.columns if c != "id"]
    X = np.full((N, len(cols)), np.nan)
    ids = d.index.astype(str)
    for i in range(len(d)):
        X[id2row[ids[i]]] = d[cols].iloc[i].values
    FEAT[nm] = (X, cols)
    print(nm, "features", len(cols), "finite", np.isfinite(X).all(), flush=True)

folds = np.load(ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy")


def oof_logits(X, cols):
    L = np.full((N, K), np.nan)
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        sc = StandardScaler().fit(X[tr])
        Xtr = sc.transform(X[tr])
        Xte = sc.transform(X[te])
        m = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xtr, y[tr])
        L[te] = m.predict_log_proba(Xte)
    return L


Lg = {nm: oof_logits(*FEAT[nm]) for nm in FEAT}
# outer0 guard
z = np.load(
    ROOT
    / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24/outer0/validation_features.npz",
    allow_pickle=True,
)
o0 = np.array([id2row[i] for i in z["ids"].tolist()])
m0 = np.zeros(N, bool)
m0[o0] = True
for nm, L in Lg.items():
    a0 = (L[m0].argmax(1) == y[m0]).mean()
    a1 = (L[~m0].argmax(1) == y[~m0]).mean()
    print(
        f"{nm:12s} full={balanced_accuracy_score(y, L.argmax(1)):.4f} outer0={a0:.4f} rest={a1:.4f}",
        flush=True,
    )
# current gate base
U = ROOT / "assets/inputs/utkarsh/ntl_lora_v3"
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
C24 = np.full((N, K), np.nan)
for j in range(5):
    zz = np.load(D / (f"job_{j}") / "valid_features.npz", allow_pickle=True)
    ids, F = zz["ids"].tolist(), zz["features"].astype(float)
    r = np.load(D / (f"job_{j}") / "readouts.npz", allow_pickle=True)
    perm = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([train.set_index("id").loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    rr = np.array([id2row[i] for i in ids])
    C24[rr] = (Fc @ r["center_coef"].T + r["center_intercept"])[:, perm]


def load_csv(path):
    d = pd.read_csv(path)
    cols = list(d.columns)
    P = np.full((N, K), np.nan)
    cmap = []
    for c in CLASSES:
        cmap.append(next((x for x in [c, "p_" + c, "pred_" + c] if x in cols), None))
    vals = d[cmap].values.astype(float)
    ids = d["id"].astype(str).values
    for i in range(len(d)):
        P[id2row[ids[i]]] = vals[i]
    return np.log(np.clip(P, 1e-10, 1))


D1 = ROOT / "assets/inputs/new_oof"
D2 = ROOT / "assets/inputs/new_oof2"
SIG = {
    "U": np.load(U / "lora_oof_logits.npy").astype(float),
    "C24": C24,
    "MIS": load_csv(D1 / "oof_mistral7b.csv"),
    "MB": np.load(OUT / "modernbert_oof_logits.npy").astype(float),
    "L3": load_csv(D2 / "oof_llama3_8b_lora.csv"),
    "Q14": load_csv(D2 / "oof_qwen3_14b_lora.csv"),
    "Q8": load_csv(D2 / "oof_qwen3_8b_lora.csv"),
    "LGB": load_csv(D2 / "ens3_lgbm_w3_oof_proba.csv"),
}
W = {
    "U": 0.021,
    "C24": 0.203,
    "MIS": 0.140,
    "MB": 0.105,
    "L3": 0.117,
    "Q14": 0.038,
    "Q8": 0.173,
    "LGB": 0.093,
}
base = sum(w * normz(SIG[k]) for k, w in W.items())
prompts = list(dict.fromkeys(g))
groups = [np.where(g == p)[0] for p in prompts]


def k2_ba(L, nseed=20):
    a = []
    for sd in range(nseed):
        rng = np.random.default_rng(sd)
        sel = []
        for idx in groups:
            sel.extend(rng.choice(idx, size=min(2, len(idx)), replace=False).tolist())
        sel = np.array(sel)
        a.append(balanced_accuracy_score(y[sel], L[sel].argmax(1)))
    return float(np.mean(a))


print(f"BASE k2={k2_ba(base):.4f}", flush=True)
res = {}
for nm, L in Lg.items():
    corr = float(np.corrcoef(normz(L).ravel(), base.ravel())[0, 1])
    best = None
    for w in [0.05, 0.1, 0.15, 0.2, 0.3]:
        a = k2_ba((1 - w) * base + w * normz(L))
        if best is None or a > best[1]:
            best = (w, a)
        print(f"  +{nm} w={w:.2f} k2={a:.4f} corr={corr:.3f}", flush=True)
    res[nm] = {"corr": corr, "best_w": best[0], "best_k2": best[1]}
json.dump(res, open(OUT / "glm_likelihood_meta.json", "w"), indent=2)
print("saved", flush=True)
