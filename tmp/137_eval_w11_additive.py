#!/usr/bin/env python3
"""137 - Evaluate xiewenwei29 w11 base_probabilities as additive signal to current best gate.
outer0 guard PASSED (0.6652 < 0.75, consistent with rest 0.6556). Only 1403 rows covered.
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
D2 = ROOT / "assets/inputs/new_oof2"
D1 = ROOT / "assets/inputs/new_oof"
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
prompts = list(dict.fromkeys(g))
groups = [np.where(g == p)[0] for p in prompts]


def normz(A):
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6)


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


def load_csv(path):
    d = pd.read_csv(path)
    cols = list(d.columns)
    P = np.full((N, K), np.nan)
    cmap = []
    for c in CLASSES:
        cmap.append(next((x for x in [c, "p_" + c, "pred_" + c] if x in cols), None))
    if any(x is None for x in cmap):
        return None
    vals = d[cmap].values.astype(float)
    ids = d["id"].astype(str).values
    for i in range(len(d)):
        P[id2row[ids[i]]] = vals[i]
    return np.log(np.clip(P, 1e-10, 1)) if np.isfinite(P).all() else None


# w11 base probabilities -> only 1403 rows
d = np.load(ROOT / "assets/inputs/new_oof4/w11_oof_eval.npz", allow_pickle=True)
ids = d["train_ids"].astype(str)
rows = np.array([id2row[i] for i in ids])
W11 = np.full((N, K), np.nan)
W11[rows] = np.log(np.clip(d["base_probabilities"], 1e-10, 1))
print(
    f"W11 coverage {len(rows)}/2699 full-BA(on covered)={balanced_accuracy_score(y[rows], d['base_probabilities'].argmax(1)):.4f}",
    flush=True,
)

# current best gate base from exp134 ALL_FULL mean weights (stable across folds)
U = ROOT / "assets/inputs/utkarsh/ntl_lora_v3"
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
C24 = np.full((N, K), np.nan)
for j in range(5):
    z = np.load(D / (f"job_{j}") / "valid_features.npz", allow_pickle=True)
    ids2, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(D / (f"job_{j}") / "readouts.npz", allow_pickle=True)
    perm = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([train.set_index("id").loc[i, "prompt_id"] for i in ids2])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    rr = np.array([id2row[i] for i in ids2])
    C24[rr] = (Fc @ r["center_coef"].T + r["center_intercept"])[:, perm]
SIG = {
    "U": normz(np.load(U / "lora_oof_logits.npy").astype(float)),
    "T": normz(np.load(U / "tfidf_oof_scores.npy").astype(float)),
    "C24": normz(C24),
    "MIS": normz(load_csv(D1 / "oof_mistral7b.csv")),
    "OLM": normz(load_csv(D1 / "oof_olmo2_7b.csv")),
    "MB": normz(np.load(OUT / "modernbert_oof_logits.npy").astype(float)),
    "L3": normz(load_csv(D2 / "oof_llama3_8b_lora.csv")),
    "Q14": normz(load_csv(D2 / "oof_qwen3_14b_lora.csv")),
    "Q8": normz(load_csv(D2 / "oof_qwen3_8b_lora.csv")),
    "TSVM": normz(load_csv(D2 / "oof_tfidf_svm.csv")),
    "LGB": normz(load_csv(D2 / "ens3_lgbm_w3_oof_proba.csv")),
}
# mean weights from exp134 ALL_FULL (fold-averaged)
W = {
    "U": 0.021,
    "T": 0.057,
    "C24": 0.203,
    "MIS": 0.140,
    "OLM": 0.023,
    "MB": 0.105,
    "L3": 0.117,
    "Q14": 0.038,
    "Q8": 0.173,
    "TSVM": 0.027,
    "LGB": 0.093,
}
L = sum(w * SIG[k] for k, w in W.items())
print(f"BASE k2={k2_ba(L):.4f}", flush=True)


# W11 as log-prob -> normalise only over covered rows
def norm_cov(A, rows):
    B = A[rows]
    B = (B - B.mean(1, keepdims=True)) / (B.std(1, keepdims=True) + 1e-6)
    return B


Wc = norm_cov(W11, rows)
corr = float(np.corrcoef(Wc.ravel(), L[rows].ravel())[0, 1])
print(f"W11 corr to base on covered rows={corr:.3f}", flush=True)
# only evaluate on covered rows for blending (fallback base elsewhere)
res = {}
for w in [0.1, 0.15, 0.2, 0.25, 0.3, 0.4]:
    Lb = L.copy()
    Lb[rows] = (1 - w) * L[rows] + w * Wc
    a = k2_ba(Lb)
    res[w] = a
    print(f"  w_w11={w:.2f} k2={a:.4f}", flush=True)
best = max(res, key=lambda k: res[k])
print(f"BEST w={best} k2={res[best]:.4f} | >=0.765? {res[best] >= 0.765}", flush=True)
json.dump(
    {
        "w11_full_ba_covered": float(
            balanced_accuracy_score(y[rows], d["base_probabilities"].argmax(1))
        ),
        "corr": corr,
        "by_w": res,
        "best_w": best,
        "best_k2": res[best],
    },
    open(OUT / "w11_additive_meta.json", "w"),
    indent=2,
)
print("saved", flush=True)
