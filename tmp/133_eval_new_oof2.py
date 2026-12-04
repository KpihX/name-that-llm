#!/usr/bin/env python3
"""133 - Evaluate the Nov OOF-drop wave (antopil, gougou1, naka, exp020) in k=2 regime.
Align by id (verified 2699/2699). Handle column prefixes p_ / pred_ / plain.
Log-probs for blending; report standalone k=2 argmax BA and correlation to stack.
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
DIR = ROOT / "assets/inputs/new_oof2"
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


def load(fname):
    d = pd.read_csv(DIR / fname)
    cols = list(d.columns)
    P = np.full((N, K), np.nan)
    # resolve column for each class: plain, p_, pred_
    cmap = []
    for c in CLASSES:
        found = next((x for x in [c, "p_" + c, "pred_" + c] if x in cols), None)
        cmap.append(found)
    if any(x is None for x in cmap):
        return None
    vals = d[cmap].values.astype(float)
    ids = d["id"].astype(str).values
    for i in range(len(d)):
        P[id2row[ids[i]]] = vals[i]
    return P


res = {}
LOG = {}
files = [
    "oof_llama3_8b_lora.csv",
    "oof_qwen3_14b_lora.csv",
    "oof_qwen3_8b_lora.csv",
    "oof_tfidf_svm.csv",
    "oof_4b.csv",
    "lgbm_r005_oof_proba.csv",
    "ens3_lgbm_w3_oof_proba.csv",
    "exp020_offsets_blend_linear_oof.csv",
    "exp020_offsets_blend_modernbert_oof.csv",
]
for f in files:
    P = load(f)
    if P is None or not np.isfinite(P).all():
        print(f"{f:44s} SKIP", flush=True)
        continue
    L = np.log(np.clip(P, 1e-10, 1))
    ba = k2_ba(L)
    fa = balanced_accuracy_score(y, L.argmax(1))
    short = f.replace(".csv", "")
    res[short] = {"k2_argmax": ba, "full_argmax": float(fa)}
    LOG[short] = L
    print(f"{f:44s} full={fa:.4f} k2={ba:.4f}", flush=True)


# Correlation to current best stack C24_MIS_MB (rebuild quickly)
def normz(A):
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6)


U = ROOT / "assets/inputs/utkarsh/ntl_lora_v3"
folds = np.load(U / "folds.npy")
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
d = pd.read_csv(ROOT / "assets/inputs/new_oof" / "oof_mistral7b.csv")
P = np.zeros((N, K))
vals = d[CLASSES].values
ids = d["id"].astype(str).values
for i in range(len(d)):
    P[id2row[ids[i]]] = vals[i]
MIS = np.log(np.clip(P, 1e-9, 1))
MB = np.load(OUT / "modernbert_oof_logits.npy").astype(float)
base = normz(C24) * 0.45 + normz(MIS) * 0.37 + normz(MB) * 0.18
print(f"\nBASE C24_MIS_MB k2={k2_ba(base):.4f}", flush=True)
for name, L in LOG.items():
    corr = float(np.corrcoef(normz(L).ravel(), normz(base).ravel())[0, 1])
    for w in [0.1, 0.2, 0.3]:
        bl = (1 - w) * base + w * normz(L)
        print(f"  +{name[:28]:28s} w={w:.1f} k2={k2_ba(bl):.4f} corr={corr:.3f}", flush=True)
    res[name]["corr_to_base"] = corr
json.dump(res, open(OUT / "new_oof2_eval_meta.json", "w"), indent=2)
print("saved", flush=True)
