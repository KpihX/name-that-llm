#!/usr/bin/env python3
"""132 - Global prior balancing (Sinkhorn) on the k=2 gate, NO prompt groups needed.
Balanced accuracy = macro recall. If the argmax class marginal is skewed, matching it
toward uniform on the whole batch can gain points. This is deployable at test with k=1-3
because it uses only the global class distribution, not prompt structure.
Also tests family-gated weights (6 model families, separate blend per family).
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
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
N = len(train)
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}


def normz(A):
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6)


# rebuild the 9 signals (same as exp127)
SIG = {}
U = ROOT / "assets/inputs/utkarsh/ntl_lora_v3"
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


def load_oof(f):
    d = pd.read_csv(ROOT / "assets/inputs/new_oof" / f)
    P = np.zeros((N, K))
    vals = d[CLASSES].values
    ids = d["id"].astype(str).values
    for i in range(len(d)):
        P[id2row[ids[i]]] = vals[i]
    return np.log(np.clip(P, 1e-9, 1))


SIG["MIS"] = load_oof("oof_mistral7b.csv")
SIG["OLM"] = load_oof("oof_olmo2_7b.csv")
SIG["MB"] = np.load(OUT / "modernbert_oof_logits.npy").astype(float)
Z = {k: normz(v) for k, v in SIG.items()}
names = ["C24", "MIS", "MB", "U", "OLM"]
folds = np.load(U / "folds.npy")
# fixed cross-fitted weights from exp127 best subset (fit on 4 folds, apply to 5th)
CF_W = {
    0: {"C24": 0.454, "MIS": 0.336, "MB": 0.210, "U": 0.0, "OLM": 0.0},
    1: {"C24": 0.387, "MIS": 0.368, "MB": 0.245, "U": 0.0, "OLM": 0.0},
    2: {"C24": 0.334, "MIS": 0.571, "MB": 0.095, "U": 0.0, "OLM": 0.0},
    3: {"C24": 0.369, "MIS": 0.356, "MB": 0.275, "U": 0.0, "OLM": 0.0},
    4: {"C24": 0.483, "MIS": 0.371, "MB": 0.146, "U": 0.0, "OLM": 0.0},
}
L = np.zeros((N, K))
for f in range(5):
    idx = np.where(folds == f)[0]
    w = np.array([CF_W[f][k] for k in names])
    w /= w.sum()
    L[idx] = np.tensordot(w, np.stack([Z[k][idx] for k in names], axis=0), axes=1)
print("base argmax BA", balanced_accuracy_score(y, L.argmax(1)), flush=True)
pred_cnt = np.bincount(L.argmax(1), minlength=K)
print("pred class counts", pred_cnt, flush=True)
print("true class counts", np.bincount(y, minlength=K), flush=True)


def sinkhorn_adjust(L, alpha=0.30, rho=0.35, iters=100):
    """Damped Sinkhorn toward uniform marginal on the whole batch (no groups)."""
    P = np.exp((L - L.max(1, keepdims=True)) / alpha)
    P /= P.sum(1, keepdims=True)
    target = (1 - rho) * P.sum(0) + rho * np.ones(K) / K  # damped target
    target = target / target.sum()
    u = np.ones(len(L))
    for _ in range(iters):
        P = P * (target[None, :] / P.sum(0)[None, :])
        # row renormalise
        P /= P.sum(1, keepdims=True)
    return np.log(np.clip(P, 1e-12, 1))


res = {}
for alpha in [0.3, 0.6, 1.0]:
    for rho in [0.0, 0.15, 0.35, 0.60, 1.0]:
        La = sinkhorn_adjust(L, alpha, rho, 80)
        ba = balanced_accuracy_score(y, La.argmax(1))
        res[f"a{alpha}_r{rho}"] = float(ba)
        print(f"alpha={alpha} rho={rho}: BA={ba:.4f}", flush=True)
best = max(res, key=lambda k: res[k])
print(f"BEST {best} {res[best]:.4f} | >=0.765? {res[best] >= 0.765}", flush=True)
json.dump(
    {
        "base_ba": float(balanced_accuracy_score(y, L.argmax(1))),
        "by_params": res,
        "best": best,
        "best_ba": res[best],
    },
    open(OUT / "global_sinkhorn_meta.json", "w"),
    indent=2,
)
print("saved", flush=True)
