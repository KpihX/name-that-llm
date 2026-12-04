#!/usr/bin/env python3
"""162 - Diagnose whether the 13-signal Nelder-Mead gate is optimiser-limited.
A constrained optimum (TS=0.45) gave 0.7437. If the unconstrained 12-signal gate
is BELOW that, the optimiser is broken; adding any 13th signal cannot be trusted.
"""

import warnings

warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score

ROOT = Path("/tmp/ntl")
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
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}


def normz(X):
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-6)


U = ROOT / "assets/inputs/utkarsh/ntl_lora_v3"


def load_csv(p):
    d = pd.read_csv(p)
    cols = list(d.columns)
    Q = np.full((N, K), np.nan)
    cmap = [next((x for x in [c, "p_" + c, "pred_" + c] if x in cols), None) for c in CLASSES]
    v = d[cmap].values.astype(float)
    ids = d["id"].astype(str).values
    for i in range(len(d)):
        Q[id2row[ids[i]]] = v[i]
    return np.log(np.clip(Q, 1e-10, 1)) if np.isfinite(Q).all() else None


D1 = ROOT / "assets/inputs/new_oof"
D2 = ROOT / "assets/inputs/new_oof2"
C24 = np.full((N, K), np.nan)
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
for j in range(5):
    zz = np.load(D / (f"job_{j}") / "valid_features.npz", allow_pickle=True)
    ids, F = zz["ids"].tolist(), zz["features"].astype(float)
    r = np.load(D / (f"job_{j}") / "readouts.npz", allow_pickle=True)
    p2 = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([train.set_index("id").loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    rr = np.array([id2row[i] for i in ids])
    C24[rr] = (Fc @ r["center_coef"].T + r["center_intercept"])[:, p2]
SIG = {
    "U": np.load(U / "lora_oof_logits.npy").astype(float),
    "T": np.load(U / "tfidf_oof_scores.npy").astype(float),
    "C24": C24,
    "MIS": load_csv(D1 / "oof_mistral7b.csv"),
    "OLM": load_csv(D1 / "oof_olmo2_7b.csv"),
    "MB": np.load(OUT / "modernbert_oof_logits.npy").astype(float),
    "L3": load_csv(D2 / "oof_llama3_8b_lora.csv"),
    "Q14": load_csv(D2 / "oof_qwen3_14b_lora.csv"),
    "Q8": load_csv(D2 / "oof_qwen3_8b_lora.csv"),
    "TSVM": load_csv(D2 / "oof_tfidf_svm.csv"),
    "LGB": load_csv(D2 / "ens3_lgbm_w3_oof_proba.csv"),
    "TS": np.load(OUT / "ts14b_oof_logits.npy").astype(float),
}
SIG["CAND"] = np.load(OUT / "../inputs/llama8b_centered_group_oof.npy").astype(float)
Z = {k: normz(v) for k, v in SIG.items()}
folds = np.load(U / "folds.npy")
prompts = list(dict.fromkeys(g))
groups = [np.where(g == p)[0] for p in prompts]


def k2_groups(rows):
    rs = set(rows.tolist())
    return [
        np.intersect1d(idx, np.array(sorted(rs)))
        for idx in groups
        if len(np.intersect1d(idx, np.array(sorted(rs)))) >= 2
    ]


def sample(gs, seed):
    rng = np.random.default_rng(seed)
    sel = []
    for idx in gs:
        sel.extend(rng.choice(idx, size=min(2, len(idx)), replace=False).tolist())
    return np.array(sel)


def gate(names, pin=None, maxiter=70, nseeds=4):
    detail = {}
    wts = []
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        Xtr = np.stack([Z[k][tr] for k in names], axis=0)

        def loss(v):
            v = np.abs(v)
            v /= v.sum() + 1e-9
            if pin:
                w = np.zeros(len(names))
                for k, val in pin.items():
                    w[names.index(k)] = val
                rest = [i for i, k in enumerate(names) if k not in pin]
                s = v.sum()
                for i, idx in enumerate(rest):
                    w[idx] = v[i] / s * (1 - sum(pin.values()))
            else:
                w = v
            return -balanced_accuracy_score(y[tr], np.tensordot(w, Xtr, axes=1).argmax(1))

        best = None
        bestv = -1
        for seed in range(nseeds):
            rr = minimize(
                loss,
                np.random.default_rng(seed).random(len(names)),
                method="Nelder-Mead",
                options={"maxiter": maxiter},
            )
            if -rr.fun > bestv:
                bestv, best = -rr.fun, np.abs(rr.x) / np.abs(rr.x).sum()
        wts.append(best)
        teg = k2_groups(te)
        accs = []
        for sd in range(16):
            s = sample(teg, sd)
            Lg = np.tensordot(best, np.stack([Z[k][s] for k in names], axis=0), axes=1)
            accs.append(float(balanced_accuracy_score(y[s], Lg.argmax(1))))
        detail[f] = float(np.mean(accs))
    return float(np.mean(list(detail.values()))), wts


base = [k for k in Z if k != "CAND"]
alln = list(Z.keys())
print("12-signal gate (no CAND), stock optimiser:", round(gate(base)[0], 6), flush=True)
print("12-signal gate pinned TS=0.45:", round(gate(base, pin={"TS": 0.45})[0], 6), flush=True)
print(
    "12-signal gate pinned TS=0.45,C24=0.10:",
    round(gate(base, pin={"TS": 0.45, "C24": 0.10})[0], 6),
    flush=True,
)
print("13-signal gate, CAND pinned 0.0:", round(gate(alln, pin={"CAND": 0.0})[0], 6), flush=True)
print(
    "13-signal gate, CAND pinned 0.001:", round(gate(alln, pin={"CAND": 0.001})[0], 6), flush=True
)
print("13-signal gate stock:", round(gate(alln)[0], 6), flush=True)
print(
    "13-signal gate maxiter=300,nseeds=8:",
    round(gate(alln, maxiter=300, nseeds=8)[0], 6),
    flush=True,
)
v, w = gate(alln, maxiter=300, nseeds=8)
print(
    "mean learned weights:",
    {k: round(float(np.mean([x[i] for x in w])), 4) for i, k in enumerate(alln)},
    flush=True,
)
