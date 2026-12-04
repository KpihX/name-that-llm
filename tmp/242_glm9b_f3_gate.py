#!/usr/bin/env python3
"""F1/F2 guard scoring for mathleteutd glm9v3 OOF. CPU-only, local project.
Mirrors tmp/165_guarded_accept_v4.py (normz signals, baseref weights, corr<0.88).
"""

import json, warnings

warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/kpihx/Labs/Pro/Kaggle/name-that-llm")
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
K = 18
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
y = np.array([CLASSES.index(m) for m in train["model"]])
N = len(train)
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}


def normz(X):
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-6)


def load_csv(p):
    d = pd.read_csv(p)
    cols = list(d.columns)
    cmap = [next((x for x in [c, "p_" + c, "pred_" + c] if x in cols), None) for c in CLASSES]
    assert all(x is not None for x in cmap), f"missing cols {p}"
    Q = np.full((N, K), np.nan)
    v = d[cmap].values.astype(float)
    ids = d["id"].astype(str).values
    for i in range(len(d)):
        Q[id2row[ids[i]]] = v[i]
    assert np.isfinite(Q).all(), f"unmapped rows {p}"
    return np.log(np.clip(Q, 1e-10, 1))


U = ROOT / "assets/inputs/utkarsh/ntl_lora_v3"
D1 = ROOT / "assets/inputs/new_oof"
D2 = ROOT / "assets/inputs/new_oof2"
MIR = ROOT / "assets/inputs/oof_mirror"
C24 = np.full((N, K), np.nan)
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
for j in range(5):
    zz = np.load(D / f"job_{j}/valid_features.npz", allow_pickle=True)
    ids, F = zz["ids"].tolist(), zz["features"].astype(float)
    r = np.load(D / f"job_{j}/readouts.npz", allow_pickle=True)
    p2 = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([train.set_index("id").loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    rr = np.array([id2row[i] for i in ids])
    C24[rr] = (Fc @ r["center_coef"].T + r["center_intercept"])[:, p2]
sig = {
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
    "TS": np.load(MIR / "assets__outputs__ts14b_oof_logits.npy").astype(float),
}
Z = {k: normz(v) for k, v in sig.items()}
W = {
    "U": 0.010,
    "T": 0.028,
    "C24": 0.094,
    "MIS": 0.069,
    "OLM": 0.011,
    "MB": 0.047,
    "L3": 0.056,
    "Q14": 0.019,
    "Q8": 0.084,
    "TSVM": 0.014,
    "LGB": 0.046,
    "TS": 0.45,
}
baseref = sum(w * Z[k] for k, w in W.items())

# --- F3 cross-fitted gate (mirrors tmp/165_guarded_accept_v4.py) ---
folds = np.load(U / "folds.npy")
prompts = list(dict.fromkeys(train["prompt_id"].values))
groups = [np.where(train["prompt_id"].values == p)[0] for p in prompts]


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


from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score

FIX = {"TS": 0.45}


def gate(Z):
    names = list(Z.keys())
    fixed_idx = {names.index(k): v for k, v in FIX.items()}
    free = [i for i in range(len(names)) if i not in fixed_idx]
    detail = {}
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        Xtr = np.stack([Z[k][tr] for k in names], axis=0)
        Xte = np.stack([Z[k][te] for k in names], axis=0)

        def build(v):
            w = np.zeros(len(names))
            for i, val in fixed_idx.items():
                w[i] = val
            v = np.abs(v)
            v /= v.sum() + 1e-9
            for i, j in enumerate(free):
                w[j] = v[i] * (1 - sum(fixed_idx.values()))
            return w

        def loss(v):
            return -balanced_accuracy_score(y[tr], np.tensordot(build(v), Xtr, axes=1).argmax(1))

        best = None
        bestv = -1
        for seed in range(4):
            rr = minimize(
                loss,
                np.random.default_rng(seed).random(len(free)),
                method="Nelder-Mead",
                options={"maxiter": 70},
            )
            if -rr.fun > bestv:
                bestv, best = -rr.fun, build(rr.x)
        w = best
        teg = k2_groups(te)
        accs = []
        for sd in range(16):
            s = sample(teg, sd)
            local = np.array([np.where(te == r)[0][0] for r in s])
            Lg = np.tensordot(w, Xte[:, local], axes=1)
            accs.append(float(balanced_accuracy_score(y[s], Lg.argmax(1))))
        detail[f] = float(np.mean(accs))
    return float(np.mean(list(detail.values())))


b0 = gate(Z)
print(f"BASELINE gate = {b0:.9f} (ref 0.743654553)", flush=True)
assert abs(b0 - 0.7436545527933395) < 1e-6, "baseline mismatch - ABORT"
C = np.load(OUT / "glm9b_glm9v3_centered_oof.npy").astype(float)
Z2 = dict(Z)
Z2["GLM9V3"] = normz(C)
b1 = gate(Z2)
gain = b1 - b0
res2 = {"baseline": b0, "gate_with_glm9v3": b1, "F3_gain": gain, "F3_pass": bool(gain > 0.005)}
json.dump(res2, open(OUT / "glm9b_f3_gate_meta.json", "w"), indent=2)
print(
    f"GATE+glm9v3 = {b1:.9f} | F3 gain={gain:+.6f} {'PASS' if gain > 0.005 else 'FAIL'}", flush=True
)
