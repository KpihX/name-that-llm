#!/usr/bin/env python3
"""148 - Apply the BLOCKING guard to each fold of the ts14b OOF signal.
F1 outer0<0.75 HARD reject (before any gain), F2 corr<0.88, F3 cross-fit gain>+0.005.
If ALL folds pass, integrate into the 0.6985 gate and require >=0.765.
Runs on brochet GPU host.
"""

import warnings

warnings.filterwarnings("ignore")
import json
import sys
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
N = len(train)
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}


def normz(A):
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6)


p = OUT / "ts14b_oof_logits.npy"
if not p.exists():
    print("EXTRACTION INCOMPLETE", flush=True)
    raise SystemExit(0)
L = np.load(p)
z = np.load(
    ROOT
    / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24/outer0/validation_features.npz",
    allow_pickle=True,
)
o0 = np.array([id2row[i] for i in z["ids"].tolist()])
m0 = np.zeros(N, bool)
m0[o0] = True
folds = np.load(ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy")

# full BA and outer0 per fold
print(f"TS14B full BA={balanced_accuracy_score(y, L.argmax(1)):.4f}", flush=True)
a0 = float((L[m0].argmax(1) == y[m0]).mean())
print(f"TS14B outer0={a0:.4f} rest={float((L[~m0].argmax(1) == y[~m0]).mean()):.4f}", flush=True)
F1 = a0 < 0.75
if not F1:
    print(f"REJECT F1: outer0={a0:.4f}>0.75 (CONTAMINATED) - STOP", flush=True)
    json.dump({"reject": "F1", "outer0": a0}, open(OUT / "ts14b_guard_meta.json", "w"), indent=2)
    raise SystemExit(0)

# rebuild base gate (same as exp134 ALL_FULL) from local npy assets on host
U = ROOT / "assets/inputs/utkarsh/ntl_lora_v3"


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


D1 = ROOT / "assets/inputs/new_oof"
D2 = ROOT / "assets/inputs/new_oof2"
C24 = np.full((N, K), np.nan)
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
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
SIG = {
    "U": np.load(U / "lora_oof_logits.npy").astype(float),
    "C24": C24,
    "MIS": load_csv(D1 / "oof_mistral7b.csv"),
    "MB": np.load(OUT / "modernbert_oof_logits.npy").astype(float),
    "L3": load_csv(D2 / "oof_llama3_8b_lora.csv"),
    "Q14": load_csv(D2 / "oof_qwen3_14b_lora.csv"),
    "Q8": load_csv(D2 / "oof_qwen3_8b_lora.csv"),
    "TSVM": load_csv(D2 / "oof_tfidf_svm.csv"),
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
    "TSVM": 0.027,
    "LGB": 0.093,
}
base = sum(w * normz(SIG[k]) for k, w in W.items())
Z = {k: normz(v) for k, v in SIG.items()}
Z["TS"] = normz(L)
names = list(Z.keys())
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


def gate(nms):
    detail = {}
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        Xtr = np.stack([Z[k][tr] for k in nms], axis=0)

        def loss(w):
            w = np.abs(w)
            w /= w.sum() + 1e-9
            return -balanced_accuracy_score(y[tr], np.tensordot(w, Xtr, axes=1).argmax(1))

        best = None
        bestv = -1
        for seed in range(5):
            r = minimize(
                loss,
                np.random.default_rng(seed).random(len(nms)),
                method="Nelder-Mead",
                options={"maxiter": 80},
            )
            if -r.fun > bestv:
                bestv, best = -r.fun, np.abs(r.x) / np.abs(r.x).sum()
        teg = k2_groups(te)
        accs = []
        for sd in range(16):
            s = sample(teg, sd)
            Lg = np.tensordot(best, np.stack([Z[k][s] for k in nms], axis=0), axes=1)
            accs.append(float(balanced_accuracy_score(y[s], Lg.argmax(1))))
        detail[f] = float(np.mean(accs))
    return float(np.mean(list(detail.values()))), detail


# F2 correlation
corr = float(np.corrcoef(normz(L).ravel(), base.ravel())[0, 1])
print(f"F2 corr={corr:.3f}", flush=True)
F2 = corr < 0.88
# F3 gain
b0, _ = gate([k for k in names if k != "TS"])
b1, d1 = gate(names)
gain = b1 - b0
print(f"F3 base={b0:.4f} with_TS={b1:.4f} gain={gain:+.4f}", flush=True)
F3 = gain > 0.005
print(f"GUARD F1={F1} F2={F2} F3={F3} | ALL={'PASS' if F1 and F2 and F3 else 'FAIL'}", flush=True)
meta = {
    "full_ba": float(balanced_accuracy_score(y, L.argmax(1))),
    "outer0": a0,
    "corr": corr,
    "base_gate": b0,
    "with_ts14b": b1,
    "gain": gain,
    "F1": bool(F1),
    "F2": bool(F2),
    "F3": bool(F3),
    "ge_target": bool(b1 >= 0.765),
    "fold_detail": d1,
}
json.dump(meta, open(OUT / "ts14b_guard_meta.json", "w"), indent=2)
print("saved", flush=True)
