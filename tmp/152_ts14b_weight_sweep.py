#!/usr/bin/env python3
"""152 - Cross-fitted gate with TS14B weight CONSTRAINED to fixed levels.
For each fold: fit the OTHER 11 weights on 4 folds with TS weight pinned, score k=2 on 5th.
No weight ever sees its eval fold. Tests w_ts in 0.10..0.45 to see if more TS closes 0.0345.
"""

import warnings

warnings.filterwarnings("ignore")
import json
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


def normz(A):
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6)


U = ROOT / "assets/inputs/utkarsh/ntl_lora_v3"


def load_csv(path):
    d = pd.read_csv(path)
    cols = list(d.columns)
    Q = np.full((N, K), np.nan)
    cmap = []
    for c in CLASSES:
        cmap.append(next((x for x in [c, "p_" + c, "pred_" + c] if x in cols), None))
    vals = d[cmap].values.astype(float)
    ids = d["id"].astype(str).values
    for i in range(len(d)):
        Q[id2row[ids[i]]] = vals[i]
    return np.log(np.clip(Q, 1e-10, 1)) if np.isfinite(Q).all() else None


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


OTHER = [k for k in Z if k != "TS"]


def gate_pinned(wts):
    detail = {}
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        Xtr = np.stack([Z[k][tr] for k in OTHER], axis=0)

        def loss(v):
            v = np.abs(v)
            v /= v.sum() + 1e-9
            w = np.r_[v * (1 - wts), np.array([wts])]
            return -balanced_accuracy_score(
                y[tr],
                np.tensordot(w, np.stack([Z[k][tr] for k in list(Z)], axis=0), axes=1).argmax(1),
            )

        best = None
        bestv = -1
        for seed in range(4):
            r = minimize(
                loss,
                np.random.default_rng(seed).random(len(OTHER)),
                method="Nelder-Mead",
                options={"maxiter": 70},
            )
            if -r.fun > bestv:
                bestv, best = -r.fun, np.abs(r.x) / np.abs(r.x).sum()
        v = best * (1 - wts)
        w = np.r_[v, np.array([wts])]
        teg = k2_groups(te)
        accs = []
        for sd in range(16):
            s = sample(teg, sd)
            Lg = np.tensordot(w, np.stack([Z[k][s] for k in list(Z)], axis=0), axes=1)
            accs.append(float(balanced_accuracy_score(y[s], Lg.argmax(1))))
        detail[f] = float(np.mean(accs))
    return float(np.mean(list(detail.values())))


res = {}
for wts in [0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]:
    a = gate_pinned(wts)
    res[str(wts)] = a
    print(f"w_ts={wts:.2f} gate_k2={a:.6f} GE={a >= 0.765}", flush=True)
best = max(res, key=lambda k: res[k])
print(f"BEST w_ts={best} gate={res[best]} GE={res[best] >= 0.765}", flush=True)
json.dump(
    {"by_w_ts": res, "best_w": best, "best": res[best], "ge_target": bool(res[best] >= 0.765)},
    open(OUT / "ts14b_weight_sweep_meta.json", "w"),
    indent=2,
)
print("saved", flush=True)
