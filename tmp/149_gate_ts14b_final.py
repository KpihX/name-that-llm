#!/usr/bin/env python3
"""149 - Final gate: integrate TS14B (if guard passed) into the 0.6985 gate.
Requires gate_k2 >= 0.765 to declare goal met. Runs on brochet.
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


guard = json.load(open(OUT / "ts14b_guard_meta.json"))
print("GUARD", guard, flush=True)
if not (guard.get("F1") and guard.get("F2") and guard.get("F3")):
    print("TS14B REJECTED BY GUARD - gate unchanged 0.6985", flush=True)
    raise SystemExit(0)

L = np.load(OUT / "ts14b_oof_logits.npy")
U = ROOT / "assets/inputs/utkarsh/ntl_lora_v3"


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
    "TS": L,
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


def gate(names):
    detail = {}
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        Xtr = np.stack([Z[k][tr] for k in names], axis=0)

        def loss(w):
            w = np.abs(w)
            w /= w.sum() + 1e-9
            return -balanced_accuracy_score(y[tr], np.tensordot(w, Xtr, axes=1).argmax(1))

        best = None
        bestv = -1
        for seed in range(5):
            r = minimize(
                loss,
                np.random.default_rng(seed).random(len(names)),
                method="Nelder-Mead",
                options={"maxiter": 80},
            )
            if -r.fun > bestv:
                bestv, best = -r.fun, np.abs(r.x) / np.abs(r.x).sum()
        teg = k2_groups(te)
        accs = []
        for sd in range(16):
            s = sample(teg, sd)
            Lg = np.tensordot(best, np.stack([Z[k][s] for k in names], axis=0), axes=1)
            accs.append(float(balanced_accuracy_score(y[s], Lg.argmax(1))))
        detail[f] = (float(np.mean(accs)), {k: round(float(v), 3) for k, v in zip(names, best)})
    avg = float(np.mean([v[0] for v in detail.values()]))
    return avg, detail


base = [k for k in Z if k != "TS"]
b0, _ = gate(base)
b1, d1 = gate(list(Z.keys()))
print(f"BASE={b0:.6f} WITH_TS14B={b1:.6f} GE_TARGET={b1 >= 0.765}", flush=True)
for f, v in d1.items():
    print(f"  fold{f} held={v[0]:.4f} w={v[1]}", flush=True)
json.dump(
    {"base": b0, "with_ts14b": b1, "ge_target": bool(b1 >= 0.765), "fold_detail": d1},
    open(OUT / "k2_gate_ts14b_final_meta.json", "w"),
    indent=2,
)
print("saved", flush=True)
