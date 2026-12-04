#!/usr/bin/env python3
"""123 - CANONICAL GATE: k=2 cross-fitted stacking of all available OOF signals.

The hidden test has 1-3 passages per prompt (field evidence), so full-18 Hungarian
is an invalid deployment proxy. This gate evaluates everything in the k=2 regime:
for each outer fold, weights are fit on the OTHER 4 folds via k=2 subsampling,
then applied to k=2 subsamples of the held-out fold. No weight sees its eval fold.
Signals: 6 from exp95 + Mistral7B + OLMo2-7B = 8.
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
g = train["prompt_id"].values
N = len(train)
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}


def normz(A):
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6)


# ---- gather the 6 exp95 signals (exact same loading) ----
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


# ---- add Mistral / OLMo2 OOF ----
def load_oof(f):
    d = pd.read_csv(ROOT / "assets/inputs/new_oof" / f)
    P = np.zeros((N, K), dtype=float)
    vals = d[CLASSES].values
    ids = d["id"].astype(str).values
    for i in range(len(d)):
        P[id2row[ids[i]]] = vals[i]
    return np.log(np.clip(P, 1e-9, 1))


SIG["MIS"] = load_oof("oof_mistral7b.csv")
SIG["OLM"] = load_oof("oof_olmo2_7b.csv")

names = list(SIG)
Z = {k: normz(v) for k, v in SIG.items()}
assert all(np.isfinite(Z[k]).all() for k in names), [
    k for k in names if not np.isfinite(Z[k]).all()
]
print(
    "signals:",
    {k: round(float(balanced_accuracy_score(y, SIG[k].argmax(1))), 4) for k in names},
    flush=True,
)

folds = np.load(U / "folds.npy")
prompts = list(dict.fromkeys(g))
groups = [np.where(g == p)[0] for p in prompts]


def k2sample(idx_list, seed):
    rng = np.random.default_rng(seed)
    sel = []
    gr = []
    for idx in idx_list:
        s = rng.choice(idx, size=min(2, len(idx)), replace=False)
        sel.extend(s.tolist())
        gr.append(np.arange(len(sel) - len(s), len(sel)))
    return np.array(sel), gr


def k2_argmax(L, idx_list, nseed=12):
    return float(
        np.mean(
            [
                balanced_accuracy_score(y[s], L[s].argmax(1))
                for s, _ in [k2sample(idx_list, sd) for sd in range(nseed)]
            ]
        )
    )


# per-signal k=2 argmax over full set
print("\nper-signal k=2 argmax:", flush=True)
for k in names:
    print(f"  {k:4s} {k2_argmax(Z[k], groups):.4f}", flush=True)

# ---- cross-fitted stacking: fit weights on 4 folds via k=2 BA, apply to held-out ----
pred_cross = np.full(N, -1, dtype=int)
chosen = {}
for f in range(5):
    tr_rows = np.where(folds != f)[0]
    te_rows = np.where(folds == f)[0]
    tr_groups = [np.intersect1d(idx, tr_rows) for idx in groups]
    tr_groups = [x for x in tr_groups if len(x) >= 2]
    Xall = np.stack([Z[k] for k in names], axis=0)  # (S,N,K) full matrix, global indices
    # fit on k=2 subsamples pooled across training folds (fixed seeds)
    sub_list = [k2sample(tr_groups, sd)[0] for sd in range(8)]
    yfit = np.concatenate([y[s] for s in sub_list])
    Xfit = np.concatenate([Xall[:, s, :].transpose(1, 0, 2) for s in sub_list], axis=0)

    # Xfit shape (n_sub, S, K)
    def loss(w):
        w = np.abs(w)
        w /= w.sum() + 1e-9
        L = np.tensordot(w, Xfit.transpose(1, 0, 2), axes=1)
        return -balanced_accuracy_score(yfit, L.argmax(1))

    best = None
    bestv = -1
    for seed in range(3):
        rng = np.random.default_rng(seed)
        w0 = rng.random(len(names))
        r = minimize(loss, w0, method="Nelder-Mead", options={"maxiter": 50})
        if -r.fun > bestv:
            bestv, best = -r.fun, np.abs(r.x) / np.abs(r.x).sum()
    chosen[f] = {k: float(round(v, 3)) for k, v in zip(names, best)}
    # apply to held-out fold: k=2 subsamples, argmax (deployment = no Hungarian)
    te_groups = [np.intersect1d(idx, te_rows) for idx in groups]
    te_groups = [x for x in te_groups if len(x) >= 2]
    accs = []
    for sd in range(12):
        s, gr = k2sample(te_groups, sd)
        Lte = np.tensordot(best, np.stack([Z[k][s] for k in names], axis=0), axes=1)
        accs.append(float(balanced_accuracy_score(y[s], Lte.argmax(1))))
    print(f" fold{f} fitBA={bestv:.4f} held_k2={np.mean(accs):.4f} w={chosen[f]}", flush=True)

ba_k2 = float(
    np.mean(
        [
            balanced_accuracy_score(
                y[s],
                np.tensordot(
                    [chosen[f][k] for k in names],
                    np.stack([Z[k][s] for k in names], axis=0),
                    axes=1,
                ).argmax(1),
            )
            for f, s in [
                (
                    f,
                    k2sample([np.intersect1d(idx, np.where(folds == f)[0]) for idx in groups], 42)[
                        0
                    ],
                )
                for f in range(5)
            ]
        ]
    )
)
print(f"\nCROSS-FITTED k=2 ARGMAX GATE = {ba_k2:.6f} | >=0.765? {ba_k2 >= 0.765}", flush=True)
meta = {
    "script": "123_k2_crossfit_gate.py",
    "gate": "k=2 subsampled argmax, weights fit on 4 folds, scored on 5th",
    "signals": names,
    "chosen_weights": chosen,
    "ba_k2_crossfit": ba_k2,
    "ge_target": bool(ba_k2 >= 0.765),
    "target_lb": 0.770,
    "note": "replaces invalid full-18 Hungarian gate",
}
(OUT / "k2_crossfit_gate_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/k2_crossfit_gate_meta.json", flush=True)
