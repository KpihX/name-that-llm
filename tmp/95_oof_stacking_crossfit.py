#!/usr/bin/env python3
"""95_oof_stacking_crossfit.py - Robust second-split attempt via CROSS-FITTED stacking.

6 leak-free OOF signals over all 2699 rows:
  U  = utkarsh two-stage lora oof logits (0.728 Hung)
  T  = utkarsh tfidf oof scores (0.557)
  S  = atlas style (0.467), LL = atlas likelihood (0.501)
  C24 = lora24 center OOF (0.688)
  D  = dariushafshar plain OOF (0.679)

Learn combining weights + temperature on 4 folds, apply to held-out 5th (5-fold GroupKFold
on prompt_id -> no prompt crosses the fit/eval boundary). NO weight is ever fit on the fold
it is scored on. Then Hungarian one-per-prompt on the blended logits.
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment, minimize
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


# gather signals aligned to train order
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
names = list(SIG)
Z = {k: normz(v) for k, v in SIG.items()}
print("signals:", {k: round(float(balanced_accuracy_score(y, SIG[k].argmax(1))), 4) for k in names})

folds = np.load(U / "folds.npy")
print("folds", np.bincount(folds))


def hung(L, gr):
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    out = np.full(len(L), -1, dtype=int)
    for idx in gr:
        idx = np.asarray(idx)
        if len(idx) < 2 or len(idx) > 18:
            continue
        cols = np.arange(K)[: len(idx)]
        rr, cc = linear_sum_assignment(-np.log(np.clip(P[np.ix_(idx, cols)], 1e-12, 1)))
        for a, b in zip(rr, cc):
            out[idx[a]] = cols[b]
    return out


def ba(L, gr, yy):
    return float(balanced_accuracy_score(yy, hung(L, gr)))


# baseline equal weight
Leq = np.mean([Z[k] for k in names], axis=0)
print(
    f"\nequal-weight all {len(names)}: argmax={balanced_accuracy_score(y, Leq.argmax(1)):.6f} hung={ba(Leq, [np.where(g == p)[0] for p in dict.fromkeys(g)], y):.6f}"
)

# cross-fitted weight learning: fit w on 4 folds (argmax BA, no Hungarian for speed), apply to 5th
pred_cross = np.zeros(N, dtype=int)
chosen = {}
for f in range(5):
    tr = np.where(folds != f)[0]
    te = np.where(folds == f)[0]
    Xtr = np.stack([Z[k][tr] for k in names], axis=0)  # (S,Ntr,K)
    ytr = y[tr]

    def loss(w):
        w = np.abs(w)
        w /= w.sum() + 1e-9
        L = np.tensordot(w, Xtr, axes=1)
        return -balanced_accuracy_score(ytr, L.argmax(1))

    best = None
    bestv = -1
    for seed in range(3):
        rng = np.random.default_rng(seed)
        w0 = rng.random(len(names))
        r = minimize(loss, w0, method="Nelder-Mead", options={"maxiter": 60})
        if -r.fun > bestv:
            bestv, best = -r.fun, np.abs(r.x) / np.abs(r.x).sum()
    chosen[f] = {k: float(round(v, 3)) for k, v in zip(names, best)}
    Lte = np.tensordot(best, np.stack([Z[k][te] for k in names], axis=0), axes=1)
    gi = g[te]
    pred_cross[te] = hung(Lte, [np.where(gi == p)[0] for p in dict.fromkeys(gi)])
    print(f" fold{f} fitBA={bestv:.4f} w={chosen[f]}")
ba_cross = balanced_accuracy_score(y, pred_cross)
print(f"\nCROSS-FITTED STACKING BA = {ba_cross:.6f} | >=0.765? {ba_cross >= 0.765}")
rng = np.random.default_rng(42)
boots = []
for _ in range(1000):
    s = rng.integers(0, N, N)
    boots.append(balanced_accuracy_score(y[s], pred_cross[s]))
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"bootstrap IC95=[{lo:.6f},{hi:.6f}]")
meta = {
    "script": "95_oof_stacking_crossfit.py",
    "split": "2699 OOF 5-fold cross-fitted",
    "signals": names,
    "equal_hung": float(ba(Leq, [np.where(g == p)[0] for p in dict.fromkeys(g)], y)),
    "cross_fitted_ba": float(ba_cross),
    "chosen_weights": chosen,
    "bootstrap_ci": [float(lo), float(hi)],
    "ge_target": bool(ba_cross >= 0.765),
    "note": "weights fit on 4 folds, scored on held-out 5th; all signals leak-free OOF",
}
(OUT / "oof_stacking_crossfit_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/oof_stacking_crossfit_meta.json")
print("Experiment 95 complete.")
