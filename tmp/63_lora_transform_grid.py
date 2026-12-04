#!/usr/bin/env python3
"""63_lora_transform_grid.py - Structural transform grid on the leak-free LoRA fold0 features.

All readouts are PRETRAINED (no label-dependent fitting here). Transforms are structural:
prompt-centering (transductive, label-free), Claude gate (pretrained coefs), Hungarian/
Sinkhorn (label-free assignment using only the one-per-prompt structure). Grid reports the
full surface; any chosen config MUST be re-confirmed on the independent multi-fold heads.
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
BASE = ROOT / "assets/inputs/lora_heads"

z = np.load(BASE / "fold0/validation_features.npz", allow_pickle=True)
ids, F = z["ids"].tolist(), z["features"].astype(np.float64)
r = np.load(BASE / "fold0/readouts.npz", allow_pickle=True)
classes = r["classes"].tolist()
cclasses = r["claude_classes"].tolist()
cidx = [classes.index(c) for c in cclasses]
K = len(classes)
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv").set_index("id")
y = np.array([classes.index(train.loc[i, "model"]) for i in ids])
g = np.array([train.loc[i, "prompt_id"] for i in ids])
groups = [np.where(g == grp)[0] for grp in dict.fromkeys(g)]
print(f"features={F.shape} K={K} prompts={len(groups)} group_sizes={sorted(set(map(len, groups)))}")

# centered features (label-free transductive)
Fc = F.copy()
for idx in groups:
    Fc[idx] -= F[idx].mean(0, keepdims=True)

Lp = F @ r["plain_coef"].T + r["plain_intercept"]
Lc = Fc @ r["center_coef"].T + r["center_intercept"]
Lg = F @ r["claude_coef"].T + r["claude_intercept"]  # 5-way within-claude


def softmax(L, T=1.0):
    E = np.exp((L - L.max(1, keepdims=True)) / T)
    return E / E.sum(1, keepdims=True)


def hungarian(P):
    C = -np.log(np.clip(P, 1e-12, 1))
    out = np.zeros(len(P), dtype=int)
    for idx in groups:
        cols = np.arange(K)[: len(idx)]
        rr, cc = linear_sum_assignment(C[np.ix_(idx, cols)])
        for a, b in zip(rr, cc):
            out[idx[a]] = cols[b]
    return out


def claude_gate(P, gate_L=None):
    Q = P.copy()
    mask = np.isin(P.argmax(1), cidx)
    if mask.any() and gate_L is not None:
        s = softmax(gate_L[mask])
        Q[np.flatnonzero(mask)] = 0.0
        Q[np.ix_(np.flatnonzero(mask), cidx)] = s
    return Q


def ba(pred):
    return balanced_accuracy_score(y, pred)


results = {}
# 1) plain / center, argmax + Hungarian
for name, L in [("plain", Lp), ("center", Lc)]:
    P = softmax(L)
    results[f"{name}_argmax"] = ba(P.argmax(1))
    results[f"{name}_hungarian"] = ba(hungarian(P))
    results[f"{name}_gate_hungarian"] = ba(hungarian(claude_gate(P, Lg)))

# 2) logit-space blend plain+center (both pretrained, structural mix)
for w in [0.25, 0.5, 0.75]:
    Lb = (1 - w) * Lp + w * Lc
    P = softmax(Lb)
    results[f"blend{w}_argmax"] = ba(P.argmax(1))
    results[f"blend{w}_hungarian"] = ba(hungarian(P))
    results[f"blend{w}_gate_hungarian"] = ba(hungarian(claude_gate(P, Lg)))

# 3) temperature on the center Hungarian (structural softening)
for T in [0.5, 0.75, 1.5, 2.0]:
    P = softmax(Lc, T)
    results[f"center_hung_T{T}"] = ba(hungarian(P))


# 4) Sinkhorn (entropy-regularized, label-free) on center logits
def sinkhorn(L, alpha=1.0, iters=60):
    C = -L / max(alpha, 1e-6)
    P = np.exp(C - C.max(1, keepdims=True))
    for idx in groups:
        sub = P[idx]
        cols = np.arange(K)[: len(idx)]
        sub = sub[:, cols]
        for _ in range(iters):
            sub = sub / np.maximum(sub.sum(1, keepdims=True), 1e-12)
            sub = sub / np.maximum(sub.sum(0, keepdims=True), 1e-12)
        P[np.ix_(idx, cols)] = sub
    return P


for a in [0.05, 0.1, 0.2, 0.5]:
    P = sinkhorn(Lc, a)
    results[f"center_sinkhorn_a{a}"] = ba(P.argmax(1))

for k in sorted(results, key=lambda x: -results[x])[:15]:
    print(f"  {k:28s} {results[k]:.6f}")

best_k = max(results, key=lambda k: results[k])
best = results[best_k]
print(f"\nBEST {best_k} = {best:.6f} | >=0.765? {best >= 0.765}")

# Bootstrap CI on the best config's predictions
Pc = softmax(Lc)
if "gate" in best_k:
    pred = hungarian(claude_gate(Pc, Lg))
elif "blend" in best_k:
    w = float(best_k.split("blend")[1].split("_")[0])
    pred = hungarian(softmax((1 - w) * Lp + w * Lc))
elif "T" in best_k:
    pred = hungarian(softmax(Lc, float(best_k.split("T")[1])))
elif "sinkhorn" in best_k:
    pred = sinkhorn(Lc, float(best_k.split("a")[1])).argmax(1)
else:
    pred = hungarian(Pc)
rng = np.random.default_rng(42)
boots = []
for _ in range(2000):
    s = rng.integers(0, len(y), len(y))
    boots.append(balanced_accuracy_score(y[s], pred[s]))
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"bootstrap 95% CI = [{lo:.6f}, {hi:.6f}]")

meta = {
    "script": "63_lora_transform_grid.py",
    "fold": "lora24 outer0 539 leak-free",
    "results": {k: float(v) for k, v in results.items()},
    "best_key": best_k,
    "best": float(best),
    "bootstrap_ci": [float(lo), float(hi)],
    "ge_target": bool(best >= 0.765),
    "caveat": "config selected on this fold; MUST reconfirm on independent multi-fold heads before promotion",
}
(OUT / "lora_transform_grid_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/lora_transform_grid_meta.json")
print("Experiment 63 complete.")
