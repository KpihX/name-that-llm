#!/usr/bin/env python3
"""77_pvv_oof_ensemble.py - Add pierrevanvolsem's OOF probability backbones (3 independent
models over all 2699 rows) to the ensemble, cross-fitted on 5 prompt-disjoint folds.

OOF CSVs: oof_probs_Qwen__Qwen3.5-0.8B_full_poolmean.csv,
          oof_probs_Qwen__Qwen3.5-4B_lora16_poolmean.csv,
          oof_probs_linear_ext_regen.csv
Each has one column per class (18) over 2699 train rows. Align by id or row order.
Combines with dariushafshar OOF logits. Hungarian per fold; cross-fit weights on 4 folds -> 5th.
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
PVV = ROOT / "assets/inputs/oof_pvv_fast"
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
N = len(y)


def hungarian(L, groups):
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    out = np.zeros(len(L), dtype=int)
    for idx in groups:
        cols = np.arange(K)[: len(idx)]
        rr, cc = linear_sum_assignment(-np.log(np.clip(P[np.ix_(idx, cols)], 1e-12, 1)))
        for a, b in zip(rr, cc):
            out[idx[a]] = cols[b]
    return out


def load_pvv(path):
    df = pd.read_csv(path)
    cols = [c for c in df.columns if c not in ("id", "row_id", "index")]
    # align
    if "id" in df.columns:
        id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}
        rows = df["id"].astype(str).map(id2row)
        if rows.isna().any():
            return None
        P = np.zeros((N, len(cols)))
        P[rows.values, :] = df[cols].values
    else:
        if len(df) != N:
            return None
        P = df[cols].values
    if P.shape[1] != K:
        return None
    return np.log(np.clip(P, 1e-9, 1))


files = sorted(PVV.glob("oof_probs_*.csv"))
print(f"pvv OOF files: {[f.name for f in files]}")
sources = {}
for f in files:
    L = load_pvv(f)
    if L is None:
        print(f"  [skip] {f.name}: shape/align mismatch")
        continue
    sources[f.stem.replace("oof_probs_", "")] = L
    print(f"  [load] {f.name}: {L.shape}")
# dariushafshar
dpath = ROOT / "assets/inputs/oof_logits/oof_logits_runB_lucasboesen_lora24_s7.npy"
if dpath.exists():
    sources["lora24_oof"] = np.load(dpath).astype(float)
    fold = np.load(ROOT / "assets/inputs/oof_logits/fold_runB_lucasboesen_lora24_s7.npy").astype(
        int
    )
else:
    print("N/D dariushafshar")
    raise SystemExit(0)
if len(sources) < 2:
    print("N/D: need >=2 OOF sources")
    raise SystemExit(0)


def ba_hung_folds(L):
    pred = np.zeros(N, dtype=int)
    for f in range(5):
        ix = np.where(fold == f)[0]
        gi = g[ix]
        pred[ix] = hungarian(L[ix], [np.where(gi == p)[0] for p in dict.fromkeys(gi)])
    return balanced_accuracy_score(y, pred)


print("\nsingles:")
for nm, L in sources.items():
    print(f"  {nm:35s} hung={ba_hung_folds(L):.6f}")

names = list(sources)
Lstack = np.stack([sources[n] for n in names])
# equal-weight ensemble (no tuning)
Leq = Lstack.mean(0)
ba_eq = ba_hung_folds(Leq)
print(
    f"\nequal-weight ensemble ({len(names)} sources) hung={ba_eq:.6f} | >=0.765? {ba_eq >= 0.765}"
)

# cross-fitted weights on 4 folds -> 5th (2-source simple grids pairwise with dariushafshar)
base_name = "lora24_oof"
Lb = sources[base_name]
cross_pred = np.zeros(N, dtype=int)
chosen = {}
for f in range(5):
    tr = np.where(fold != f)[0]
    te = np.where(fold == f)[0]
    best_w, best_ba = None, -1
    for w in np.linspace(0, 1, 21):
        L = w * Leq + (1 - w) * Lb
        gi = g[tr]
        p = hungarian(L[tr], [np.where(gi == q)[0] for q in dict.fromkeys(gi)])
        b = balanced_accuracy_score(y[tr], p)
        if b > best_ba:
            best_ba, best_w = b, w
    chosen[f] = float(best_w)
    gi = g[te]
    cross_pred[te] = hungarian(
        (best_w * Leq + (1 - best_w) * Lb)[te], [np.where(gi == q)[0] for q in dict.fromkeys(gi)]
    )
ba_cross = balanced_accuracy_score(y, cross_pred)
print(f"cross-fitted (eq vs lora24_oof) BA={ba_cross:.6f} weights={chosen}")
rng = np.random.default_rng(42)
boots = []
for _ in range(1000):
    s = rng.integers(0, N, N)
    boots.append(balanced_accuracy_score(y[s], cross_pred[s]))
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"bootstrap IC95=[{lo:.6f},{hi:.6f}]")
meta = {
    "script": "77_pvv_oof_ensemble.py",
    "split": "2699 5-fold OOF",
    "sources": names,
    "single_ba": {n: float(ba_hung_folds(sources[n])) for n in names},
    "equal_ensemble_ba": float(ba_eq),
    "cross_fitted_ba": float(ba_cross),
    "chosen_weights": chosen,
    "bootstrap_ci": [float(lo), float(hi)],
    "ge_target": bool(max(ba_eq, ba_cross) >= 0.765),
}
(OUT / "pvv_oof_ensemble_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/pvv_oof_ensemble_meta.json")
print("Experiment 77 complete.")
