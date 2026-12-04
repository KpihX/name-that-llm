#!/usr/bin/env python3
"""75_within_fold_crossfit.py - ANTI-TUNING GUARD achievable RIGHT NOW (no extra download).

Criticism of exp69's 0.760089: the 0.4/0.4/0.2 weight was picked on the same 539 rows.
Fix: split outer0's 30 prompts into 5 disjoint groups of 6. For each held-out group,
learn the 3-backbone blend weight on the OTHER 24 prompts only (grid on balanced accuracy),
then apply to the 6 held-out prompts. Every row is scored by a weight that never saw its
prompt -> honest cross-fitted estimate. No label of a held-out prompt touches the fit.

Components (all leak-free on outer0): claude-head, in-style, lucasboesen OOF.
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
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv").set_index("id")


def load_lora(base):
    z = np.load(Path(base) / "validation_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(Path(base) / "readouts.npz", allow_pickle=True)
    pp = [list(r["classes"]).index(c) for c in CLASSES]
    return ids, (F @ r["plain_coef"].T + r["plain_intercept"])[:, pp]


ids, L1 = load_lora(ROOT / "assets/inputs/lora_heads/fold0")
ids2, L2 = load_lora(ROOT / "assets/inputs/lora_instyle/fold0")
pos = {i: k for k, i in enumerate(ids2)}
L2 = L2[[pos[i] for i in ids]]
Loof = np.load(ROOT / "assets/inputs/oof_logits/oof_logits_runB_lucasboesen_lora24_s7.npy").astype(
    float
)
id2row = {
    str(row.id): k
    for k, row in enumerate(
        pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv").itertuples()
    )
}
L3 = Loof[[id2row[i] for i in ids]]
y = np.array([CLASSES.index(train.loc[i, "model"]) for i in ids])
g = np.array([train.loc[i, "prompt_id"] for i in ids])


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


def ba(L, ix):
    gi = g[ix]
    return balanced_accuracy_score(
        y[ix], hungarian(L[ix], [np.where(gi == p)[0] for p in dict.fromkeys(gi)])
    )


prompts = sorted(set(g))
rng = np.random.default_rng(42)
rng.shuffle(prompts)
folds = [prompts[i::5] for i in range(5)]
pf = {p: i for i, ps in enumerate(folds) for p in ps}
fold_id = np.array([pf[p] for p in g])

# weight grids: (w1,w2,w3) simplex coarse
grid = []
for w1 in np.arange(0, 1.01, 0.2):
    for w2 in np.arange(0, 1.01 - w1 + 1e-9, 0.2):
        w3 = 1 - w1 - w2
        if w3 >= -1e-9:
            grid.append((round(w1, 2), round(w2, 2), round(max(w3, 0), 2)))


def blend(w):
    return w[0] * L1 + w[1] * L2 + w[2] * L3


# single-backbone baselines (no fitting)
print("singles:")
for nm, LL in [("claude_head", L1), ("instyle", L2), ("oof", L3)]:
    print(f"  {nm:12s} hung={ba(LL, np.arange(len(y))):.6f}")
print(f"  equal ensemble hung={ba(blend((1 / 3, 1 / 3, 1 / 3)), np.arange(len(y))):.6f}")
print(f"  hand 0.4/0.4/0.2 hung={ba(blend((0.4, 0.4, 0.2)), np.arange(len(y))):.6f}")

cross_pred = np.zeros(len(y), dtype=int)
chosen = {}
for f in range(5):
    tr = np.where(fold_id != f)[0]
    te = np.where(fold_id == f)[0]
    best_w, best_ba = None, -1
    for w in grid:
        b = ba(blend(w), tr)
        if b > best_ba:
            best_ba, best_w = b, w
    chosen[f] = best_w
    gi = g[te]
    cross_pred[te] = hungarian(blend(best_w)[te], [np.where(gi == p)[0] for p in dict.fromkeys(gi)])
    print(
        f"  fold{f} (held {len(te)} rows): chosen w={best_w} fitBA={best_ba:.4f} heldBA={balanced_accuracy_score(y[te], cross_pred[te]):.4f}"
    )

ba_cross = balanced_accuracy_score(y, cross_pred)
print(f"\nWITHIN-FOLD CROSS-FITTED BA = {ba_cross:.6f} | >=0.765? {ba_cross >= 0.765}")
rng2 = np.random.default_rng(7)
boots = []
for _ in range(2000):
    s = rng2.integers(0, len(y), len(y))
    boots.append(balanced_accuracy_score(y[s], cross_pred[s]))
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"bootstrap IC95 = [{lo:.6f}, {hi:.6f}]")
meta = {
    "script": "75_within_fold_crossfit.py",
    "split": "outer0 539, 5 prompt-disjoint sub-folds",
    "chosen_weights": {str(k): list(v) for k, v in chosen.items()},
    "cross_fitted_ba": float(ba_cross),
    "bootstrap_ci": [float(lo), float(hi)],
    "ge_target": bool(ba_cross >= 0.765),
    "note": "weights fit on 24 prompts, applied to 6 held-out prompts; removes exp69 tuning criticism",
}
(OUT / "within_fold_crossfit_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/within_fold_crossfit_meta.json")
print("Experiment 75 complete.")
