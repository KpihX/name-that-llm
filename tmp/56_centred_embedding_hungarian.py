#!/usr/bin/env python3
"""56_centred_embedding_hungarian.py - Combine prompt-CENTRED embedding probs with Hungarian one-per-prompt assignment.

Follows the decisive signal from exp54: prompt-group centring on Qwen3-4B embeddings
lifted holdout 0.274 -> 0.443. This script re-computes the centred-embedding head's
probabilities (fast: cached .npy embeddings, no model load) and applies the Hungarian
one-per-prompt assignment (exp51/52, +0.08 on other bases) — then validates strictly
on the SAME 539-row prompt-disjoint holdout. Zero label leakage: centring uses only
unlabeled embeddings; Hungarian uses only predicted probs + prompt structure.
"""

import warnings

warnings.filterwarnings("ignore")

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
HOLD_IDS = [
    "p000",
    "p002",
    "p003",
    "p004",
    "p020",
    "p024",
    "p025",
    "p027",
    "p033",
    "p037",
    "p070",
    "p078",
    "p079",
    "p081",
    "p082",
    "p085",
    "p087",
    "p090",
    "p091",
    "p105",
    "p111",
    "p120",
    "p123",
    "p124",
    "p125",
    "p126",
    "p129",
    "p130",
    "p134",
    "p143",
]

train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
is_hold = train["prompt_id"].isin(HOLD_IDS).values
classes = np.array(sorted(train["model"].unique()))
cidx = {c: i for i, c in enumerate(classes)}
y_all = np.array([cidx[c] for c in train["model"]])
fit_idx, hold_idx = np.where(~is_hold)[0], np.where(is_hold)[0]
yfit, yhold = y_all[fit_idx], y_all[hold_idx]
pf = train.loc[fit_idx, "prompt_id"].values
ph = train.loc[hold_idx, "prompt_id"].values
print(f"fit={len(fit_idx)} holdout={len(hold_idx)} classes={len(classes)}")

E_fit = np.load(OUT / "E_official_fit.npy").astype(np.float64)
E_hold = np.load(OUT / "E_holdout.npy").astype(np.float64)
assert len(E_fit) == len(fit_idx) and len(E_hold) == len(hold_idx)


def group_center(E, prompt_ids):
    out = E.copy()
    for p in np.unique(prompt_ids):
        idx = np.where(prompt_ids == p)[0]
        if len(idx) > 1:
            out[idx] -= E[idx].mean(axis=0, keepdims=True)
    return out


def hungarian(P, group_ids):
    out = np.zeros(P.shape[0], dtype=np.int64)
    C = -np.log(np.clip(P, 1e-12, 1.0))
    for gid in np.unique(group_ids):
        idx = np.where(group_ids == gid)[0]
        cols = np.arange(len(classes))[: len(idx)]
        r, c = linear_sum_assignment(C[np.ix_(idx, cols)])
        for rr, cc in zip(r, c):
            out[idx[rr]] = cols[cc]
    return out


def evaluate(P, tag):
    base = balanced_accuracy_score(yhold, P.argmax(1))
    pred = hungarian(P, ph)
    hun = balanced_accuracy_score(yhold, pred)
    print(
        f"  [{tag}] argmax={base:.6f} hungarian={hun:.6f} delta={hun - base:+.6f} >=0.765? {hun >= 0.765}"
    )
    return {
        "tag": tag,
        "argmax_ba": float(base),
        "hungarian_ba": float(hun),
        "delta": float(hun - base),
        "ge_target": bool(hun >= 0.765),
    }


results = []
# --- Centred embedding head ---
Ec_fit = group_center(E_fit, pf)
Ec_hold = group_center(E_hold, ph)
sc = StandardScaler().fit(Ec_fit)
Xf, Xh = sc.transform(Ec_fit), sc.transform(Ec_hold)
for C in [0.1, 1.0, 10.0]:
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(Xf, yfit)
    P = clf.predict_proba(Xh)
    results.append(evaluate(P, f"centred_lr_C{C}"))

# --- Blend centred embedding probs with the best leak-free ensemble base (if available) ---
pens = OUT / "probs_leakfree_ensemble_holdout.npy"
if pens.exists():
    Pe = np.load(pens)
    if Pe.ndim == 3:
        Pe = Pe[0]
    if Pe.shape == (len(hold_idx), len(classes)):
        Pcent = (
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)
            .fit(Xf, yfit)
            .predict_proba(Xh)
        )
        for w in [0.3, 0.5, 0.7]:
            Pb = (1 - w) * Pe + w * Pcent
            results.append(evaluate(Pb, f"blend_ensemble_centred_w{w}"))

best = max(results, key=lambda r: r["hungarian_ba"])
print(
    f"\nBEST: {best['tag']} hungarian BA={best['hungarian_ba']:.6f} | >=0.765? {best['ge_target']} | vs honest 0.582184: {best['hungarian_ba'] - 0.582184:+.6f}"
)
meta = {
    "script": "56_centred_embedding_hungarian.py",
    "goal": "prompt-centred embedding probs + Hungarian one-per-prompt, leak-free 539 holdout",
    "results": results,
    "best": best,
    "ge_target": bool(best["ge_target"]),
    "caveat": "centring uses unlabeled embeddings only; Hungarian assumes one passage per model per prompt (true on 150/150 train prompts, hidden test structure unverifiable from 3-row stub)",
}
(OUT / "centred_embedding_hungarian_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/centred_embedding_hungarian_meta.json")
print("Experiment 56 complete.")
