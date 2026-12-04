#!/usr/bin/env python3
"""81_train_own_center_readout.py - NEW signal family: TRAIN our own prompt-centered readout
with 5-fold OOF cross-fitting on the 2699 lora24 features (all rows covered).

The shipped lora24 center_coef is weak (OOF 0.688). Here we train a balanced LogisticRegression
on prompt-CENTERED features (subtract the within-prompt mean), fitting on 4 folds and scoring
the held-out fold. Zero leakage: a held-out row's prompt never enters the fit. We also try:
  - centered features only vs centered+raw concatenated
  - LinearSVC and LogisticRegression
  - Hungarian one-per-prompt on the resulting OOF probs

Then restrict to outer0's 539 ids and ensemble with the strong claude-head center signal.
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
from sklearn.svm import LinearSVC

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
tidx = train.set_index("id")
y_all = np.array([CLASSES.index(m) for m in train["model"]])
g_all = train["prompt_id"].values
N = len(train)
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"


def hungarian(P, groups):
    out = np.full(len(P), -1, dtype=int)
    for idx in groups:
        idx = np.asarray(idx)
        cols = np.arange(K)[: len(idx)]
        rr, cc = linear_sum_assignment(-np.log(np.clip(P[np.ix_(idx, cols)], 1e-12, 1)))
        for a, b in zip(rr, cc):
            out[idx[a]] = cols[b]
    return out


# load full features + per-row fold id
F_all = np.zeros((N, 32768), dtype=np.float32)
fold_of = np.full(N, -1, dtype=int)
for j in range(5):
    z = np.load(D / ("job_%d" % j) / "valid_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(np.float32)
    id2row = {str(rr.id): k for k, rr in enumerate(train.itertuples())}
    rows = np.array([id2row[i] for i in ids])
    F_all[rows] = F
    fold_of[rows] = j
print(f"features={F_all.shape}, folds={np.bincount(fold_of)}")


def center_features(F, g, fit_rows):
    """Center each row by the mean of its prompt computed on FIT rows only."""
    Fc = F.copy()
    # compute prompt means from fit rows
    means = {}
    for p in np.unique(g[fit_rows]):
        idx = fit_rows[g[fit_rows] == p]
        means[p] = F[idx].mean(0)
    for i in range(len(F)):
        if g[i] in means:
            Fc[i] -= means[g[i]]
    return Fc


def build_oof(kind, C=1.0):
    P = np.zeros((N, K))
    for f in range(5):
        tr = np.where(fold_of != f)[0]
        te = np.where(fold_of == f)[0]
        # center using TRAIN-fold prompt means
        Fc = center_features(F_all, g_all, tr)
        if kind == "centered":
            Xtr, Xte = Fc[tr], Fc[te]
        elif kind == "both":
            Xtr = np.hstack([F_all[tr], Fc[tr]])
            Xte = np.hstack([F_all[te], Fc[te]])
        else:
            Xtr, Xte = F_all[tr], F_all[te]
        sc = StandardScaler().fit(Xtr)
        if kind.startswith("svm"):
            clf = LinearSVC(C=C, class_weight="balanced", max_iter=3000, dual="auto")
        else:
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
        clf.fit(sc.transform(Xtr), y_all[tr])
        s = clf.decision_function(sc.transform(Xte))
        if s.ndim == 1:
            s = np.column_stack([-s, s])
        E = np.exp(s - s.max(1, keepdims=True))
        P[te] = E / E.sum(1, keepdims=True)
    return P


groups_all = [np.where(g_all == p)[0] for p in dict.fromkeys(g_all)]
results = {}
for kind in ["raw", "centered", "both"]:
    for C in [0.1, 1.0]:
        P = build_oof(kind, C)
        pred = hungarian(P, groups_all)
        ba = balanced_accuracy_score(y_all, pred)
        arg = balanced_accuracy_score(y_all, P.argmax(1))
        results[f"{kind}_C{C}"] = {"argmax": float(arg), "hung": float(ba)}
        print(f"  {kind:9s} C={C}: argmax={arg:.6f} hung={ba:.6f}")
best = max(results, key=lambda k: results[k]["hung"])
print(f"\nBEST own-center OOF: {best}={results[best]['hung']:.6f}")
meta = {
    "script": "81_train_own_center_readout.py",
    "split": "2699 5-fold OOF (self-trained center)",
    "results": results,
    "best": best,
    "best_ba": float(results[best]["hung"]),
    "note": "own center readout trained on 4-fold prompt-centered features, OOF; no shipped coef",
}
(OUT / "own_center_readout_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/own_center_readout_meta.json")
print("Experiment 81 complete.")
