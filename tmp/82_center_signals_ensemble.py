#!/usr/bin/env python3
"""82_center_signals_ensemble.py - NEW: ensemble multiple CENTER signals (not plain).

exp79: claude center_coef on in-style features = 0.7305
exp80: lora24 center OOF on outer0 = 0.7193
exp62: claude center on own features = 0.7157
These are individually STRONGER than any plain signal (0.48-0.52). Ensemble them:
  S1 = claude center coef on claude features
  S2 = claude center coef on in-style features (transfer)
  S3 = avg center coef on avg features
  S4 = lora24 center OOF (5-fold) restricted to outer0
  S5 = in-style own center
All label-free transforms on leak-free features. Simple equal averages, no tuning.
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
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
tidx = train.set_index("id")


def load(base):
    z = np.load(Path(base) / "validation_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(Path(base) / "readouts.npz", allow_pickle=True)
    perm = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([tidx.loc[i, "prompt_id"] for i in ids])
    groups = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in groups:
        Fc[ix] -= F[ix].mean(0)
    return dict(
        ids=ids,
        F=F,
        Fc=Fc,
        groups=groups,
        cc=r["center_coef"][perm],
        ci=r["center_intercept"][perm],
    )


A = load(ROOT / "assets/inputs/lora_heads/fold0")
B = load(ROOT / "assets/inputs/lora_instyle/fold0")
pos = {i: k for k, i in enumerate(B["ids"])}
order = [pos[i] for i in A["ids"]]
for key in ["F", "Fc"]:
    B[key] = B[key][order]
y = np.array([CLASSES.index(tidx.loc[i, "model"]) for i in A["ids"]])
groups = A["groups"]


def hung(L):
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    out = np.zeros(len(L), dtype=int)
    for idx in groups:
        cols = np.arange(K)[: len(idx)]
        rr, cc = linear_sum_assignment(-np.log(np.clip(P[np.ix_(idx, cols)], 1e-12, 1)))
        for a, b in zip(rr, cc):
            out[idx[a]] = cols[b]
    return out


def rep(tag, L):
    a = balanced_accuracy_score(y, L.argmax(1))
    h = balanced_accuracy_score(y, hung(L))
    print(f"  {tag:34s} argmax={a:.6f} hung={h:.6f}")
    return h


# lora24 center OOF on outer0
Lcent_full = np.full((len(train), K), np.nan)
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
for j in range(5):
    z = np.load(D / ("job_%d" % j) / "valid_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(D / ("job_%d" % j) / "readouts.npz", allow_pickle=True)
    perm = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([tidx.loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    Lc = (Fc @ r["center_coef"].T + r["center_intercept"])[:, perm]
    id2row = {str(rr.id): k for k, rr in enumerate(train.itertuples())}
    rows = np.array([id2row[i] for i in ids])
    Lcent_full[rows] = Lc
ref_rows = np.array([tidx.index.get_loc(i) for i in A["ids"]])
L4 = Lcent_full[ref_rows]

S = {}
S["S1_claude_on_A"] = A["Fc"] @ A["cc"].T + A["ci"]
S["S2_claude_on_B"] = B["Fc"] @ A["cc"].T + A["ci"]
S["S3_avgcoef_avgfeat"] = ((A["Fc"] + B["Fc"]) / 2) @ ((A["cc"] + B["cc"]) / 2).T + (
    A["ci"] + B["ci"]
) / 2
S["S4_lora24_center_OOF"] = L4
S["S5_instyle_on_B"] = B["Fc"] @ B["cc"].T + B["ci"]
print("single center signals:")
res = {k: rep(k, v) for k, v in S.items()}
print("ensembles of center signals (equal logit average):")
E_all = np.mean([S[k] for k in S], axis=0)
res["E_all5"] = rep("E_all5", E_all)
E_1234 = np.mean(
    [
        S[k]
        for k in ["S1_claude_on_A", "S2_claude_on_B", "S3_avgcoef_avgfeat", "S4_lora24_center_OOF"]
    ],
    axis=0,
)
res["E_1234"] = rep("E_1234", E_1234)
E_124 = np.mean(
    [S[k] for k in ["S1_claude_on_A", "S2_claude_on_B", "S4_lora24_center_OOF"]], axis=0
)
res["E_124"] = rep("E_124", E_124)
best = max(res, key=lambda k: res[k])
print(f"\nBEST {best}={res[best]:.6f} | >=0.765? {res[best] >= 0.765}")
meta = {
    "script": "82_center_signals_ensemble.py",
    "split": "outer0 539 leak-free",
    "results": {k: float(v) for k, v in res.items()},
    "best": best,
    "best_ba": float(res[best]),
    "ge_target": bool(res[best] >= 0.765),
    "note": "ensemble of multiple center signals incl cross-transfer and lora24 OOF; no plain, no tuning",
}
(OUT / "center_signals_ensemble_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/center_signals_ensemble_meta.json")
print("Experiment 82 complete.")
