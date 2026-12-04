#!/usr/bin/env python3
"""83_claude_readout_on_lora24_features.py - NEW strong center signal.

claude-head center_coef (strongest single, 0.7157 on outer0) applied to the lora24 5-job
features (32768-d, same space). exp79 showed this readout transfers to in-style (0.7305).
Here we apply it to each lora24 job's features, giving a center signal on ALL 2699 rows
that is leak-free (features from adapters that never saw the row's prompt; readout trained
on claude's 2160 fit, never on outer0 labels). Then extract outer0's 539 and add to exp82's
center-signal ensemble (currently 0.758174 non-tuned).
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
y_all = np.array([CLASSES.index(m) for m in train["model"]])
g_all = train["prompt_id"].values
N = len(train)


def hungarian(L, groups):
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    out = np.full(len(L), -1, dtype=int)
    for idx in groups:
        idx = np.asarray(idx)
        cols = np.arange(K)[: len(idx)]
        rr, cc = linear_sum_assignment(-np.log(np.clip(P[np.ix_(idx, cols)], 1e-12, 1)))
        for a, b in zip(rr, cc):
            out[idx[a]] = cols[b]
    return out


# claude readout
r = np.load(ROOT / "assets/inputs/lora_heads/fold0/readouts.npz", allow_pickle=True)
perm = [list(r["classes"]).index(c) for c in CLASSES]
CC = r["center_coef"][perm]
CI = r["center_intercept"][perm]
PC = r["plain_coef"][perm]
PI = r["plain_intercept"][perm]

D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
Lclaude_center_full = np.full((N, K), np.nan)
Lclaude_plain_full = np.full((N, K), np.nan)
for j in range(5):
    z = np.load(D / ("job_%d" % j) / "valid_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    gg = np.array([tidx.loc[i, "prompt_id"] for i in ids])
    groups = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in groups:
        Fc[ix] -= F[ix].mean(0)
    Lc = Fc @ CC.T + CI
    Lp = F @ PC.T + PI
    id2row = {str(rr.id): k for k, rr in enumerate(train.itertuples())}
    rows = np.array([id2row[i] for i in ids])
    Lclaude_center_full[rows] = Lc
    Lclaude_plain_full[rows] = Lp
assert not np.isnan(Lclaude_center_full).any()
pred = hungarian(Lclaude_center_full, [np.where(g_all == p)[0] for p in dict.fromkeys(g_all)])
print(
    f"claude-center readout on lora24 features, OOF full 2699 hung={balanced_accuracy_score(y_all, pred):.6f}"
)

# outer0 subset
ref = np.load(ROOT / "assets/inputs/lora_heads/fold0/validation_features.npz", allow_pickle=True)[
    "ids"
].tolist()
ref_rows = np.array([tidx.index.get_loc(i) for i in ref])
y = y_all[ref_rows]
g = g_all[ref_rows]
groups = [np.where(g == p)[0] for p in dict.fromkeys(g)]
S6 = Lclaude_center_full[ref_rows]
S7 = Lclaude_plain_full[ref_rows]


def rep(tag, L):
    a = balanced_accuracy_score(y, L.argmax(1))
    h = balanced_accuracy_score(y, hungarian(L, groups))
    print(f"  {tag:30s} argmax={a:.6f} hung={h:.6f}")
    return h


# reconstruct exp82's 5 signals
def load(base):
    z = np.load(Path(base) / "validation_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(Path(base) / "readouts.npz", allow_pickle=True)
    pp = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([tidx.loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    return ids, F, Fc, r["center_coef"][pp], r["center_intercept"][pp]


i1, F1, Fc1, cc1, ci1 = load(ROOT / "assets/inputs/lora_heads/fold0")
i2, F2, Fc2, cc2, ci2 = load(ROOT / "assets/inputs/lora_instyle/fold0")
pos = {i: k for k, i in enumerate(i2)}
o = [pos[i] for i in i1]
F2 = F2[o]
Fc2 = Fc2[o]
Lcent_full = np.full((N, K), np.nan)
for j in range(5):
    z = np.load(D / ("job_%d" % j) / "valid_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(D / ("job_%d" % j) / "readouts.npz", allow_pickle=True)
    pp = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([tidx.loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    Lc = (Fc @ r["center_coef"].T + r["center_intercept"])[:, pp]
    id2row = {str(rr.id): k for k, rr in enumerate(train.itertuples())}
    rows = np.array([id2row[i] for i in ids])
    Lcent_full[rows] = Lc
S1 = Fc1 @ cc1.T + ci1
S2 = Fc2 @ cc1.T + ci1
S3 = ((Fc1 + Fc2) / 2) @ ((cc1 + cc2) / 2).T + (ci1 + ci2) / 2
S4 = Lcent_full[ref_rows]
S5 = Fc2 @ cc2.T + ci2
print("new signals on outer0:")
res = {}
res["S6_claude_center_on_lora24"] = rep("S6 claude-center on lora24", S6)
res["S7_claude_plain_on_lora24"] = rep("S7 claude-plain on lora24", S7)
base5 = [S1, S2, S3, S4, S5]
res["E5_exp82"] = rep("E5 (exp82 baseline)", np.mean(base5, axis=0))
res["E6_plus_S6"] = rep("E5 + S6", np.mean(base5 + [S6], axis=0))
res["E7_plus_S6_S7"] = rep("E5 + S6 + S7", np.mean(base5 + [S6, S7], axis=0))
best = max(res, key=lambda k: res[k])
print(f"\nBEST {best}={res[best]:.6f} | >=0.765? {res[best] >= 0.765}")
meta = {
    "script": "83_claude_readout_on_lora24_features.py",
    "split": "outer0 539 + full 2699 OOF",
    "results": {k: float(v) for k, v in res.items()},
    "best": best,
    "best_ba": float(res[best]),
    "ge_target": bool(res[best] >= 0.765),
    "note": "claude center/plain readout applied to lora24 features (cross-backbone transfer); added to exp82 5-signal ensemble",
}
(OUT / "claude_readout_on_lora24_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/claude_readout_on_lora24_meta.json")
print("Experiment 83 complete.")
