#!/usr/bin/env python3
"""84_center_plus_plain_plus_gate.py - Two NEW structural tests on the 0.758 center ensemble:
(A) mix center signals (E5) with PLAIN backbones at EQUAL weight (exp82 was center-only);
(B) apply the within-Claude gate to the E5 ensemble's hard Claude predictions.
Both are label-free transforms, no weight tuning. All signals leak-free on outer0.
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
CCLAUD = [i for i, c in enumerate(CLASSES) if c.startswith("claude")]
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
tidx = train.set_index("id")
y_all = np.array([CLASSES.index(m) for m in train["model"]])
g_all = train["prompt_id"].values
N = len(train)
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"


def hung(L, groups):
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


# reference
ref = np.load(ROOT / "assets/inputs/lora_heads/fold0/validation_features.npz", allow_pickle=True)[
    "ids"
].tolist()
ref_rows = np.array([tidx.index.get_loc(i) for i in ref])
y = y_all[ref_rows]
g = g_all[ref_rows]
groups = [np.where(g == p)[0] for p in dict.fromkeys(g)]


# --- center signals S1..S5 (exp82) ---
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
    return (
        ids,
        F,
        Fc,
        r["center_coef"][pp],
        r["center_intercept"][pp],
        r["plain_coef"][pp],
        r["plain_intercept"][pp],
        r,
    )


i1, F1, Fc1, cc1, ci1, pc1, pi1, rA = load(ROOT / "assets/inputs/lora_heads/fold0")
i2, F2, Fc2, cc2, ci2, pc2, pi2, rB = load(ROOT / "assets/inputs/lora_instyle/fold0")
pos = {i: k for k, i in enumerate(i2)}
o = [pos[i] for i in i1]
F2 = F2[o]
Fc2 = Fc2[o]
# lora24 center OOF
Lcent = np.full((N, K), np.nan)
Lplain24 = np.full((N, K), np.nan)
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
    Lp = (F @ r["plain_coef"].T + r["plain_intercept"])[:, pp]
    id2row = {str(rr.id): k for k, rr in enumerate(train.itertuples())}
    rows_ = np.array([id2row[i] for i in ids])
    Lcent[rows_] = Lc
    Lplain24[rows_] = Lp
S = [
    Fc1 @ cc1.T + ci1,
    Fc2 @ cc1.T + ci1,
    ((Fc1 + Fc2) / 2) @ ((cc1 + cc2) / 2).T + (ci1 + ci2) / 2,
    Lcent[ref_rows],
    Fc2 @ cc2.T + ci2,
]
E5 = np.mean(S, axis=0)
# plain signals
Loof = np.load(ROOT / "assets/inputs/oof_logits/oof_logits_runB_lucasboesen_lora24_s7.npy").astype(
    float
)
id2row = {str(rr.id): k for k, rr in enumerate(train.itertuples())}
PLAIN = [F1 @ pc1.T + pi1, F2 @ pc2.T + pi2, Loof[[id2row[i] for i in i1]], Lplain24[ref_rows]]
Eplain = np.mean(PLAIN, axis=0)


def rep(tag, L):
    a = balanced_accuracy_score(y, L.argmax(1))
    h = balanced_accuracy_score(y, hung(L, groups))
    print(f"  {tag:32s} argmax={a:.6f} hung={h:.6f}")
    return h


res = {}
res["E5_center"] = rep("E5 center (exp82)", E5)
res["Eplain"] = rep("Eplain (4 plain)", Eplain)
res["E5_plus_Eplain"] = rep("E5 + Eplain (equal 2-block)", (E5 + Eplain) / 2)
ALL = S + PLAIN
res["E9_all_equal"] = rep("E9 all 9 signals equal", np.mean(ALL, axis=0))
# (B) Claude gate on E5: when E5 argmax is a Claude, re-decide among 5 Claude via claude_coef
lg = rA["claude_coef"][
    [list(rA["claude_classes"]).index(c) for c in [CLASSES[i] for i in CCLAUD]]
].T
# build claude gate logits on A features (leak-free)
cg_F = A_feat = F1  # raw features A
LG = cg_F @ rA["claude_coef"].T + rA["claude_intercept"]


def apply_gate(L, LG):
    Q = L.copy()
    mask = np.isin(L.argmax(1), CCLAUD)
    if mask.any():
        s = LG[mask]
        s = np.exp(s - s.max(1, keepdims=True))
        s /= s.sum(1, keepdims=True)
        Q[np.flatnonzero(mask)] = -1e9
        Q[np.ix_(np.flatnonzero(mask), CCLAUD)] = np.log(np.clip(s, 1e-12, 1))
    return Q


res["E5_claude_gate"] = rep("E5 + claude gate", apply_gate(E5, LG))
res["E9_claude_gate"] = rep("E9 + claude gate", apply_gate(np.mean(ALL, axis=0), LG))
best = max(res, key=lambda k: res[k])
print(f"\nBEST {best}={res[best]:.6f} | >=0.765? {res[best] >= 0.765}")
meta = {
    "script": "84_center_plus_plain_plus_gate.py",
    "split": "outer0 539 leak-free",
    "results": {k: float(v) for k, v in res.items()},
    "best": best,
    "best_ba": float(res[best]),
    "ge_target": bool(res[best] >= 0.765),
    "note": "equal-weight center+plain mixing and Claude gate; no weight tuning",
}
(OUT / "center_plus_plain_gate_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/center_plus_plain_gate_meta.json")
print("Experiment 84 complete.")
