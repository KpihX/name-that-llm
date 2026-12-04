#!/usr/bin/env python3
"""62_lora_readout_verify.py - Verify the public LoRA SOTA readouts on the leak-free 539-row val fold.

val features are leak-free w.r.t. fold0 adapter (trained on the other 2160 rows).
Reconstruct the three readouts (plain / center / claude gate) and verify the published
BA (0.4838 plain, 0.4932 claude gate) locally. No GPU, no peft needed.
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
BASE = ROOT / "assets/inputs/lora_heads"

z = np.load(BASE / "fold0/validation_features.npz", allow_pickle=True)
ids, F = z["ids"].tolist(), z["features"].astype(np.float64)
r = np.load(BASE / "fold0/readouts.npz", allow_pickle=True)
classes = r["classes"].tolist()
claude_classes = r["claude_classes"].tolist()
print("features:", F.shape, "classes:", len(classes))

train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv").set_index("id")
y = np.array([classes.index(train.loc[i, "model"]) for i in ids])
g = np.array([train.loc[i, "prompt_id"] for i in ids])
print("rows:", len(y), "prompts:", len(set(g)))

# 1) plain readout
P_plain = F @ r["plain_coef"].T + r["plain_intercept"]
ba_plain = balanced_accuracy_score(y, P_plain.argmax(1))
print(f"plain head BA = {ba_plain:.6f} (published 0.4838)")

# 2) centered readout: center features within each prompt group (one row per model),
#    then apply center_coef. This is transductive, zero label leakage.
Fc = F.copy()
for grp in set(g):
    idx = np.where(g == grp)[0]
    Fc[idx] -= F[idx].mean(0, keepdims=True)
P_center = Fc @ r["center_coef"].T + r["center_intercept"]
ba_center = balanced_accuracy_score(y, P_center.argmax(1))
print(f"center head BA = {ba_center:.6f}")

# 3) one-per-prompt Hungarian on plain probs (assignment constraint)
from scipy.optimize import linear_sum_assignment


def hungarian(P, groups, ncls):
    out = np.zeros(len(P), dtype=int)
    C = -np.log(np.clip(P, 1e-12, 1)[:, :ncls])
    for grp in set(groups):
        idx = np.where(groups == grp)[0]
        cols = np.arange(ncls)[: len(idx)]
        rr, cc = linear_sum_assignment(C[np.ix_(idx, cols)])
        for a, b in zip(rr, cc):
            out[idx[a]] = cols[b]
    return out


Pp = np.exp(P_plain - P_plain.max(1, keepdims=True))
Pp /= Pp.sum(1, keepdims=True)
ba_hung = balanced_accuracy_score(y, hungarian(Pp, g, len(classes)))
print(f"plain + Hungarian BA = {ba_hung:.6f}")
Pc = np.exp(P_center - P_center.max(1, keepdims=True))
Pc /= Pc.sum(1, keepdims=True)
ba_hung_c = balanced_accuracy_score(y, hungarian(Pc, g, len(classes)))
print(f"center + Hungarian BA = {ba_hung_c:.6f}")

# 4) Claude gate: when blend predicts a Claude class, use claude_coef to pick which one
cidx = [classes.index(c) for c in claude_classes]


def apply_claude_gate(P):
    Q = P.copy()
    mask = np.isin(P.argmax(1), cidx)
    if mask.any():
        s = F[mask] @ r["claude_coef"].T + r["claude_intercept"]
        Q[np.flatnonzero(mask)] = 0.0
        Q[np.ix_(np.flatnonzero(mask), cidx)] = np.exp(s - s.max(1, keepdims=True))
    return Q


Qp = apply_claude_gate(Pp)
ba_gate = balanced_accuracy_score(y, Qp.argmax(1))
print(f"plain + Claude gate BA = {ba_gate:.6f} (published 0.4932)")

best = max(ba_plain, ba_center, ba_hung, ba_hung_c, ba_gate)
print(f"\nBEST = {best:.6f} | >=0.765? {best >= 0.765}")
meta = {
    "script": "62_lora_readout_verify.py",
    "split": "public lora24 outer0 val fold (539 rows, 30 prompts, LEAK-FREE wrt fold0)",
    "ba_plain": float(ba_plain),
    "ba_center": float(ba_center),
    "ba_hungarian": float(ba_hung),
    "ba_hungarian_center": float(ba_hung_c),
    "ba_claude_gate": float(ba_gate),
    "best": float(best),
    "ge_target": bool(best >= 0.765),
    "note": "first LoRA-feature signal tested locally; features 32768-d (8 layer mean pools x 4096)",
}
(OUT / "lora_readout_verify_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/lora_readout_verify_meta.json")
print("Experiment 62 complete.")
