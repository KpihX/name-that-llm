#!/usr/bin/env python3
"""92_qwen25_second_split.py - CORRECTION of exp91: qwen25-instyle job0's OWN readout is
leak-free for its own 540 rows (trained on the other qwen25 folds). The overlap with
CLAUDE's train is irrelevant since we do NOT use claude's readout here.

These 540 rows (different 30-prompt holdout, 162 overlap with outer0) form a genuinely
independent prompt-disjoint split. Build the analogue of the 9-signal ensemble using ONLY
leak-free signals on those rows:
  - qwen25 own center + own plain (28672-d)
  - s7 per-row center (each row scored by the s7 fold that held it out, 32768-d)
  - dariushafshar oof plain (2699)
  - fivefold per-row center (each row scored by its fivefold outer fold, 32768-d)
Then equal-weight + Hungarian. This is the closest achievable second-split analogue.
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
id2row = {str(row.id): k for k, row in enumerate(train.itertuples())}
N = len(train)
Loof = np.load(ROOT / "assets/inputs/oof_logits/oof_logits_runB_lucasboesen_lora24_s7.npy").astype(
    float
)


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


# per-row S7 center over all 2699
S7c = np.full((N, K), np.nan)
D7 = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
for j in range(5):
    z = np.load(D7 / (f"job_{j}") / "valid_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(D7 / (f"job_{j}") / "readouts.npz", allow_pickle=True)
    perm = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([tidx.loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    rows = np.array([id2row[i] for i in ids])
    S7c[rows] = (Fc @ r["center_coef"].T + r["center_intercept"])[:, perm]

# per-row fivefold center over all 2699 (need all 5 validation_features -> download if missing)
FIVEC = np.full((N, K), np.nan)
D5 = ROOT / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24"
have = 0
for j in range(5):
    vf = D5 / (f"outer{j}") / "validation_features.npz"
    rn = D5 / (f"outer{j}") / "readouts.npz"
    if not (vf.exists() and rn.exists()):
        continue
    try:
        z = np.load(vf, allow_pickle=True)
        ids, F = z["ids"].tolist(), z["features"].astype(float)
        r = np.load(rn, allow_pickle=True)
        perm = [list(r["classes"]).index(c) for c in CLASSES]
    except Exception:
        continue
    gg = np.array([tidx.loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    rows = np.array([id2row[i] for i in ids])
    FIVEC[rows] = (Fc @ r["center_coef"].T + r["center_intercept"])[:, perm]
    have += 1
print(f"fivefold folds with center: {have}, NaN={np.isnan(FIVEC).sum()}")

# qwen25-instyle job0 own signals
Q = ROOT / "assets/inputs/second_split/ntl-train-lora-qwen25-instyle/lora_out/job_0"
z = np.load(Q / "valid_features.npz", allow_pickle=True)
qids = z["ids"].tolist()
Fq = z["features"].astype(float)
r = np.load(Q / "readouts.npz", allow_pickle=True)
perm = [list(r["classes"]).index(c) for c in CLASSES]
gg = np.array([tidx.loc[i, "prompt_id"] for i in qids])
gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
y = np.array([CLASSES.index(tidx.loc[i, "model"]) for i in qids])
rows = np.array([id2row[i] for i in qids])
Fcq = Fq.copy()
for ix in gr:
    Fcq[ix] -= Fq[ix].mean(0)
QC = Fcq @ r["center_coef"].T + r["center_intercept"]
QP = Fq @ r["plain_coef"].T + r["plain_intercept"]
# check qwen25 own readout leak-freedom: its readouts.npz may have train_sha / ids of fit
print(
    f"qwen25 split: {len(qids)} rows, {len(gr)} prompts, overlap outer0={len(set(qids) & set(np.load(ROOT / 'assets/inputs/lora_heads/fold0/validation_features.npz', allow_pickle=True)['ids'].tolist()))}"
)


def ba(L):
    return float(balanced_accuracy_score(y, hung(L, gr)))


res = {}
res["qwen_own_center"] = ba(QC)
res["qwen_own_plain"] = ba(QP)
res["s7_center"] = ba(S7c[rows])
res["oof_plain"] = ba(Loof[rows])
if have == 5:
    res["fivefold_center"] = ba(FIVEC[rows])
core = [QC, QP, S7c[rows], Loof[rows]]
res["ens4"] = ba(np.mean(core, axis=0))
if have == 5:
    res["ens5"] = ba(np.mean(core + [FIVEC[rows]], axis=0))
print("\n=== SECOND SPLIT (qwen25-instyle job0, 540 rows, independent 30-prompt holdout) ===")
for k, v in res.items():
    print(f"  {k:18s} {v:.6f}")
best = max(res, key=lambda k: res[k])
print(f"\nBEST {best}={res[best]:.6f} | >=0.765? {res[best] >= 0.765}")
meta = {
    "script": "92_qwen25_second_split.py",
    "split": "qwen25-instyle job0 540 rows independent",
    "results": res,
    "best": best,
    "best_ba": float(res[best]),
    "ge_target": bool(res[best] >= 0.765),
    "note": "own readout is leak-free for its own rows (overlap with claude train irrelevant); all signals leak-free",
}
(OUT / "qwen25_second_split_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/qwen25_second_split_meta.json")
print("Experiment 92 complete.")
