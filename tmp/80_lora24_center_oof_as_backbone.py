#!/usr/bin/env python3
"""80_lora24_center_oof_as_backbone.py - NEW: build a center+Hungarian OOF prediction over
ALL 2699 rows from the 5 lora24 job readouts, then restrict to outer0's 539 ids and add it
as a 4th INDEPENDENT backbone to the outer0 ensemble.

Leak-free: each job's valid_features were scored by a head trained on the OTHER 4 folds.
GroupKFold on prompt_id => a prompt's 18 rows all live in the same job, so Hungarian per
(job, prompt) is valid. The 4th backbone (center signal) differs from the plain OOF used in
exp69. All readouts pretrained; Hungarian is label-free.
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
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"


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


# assemble full 2699 center logits from 5 jobs
Lcenter_full = np.full((N, K), np.nan)
Lplain_full = np.full((N, K), np.nan)
rows_covered = set()
for j in range(5):
    z = np.load(D / ("job_%d" % j) / "valid_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(D / ("job_%d" % j) / "readouts.npz", allow_pickle=True)
    perm = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([tidx.loc[i, "prompt_id"] for i in ids])
    groups = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in groups:
        Fc[ix] -= F[ix].mean(0)
    Lc = (Fc @ r["center_coef"].T + r["center_intercept"])[:, perm]
    Lp = (F @ r["plain_coef"].T + r["plain_intercept"])[:, perm]
    id2row = {str(rr.id): k for k, rr in enumerate(train.itertuples())}
    rows = np.array([id2row[i] for i in ids])
    Lcenter_full[rows] = Lc
    Lplain_full[rows] = Lp
    rows_covered.update(rows.tolist())
    print(f"job{j}: {len(ids)} rows")
print(f"covered {len(rows_covered)}/{N}, NaN center={np.isnan(Lcenter_full).any()}")
assert not np.isnan(Lcenter_full).any()

# full OOF center Hungarian predictions over 2699 (oracle prompt groups)
pred_center = hungarian(Lcenter_full, [np.where(g_all == p)[0] for p in dict.fromkeys(g_all)])
ba_center_full = balanced_accuracy_score(y_all, pred_center)
print(f"center-Hung OOF full 2699 = {ba_center_full:.6f}")

# outer0 539 ids
ref = np.load(ROOT / "assets/inputs/lora_heads/fold0/validation_features.npz", allow_pickle=True)[
    "ids"
].tolist()
ref_rows = np.array([tidx.index.get_loc(i) for i in ref])
y_ref = y_all[ref_rows]
g_ref = g_all[ref_rows]
groups_ref = [np.where(g_ref == p)[0] for p in dict.fromkeys(g_ref)]
print(f"outer0 subset: {len(ref)} rows")

# 4th backbone: center-Hung hard assignment as soft one-hot probs on outer0
P4 = np.eye(K)[pred_center[ref_rows]].astype(float)
# blend with own center logits softmax for softness
E = np.exp(Lcenter_full[ref_rows] - Lcenter_full[ref_rows].max(1, keepdims=True))
E /= E.sum(1, keepdims=True)
P4 = 0.6 * P4 + 0.4 * E


# backbones 1-3 (logits on outer0)
def load_lora(base):
    z = np.load(Path(base) / "validation_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(Path(base) / "readouts.npz", allow_pickle=True)
    pp = [list(r["classes"]).index(c) for c in CLASSES]
    return ids, (F @ r["plain_coef"].T + r["plain_intercept"])[:, pp]


i1, L1 = load_lora(ROOT / "assets/inputs/lora_heads/fold0")
i2, L2 = load_lora(ROOT / "assets/inputs/lora_instyle/fold0")
pos = {i: k for k, i in enumerate(i2)}
L2 = L2[[pos[i] for i in i1]]
Loof = np.load(ROOT / "assets/inputs/oof_logits/oof_logits_runB_lucasboesen_lora24_s7.npy").astype(
    float
)
id2row = {str(rr.id): k for k, rr in enumerate(train.itertuples())}
L3 = Loof[[id2row[i] for i in i1]]


def ba_hung(L):
    return balanced_accuracy_score(y_ref, hungarian(L, groups_ref))


res = {}
res["A_claude_plain"] = ba_hung(L1)
res["B_instyle_plain"] = ba_hung(L2)
res["C_plain_oof"] = ba_hung(L3)
res["D_center_oof_new"] = ba_hung(np.log(np.clip(P4, 1e-9, 1)))
print("\nsingles on outer0:")
for k, v in res.items():
    print(f"  {k:24s} {v:.6f}")
# ensembles
E3 = (L1 + L2 + L3) / 3
res["ABC_equal"] = ba_hung(E3)
# convert P4 to log-scale and add with equal weight
L4 = np.log(np.clip(P4, 1e-9, 1))
res["ABCD_equal"] = ba_hung((L1 + L2 + L3 + L4) / 4)
res["ABC_plus_0.3D"] = ba_hung(0.7 * E3 + 0.3 * L4)
res["ABC_plus_0.5D"] = ba_hung(0.5 * E3 + 0.5 * L4)
print("ensembles:")
for k in ["ABC_equal", "ABCD_equal", "ABC_plus_0.3D", "ABC_plus_0.5D"]:
    print(f"  {k:24s} {res[k]:.6f}")
best = max(res, key=lambda k: res[k])
print(f"\nBEST {best}={res[best]:.6f} | >=0.765? {res[best] >= 0.765}")
meta = {
    "script": "80_lora24_center_oof_as_backbone.py",
    "split": "outer0 539 + lora24 center OOF 2699",
    "center_hung_full_2699": float(ba_center_full),
    "results": {k: float(v) for k, v in res.items()},
    "best": best,
    "best_ba": float(res[best]),
    "ge_target": bool(res[best] >= 0.765),
    "note": "4th backbone = center-Hung OOF from 5 lora24 jobs, leak-free; center signal distinct from plain OOF",
}
(OUT / "lora24_center_oof_backbone_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/lora24_center_oof_backbone_meta.json")
print("Experiment 80 complete.")
