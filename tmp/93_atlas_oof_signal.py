#!/usr/bin/env python3
"""93_atlas_oof_signal.py - New signal family from harshitakumari atlas oof_all.parquet:
36 OOF columns S_<model> (style) and LL_<model> (log-likelihood), prompt-disjoint on 2699.

Test:
  - argmax/Hungarian on S, on LL, on S+LL
  - ensemble with dariushafshar OOF + lora24 center OOF (all leak-free on 2699)
  - on the full 2699 (second split) AND on outer0 subset (to compare with 0.771)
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
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}
df = pd.read_parquet(ROOT / "assets/inputs/atlas/oof_all.parquet")
print("atlas shape", df.shape, "y range", df.y.min(), df.y.max())
y = np.array([CLASSES.index(m) for m in train["model"]])
g = train["prompt_id"].values
N = len(train)
# align by id
rows = np.array([id2row[i] for i in df["id"].astype(str)])
y_atlas = df["y"].values
print("y matches train order:", float(np.mean(y[rows] == y_atlas)))
S = np.column_stack([df[f"S_{c}"].values for c in CLASSES])
LL = np.column_stack([df[f"LL_{c}"].values for c in CLASSES])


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


def ba(L, gr, yy=y):
    return float(balanced_accuracy_score(yy, hung(L, gr)))


groups_all = [np.where(g == p)[0] for p in dict.fromkeys(g)]

# from exp80/74: lora24 center OOF and dariushafshar plain OOF over 2699
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
C24 = np.full((N, K), np.nan)
P24 = np.full((N, K), np.nan)
for j in range(5):
    z = np.load(D / (f"job_{j}") / "valid_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(D / (f"job_{j}") / "readouts.npz", allow_pickle=True)
    perm = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([tidx.loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    rr = np.array([id2row[i] for i in ids])
    C24[rr] = (Fc @ r["center_coef"].T + r["center_intercept"])[:, perm]
    P24[rr] = (F @ r["plain_coef"].T + r["plain_intercept"])[:, perm]
LOOF = np.load(ROOT / "assets/inputs/oof_logits/oof_logits_runB_lucasboesen_lora24_s7.npy").astype(
    float
)

# align atlas signals to train order
Sa = np.full((N, K), np.nan)
LLa = np.full((N, K), np.nan)
Sa[rows] = S
LLa[rows] = LL
print("atlas coverage", np.isnan(Sa).sum(), "NaN")

res = {}
res["atlas_S_argmax"] = float(balanced_accuracy_score(y, Sa.argmax(1)))
res["atlas_S_hung"] = ba(Sa, groups_all)
res["atlas_LL_hung"] = ba(LLa, groups_all)
res["atlas_SplusLL_hung"] = ba(Sa + LLa / 10, groups_all)
res["lora24_center_hung"] = ba(C24, groups_all)
res["dariush_hung"] = ba(LOOF, groups_all)


# ensembles (logit space): normalize each to unit std
def normz(A):
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6)


E = (normz(Sa) + normz(C24) + normz(LOOF)) / 3
res["ens_S+C24+oof"] = ba(E, groups_all)
E2 = (normz(Sa) + normz(LLa / 10) + normz(C24) + normz(LOOF)) / 4
res["ens_S+LL+C24+oof"] = ba(E2, groups_all)
print("\n=== 2699 OOF (second split) ===")
for k, v in res.items():
    print(f"  {k:24s} {v:.6f}")

# outer0 subset
ref_ids = np.load(
    ROOT / "assets/inputs/lora_heads/fold0/validation_features.npz", allow_pickle=True
)["ids"].tolist()
r0 = np.array([id2row[i] for i in ref_ids])
g0 = g[r0]
gr0 = [np.where(g0 == p)[0] for p in dict.fromkeys(g0)]
res0 = {}
res0["atlas_S_hung"] = ba(Sa[r0], gr0, y[r0])
res0["atlas_LL_hung"] = ba(LLa[r0], gr0, y[r0])
res0["ens_S+C24+oof"] = ba(E[r0], gr0, y[r0])
print("\n=== outer0 subset ===")
for k, v in res0.items():
    print(f"  {k:24s} {v:.6f}")
best = max(res.values())
print(f"\nBEST 2699 = {best:.6f} | >=0.765? {best >= 0.765}")
meta = {
    "script": "93_atlas_oof_signal.py",
    "split": "2699 OOF atlas (second split)",
    "results": res,
    "outer0": res0,
    "best": float(best),
    "ge_target": bool(best >= 0.765),
    "note": "new signal family S/LL from atlas oof_all.parquet; all OOF leak-free",
}
(OUT / "atlas_oof_signal_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/atlas_oof_signal_meta.json")
print("Experiment 93 complete.")
