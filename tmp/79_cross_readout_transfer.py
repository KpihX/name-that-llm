#!/usr/bin/env python3
"""79_cross_readout_transfer.py - NEW idea: the two LoRA models emit features in the SAME
space (Qwen3-8B 24-layer, 8 mean-pools x 4096). Test:
  (a) CROSS-TRANSFER: apply claude-head's center_coef to in-style features and vice versa.
  (b) COEFFICIENT AVERAGING: average the two readouts' coefs, apply to averaged features.
  (c) FEATURE CONCATENATION with a 36-block readout built by stacking both coef sets.
These are structurally different from exp64's logit averaging (which just averages scores).
All features come from fold0 (leak-free), all readouts pretrained, no label fitting.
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


def load(base):
    z = np.load(Path(base) / "validation_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(Path(base) / "readouts.npz", allow_pickle=True)
    perm = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([train.loc[i, "prompt_id"] for i in ids])
    groups = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in groups:
        Fc[ix] -= F[ix].mean(0)
    return dict(
        ids=ids,
        F=F,
        Fc=Fc,
        groups=groups,
        perm=perm,
        pc=r["plain_coef"][perm],
        pi=r["plain_intercept"][perm],
        cc=r["center_coef"][perm],
        ci=r["center_intercept"][perm],
    )


A = load(ROOT / "assets/inputs/lora_heads/fold0")
B = load(ROOT / "assets/inputs/lora_instyle/fold0")
pos = {i: k for k, i in enumerate(B["ids"])}
order = [pos[i] for i in A["ids"]]
for key in ["F", "Fc", "pc", "pi", "cc", "ci"]:
    B[key] = B[key][order] if key in ("F", "Fc") else B[key]
y = np.array([CLASSES.index(train.loc[i, "model"]) for i in A["ids"]])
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
    print(f"  {tag:42s} argmax={a:.6f} hung={h:.6f}")
    return h


res = {}
print("baseline (own readout):")
res["A_center"] = rep("A(claude) center on A features", A["Fc"] @ A["cc"].T + A["ci"])
res["B_center"] = rep("B(instyle) center on B features", B["Fc"] @ B["cc"].T + B["ci"])
print("CROSS-TRANSFER:")
res["Acc_on_B"] = rep("A center_coef on B(instyle) features", B["Fc"] @ A["cc"].T + A["ci"])
res["Bcc_on_A"] = rep("B center_coef on A(claude) features", A["Fc"] @ B["cc"].T + B["ci"])
res["Apl_on_B"] = rep("A plain_coef on B features", B["F"] @ A["pc"].T + A["pi"])
res["Bpl_on_A"] = rep("B plain_coef on A features", A["F"] @ B["pc"].T + B["pi"])
print("COEFFICIENT AVERAGING:")
cc_avg = (A["cc"] + B["cc"]) / 2
ci_avg = (A["ci"] + B["ci"]) / 2
Favg = (A["Fc"] + B["Fc"]) / 2
res["avgcoef_on_A"] = rep("avg center coef on A features", A["Fc"] @ cc_avg.T + ci_avg)
res["avgcoef_on_B"] = rep("avg center coef on B features", B["Fc"] @ cc_avg.T + ci_avg)
res["avgcoef_on_avgfeat"] = rep("avg center coef on AVG features", Favg @ cc_avg.T + ci_avg)
print("CONCATENATION (stack 2x features + stack coefs):")
Fcat = np.concatenate([A["Fc"], B["Fc"]], axis=1)
Wcat = np.concatenate([A["cc"], B["cc"]], axis=1)
bcat = (A["ci"] + B["ci"]) / 2
res["cat_center"] = rep("stacked features + stacked center coefs", Fcat @ Wcat.T + bcat)
best = max(res, key=lambda k: res[k])
print(f"\nBEST {best}={res[best]:.6f} | >=0.765? {res[best] >= 0.765}")
meta = {
    "script": "79_cross_readout_transfer.py",
    "fold": "outer0 539 leak-free",
    "results": {k: float(v) for k, v in res.items()},
    "best": best,
    "best_ba": float(res[best]),
    "ge_target": bool(res[best] >= 0.765),
    "note": "cross-transfer + coefficient averaging + feature concat; structurally distinct from logit averaging",
}
(OUT / "cross_readout_transfer_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/cross_readout_transfer_meta.json")
print("Experiment 79 complete.")
