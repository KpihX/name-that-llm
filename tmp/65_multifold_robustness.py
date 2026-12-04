#!/usr/bin/env python3
"""65_multifold_robustness.py - Confirm the center+Hungarian transform across the 5
INDEPENDENT CV folds of the public lora24 heads, plus verify the centered-readout
interpretation on the already-available claude-head fold0.

Each job_k has valid_features.npz + readouts.npz; valid features are leak-free w.r.t.
that job's readout. Same structural transform (prompt-centering + Hungarian), no tuning.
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


def hungarian_logits(L, groups):
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    out = np.zeros(len(L), dtype=int)
    for idx in groups:
        cols = np.arange(K)[: len(idx)]
        rr, cc = linear_sum_assignment(-np.log(np.clip(P[np.ix_(idx, cols)], 1e-12, 1)))
        for a, b in zip(rr, cc):
            out[idx[a]] = cols[b]
    return out


def eval_fold(vfeat, rnpz, tag):
    z = np.load(vfeat, allow_pickle=True)
    # detect ids key
    idkey = "ids" if "ids" in z.files else None
    if idkey is None:
        return None
    ids, F = z[idkey].tolist(), z["features"].astype(np.float64)
    r = np.load(rnpz, allow_pickle=True)
    classes = list(r["classes"])
    if not all(c in classes for c in CLASSES):
        return None
    perm = [classes.index(c) for c in CLASSES]
    # features might be 16384-d (16 layers) or 32768-d (8 layers) -> adapt to coef width
    if "plain_coef" not in r.files:
        return None
    w = r["plain_coef"].shape[1]
    if F.shape[1] != w:
        return None
    y = np.array([CLASSES.index(train.loc[i, "model"]) for i in ids])
    g = np.array([train.loc[i, "prompt_id"] for i in ids])
    groups = [np.where(g == grp)[0] for grp in dict.fromkeys(g)]
    Lp = (F @ r["plain_coef"].T + r["plain_intercept"])[:, perm]
    Fc = F.copy()
    for idx in groups:
        Fc[idx] -= F[idx].mean(0, keepdims=True)
    if "center_coef" in r.files:
        Lc = (Fc @ r["center_coef"].T + r["center_intercept"])[:, perm]
        # interpretation check: center_coef on RAW features
        Lc_raw = (F @ r["center_coef"].T + r["center_intercept"])[:, perm]
    else:
        Lc = Lp
        Lc_raw = Lp
    res = {
        "tag": tag,
        "n": len(y),
        "prompts": len(groups),
        "plain_argmax": float(balanced_accuracy_score(y, Lp.argmax(1))),
        "plain_hungarian": float(balanced_accuracy_score(y, hungarian_logits(Lp, groups))),
        "center_argmax": float(balanced_accuracy_score(y, Lc.argmax(1))),
        "center_hungarian": float(balanced_accuracy_score(y, hungarian_logits(Lc, groups))),
        "center_coef_on_raw_hungarian": float(
            balanced_accuracy_score(y, hungarian_logits(Lc_raw, groups))
        ),
    }
    return res


results = []
# 1) claude-head fold0 (already available) - interpretation check
p = ROOT / "assets/inputs/lora_heads/fold0"
r = eval_fold(p / "validation_features.npz", p / "readouts.npz", "claude_head_fold0")
if r:
    results.append(r)
    print(json.dumps(r, indent=2))

# 2) public lora24 5 CV folds
base = ROOT / "assets/inputs/ntl_public_heads/name-that-llm-train-lora24-s7/lora_out"
for k in range(5):
    d = base / f"job_{k}"
    vf, rn = d / "valid_features.npz", d / "readouts.npz"
    if vf.exists() and rn.exists():
        r = eval_fold(vf, rn, f"lora24_job{k}")
        if r:
            results.append(r)
            print(
                f"[job{k}] plain={r['plain_argmax']:.4f} center={r['center_argmax']:.4f} "
                f"center_hung={r['center_hungarian']:.4f} (center_on_raw={r['center_coef_on_raw_hungarian']:.4f})"
            )
        else:
            print(f"[job{k}] skip (schema mismatch)")
    else:
        print(f"[job{k}] not present yet")

if results:
    ch = [r["center_hungarian"] for r in results]
    print(
        f"\ncenter_hungarian across {len(ch)} folds: mean={np.mean(ch):.6f} std={np.std(ch):.6f} min={min(ch):.6f} max={max(ch):.6f}"
    )
    print(f"all >=0.70? {all(x >= 0.70 for x in ch)} | all >=0.765? {all(x >= 0.765 for x in ch)}")
    meta = {
        "script": "65_multifold_robustness.py",
        "folds": results,
        "center_hung_mean": float(np.mean(ch)),
        "center_hung_std": float(np.std(ch)),
        "all_ge_070": bool(all(x >= 0.70 for x in ch)),
        "all_ge_target": bool(all(x >= 0.765 for x in ch)),
    }
    (OUT / "multifold_robustness_meta.json").write_text(json.dumps(meta, indent=2))
    print("saved assets/outputs/multifold_robustness_meta.json")
print("Experiment 65 complete.")
