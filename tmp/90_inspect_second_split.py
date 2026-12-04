#!/usr/bin/env python3
"""90_inspect_second_split.py - Inspect the newly downloaded second-split artifacts.
CRITICAL checks before any use:
  - do the validation ids overlap claude-head fold0's TRAINING rows? (if yes, claude readout
    on these features = LEAKAGE, exactly exp83's 0.9366 trap -> must NOT be used)
  - feature dim vs readout coef width
  - presence of center_coef (strong center readout) and its standalone center-Hungarian BA
  - overlap between fivefold outer1 and s7 job folds (to find other leak-free backbones)
"""

import warnings

warnings.filterwarnings("ignore")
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
all_ids = set(train["id"].astype(str))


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


claude_ids = set(
    np.load(ROOT / "assets/inputs/lora_heads/fold0/validation_features.npz", allow_pickle=True)[
        "ids"
    ].tolist()
)
claude_train = all_ids - claude_ids  # the 2160 rows the claude readout SAW
print(f"claude fold0: val={len(claude_ids)} train={len(claude_train)}")
SS = ROOT / "assets/inputs/second_split"

candidates = [
    (
        "fivefold_outer1",
        SS / "ntl-lora24-fivefold-training/lora24/outer1/validation_features.npz",
        SS / "ntl-lora24-fivefold-training/lora24/outer1/readouts.npz",
    ),
    (
        "qwen25_instyle_job0",
        SS / "ntl-train-lora-qwen25-instyle/lora_out/job_0/valid_features.npz",
        SS / "ntl-train-lora-qwen25-instyle/lora_out/job_0/readouts.npz",
    ),
]
for tag, vf, rn in candidates:
    print(f"\n=== {tag} ===")
    if not (vf.exists() and rn.exists()):
        print("  N/D")
        continue
    z = np.load(vf, allow_pickle=True)
    print("  keys:", z.files)
    ids = None
    for k in ["ids", "id"]:
        if k in z.files:
            ids = z[k].tolist()
            break
    F = z["features"] if "features" in z.files else None
    if F is None:
        print("  no features key")
        continue
    print(f"  features={F.shape} dtype={F.dtype} ids={len(ids) if ids else None}")
    if ids is not None:
        s = set(str(i) for i in ids)
        print(f"  overlap with claude VAL(outer0): {len(s & claude_ids)}/{len(s)}")
        print(
            f"  overlap with claude TRAIN(2160): {len(s & claude_train)}/{len(s)}  <-- >0 means claude readout LEAKS"
        )
    r = np.load(rn, allow_pickle=True)
    print("  readout keys:", r.files)
    if "plain_coef" in r.files:
        print("  plain_coef", r["plain_coef"].shape)
    if "center_coef" in r.files:
        print("  center_coef", r["center_coef"].shape)
    if "claude_coef" in r.files:
        print("  claude_coef", r["claude_coef"].shape)
    if ids is not None and "plain_coef" in r.files and F.shape[1] == r["plain_coef"].shape[1]:
        perm = (
            [list(r["classes"]).index(c) for c in CLASSES]
            if all(c in list(r["classes"]) for c in CLASSES)
            else None
        )
        if perm is None:
            print("  class mismatch")
            continue
        gg = np.array([tidx.loc[str(i), "prompt_id"] for i in ids])
        gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
        y = np.array([CLASSES.index(tidx.loc[str(i), "model"]) for i in ids])
        Lp = (F @ r["plain_coef"].T + r["plain_intercept"])[:, perm]
        ba_p = balanced_accuracy_score(y, hung(Lp, gr))
        print(f"  plain-Hung BA = {ba_p:.6f}")
        if "center_coef" in r.files:
            Fc = F.copy()
            for ix in gr:
                Fc[ix] -= F[ix].mean(0)
            Lc = (Fc @ r["center_coef"].T + r["center_intercept"])[:, perm]
            ba_c = balanced_accuracy_score(y, hung(Lc, gr))
            print(f"  center-Hung BA = {ba_c:.6f}")
print("\nInspection complete.")
