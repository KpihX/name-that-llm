#!/usr/bin/env python3
"""121 - Re-evaluate the 6-signal OOF stack in the REAL test regime.

Public field evidence: hidden test has ~1-3 passages per prompt (not 18).
Full-18 Hungarian inflates CV by +8.5% but is LB-negative; k=2 subsampled CV
correlates r=0.91 with LB. This script measures the stack under k in {1,2,3,5,18}.
Logits are already OOF (leak-free), so no fold leakage in the logits themselves.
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
y = np.array([CLASSES.index(m) for m in train["model"]])
g = train["prompt_id"].values
L = np.load(OUT / "oof_stack_logits.npy")
prompts = list(dict.fromkeys(g))
groups = [np.where(g == p)[0] for p in prompts]
print(
    "prompts",
    len(prompts),
    "group sizes",
    np.unique([len(x) for x in groups], return_counts=True),
    flush=True,
)


def hungarian(Ls, gr):
    P = np.exp(Ls - Ls.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    out = np.full(len(Ls), -1, dtype=int)
    for idx in gr:
        idx = np.asarray(idx)
        if len(idx) < 2 or len(idx) > 18:
            continue
        # rectangular: any distinct columns, not just the first len(idx)
        rr, cc = linear_sum_assignment(-np.log(np.clip(P[idx, :], 1e-12, 1)))
        for a, b in zip(rr, cc):
            out[idx[a]] = b
    return out


def ba_mixed(Ls, gr, yy):
    hp = hungarian(Ls, gr)
    pred = Ls.argmax(1).copy()
    m = hp >= 0
    pred[m] = hp[m]
    return float(balanced_accuracy_score(yy, pred))


print(
    f"FULL 2699: argmax={balanced_accuracy_score(y, L.argmax(1)):.6f} fullH={ba_mixed(L, groups, y):.6f}",
    flush=True,
)
res = {}
for kk in [1, 2, 3, 5, 18]:
    accs_arg = []
    accs_h = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        sel = []
        gr = []
        for gi, idx in enumerate(groups):
            s = rng.choice(idx, size=min(kk, len(idx)), replace=False)
            sel.extend(s.tolist())
            gr.append(np.arange(len(sel) - len(s), len(sel)))
        sel = np.array(sel)
        yy = y[sel]
        Ls = L[sel]
        accs_arg.append(float(balanced_accuracy_score(yy, Ls.argmax(1))))
        accs_h.append(ba_mixed(Ls, gr, yy))
    res[f"k{kk}"] = {
        "argmax_mean": float(np.mean(accs_arg)),
        "argmax_std": float(np.std(accs_arg)),
        "hungarian_mean": float(np.mean(accs_h)),
        "hungarian_std": float(np.std(accs_h)),
        "hung_gain": float(np.mean(accs_h) - np.mean(accs_arg)),
    }
    print(
        f"k={kk:2d}: argmax={np.mean(accs_arg):.4f}±{np.std(accs_arg):.3f} hung={np.mean(accs_h):.4f}±{np.std(accs_h):.3f} gain={np.mean(accs_h) - np.mean(accs_arg):+.4f}",
        flush=True,
    )
meta = {
    "script": "121_subsampled_k_eval.py",
    "full_argmax": float(balanced_accuracy_score(y, L.argmax(1))),
    "full_hungarian": float(ba_mixed(L, groups, y)),
    "by_k": res,
    "note": "If hidden test is k=2, the deployment BA is the k=2 row, NOT the full-18 row",
}
(OUT / "subsampled_k_eval_meta.json").write_text(json.dumps(meta, indent=2))
print("saved", flush=True)
