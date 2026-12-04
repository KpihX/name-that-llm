#!/usr/bin/env python3
"""124 - Evaluate the 4-view leak-free lexical probabilities in the k=2 regime.
These were only ever scored under full-18 Hungarian. Deployment = k=2 subsampled argmax.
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
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
y = np.array([CLASSES.index(m) for m in train["model"]])
g = train["prompt_id"].values
prompts = list(dict.fromkeys(g))
groups = [np.where(g == p)[0] for p in prompts]


def k2_argmax(L, nseed=20):
    accs = []
    for seed in range(nseed):
        rng = np.random.default_rng(seed)
        sel = []
        for idx in groups:
            sel.extend(rng.choice(idx, size=min(2, len(idx)), replace=False).tolist())
        sel = np.array(sel)
        accs.append(float(balanced_accuracy_score(y[sel], L[sel].argmax(1))))
    return float(np.mean(accs)), float(np.std(accs))


files = [
    "probs_leakfree_official_char.npy",
    "probs_leakfree_official_word.npy",
    "probs_leakfree_official_shape.npy",
    "probs_leakfree_official_function.npy",
    "probs_leakfree_official_combined.npy",
    "probs_leakfree_official_calibrated_A.npy",
    "probs_leakfree_official_calibrated_B.npy",
]
res = {}
for f in files:
    p = OUT / f
    if not p.exists():
        continue
    P = np.load(p).astype(float)
    L = np.log(np.clip(P, 1e-12, 1))
    k2a, k2s = k2_argmax(L)
    fa = float(balanced_accuracy_score(y, L.argmax(1)))
    res[f] = {"full_argmax": fa, "k2_argmax": k2a, "k2_std": k2s}
    print(f"{f:44s} full={fa:.4f} k2={k2a:.4f}+-{k2s:.3f}", flush=True)

# blend all 4 views
Pv = [
    np.log(np.clip(np.load(OUT / f).astype(float), 1e-12, 1))
    for f in files[:4]
    if (OUT / f).exists()
]
if len(Pv) == 4:
    for w in [0.0, 0.25, 0.5, 0.75, 1.0]:
        Lb = (
            np.mean(Pv, axis=0) * (1 - w)
            + np.load(OUT / "probs_leakfree_official_combined.npy").astype(float) * w
        )
        a, s = k2_argmax(Lb)
        print(f"  blend mean4 + combined w={w:.2f} k2={a:.4f}", flush=True)
meta = {
    "script": "124_lexical_k2_eval.py",
    "by_signal": res,
    "note": "lexical views first evaluated in deployable k=2 regime",
}
(OUT / "lexical_k2_eval_meta.json").write_text(json.dumps(meta, indent=2))
print("saved", flush=True)
