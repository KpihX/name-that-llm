#!/usr/bin/env python3
"""131 - Deterministic typography guards as a NEW signal family (CPU only).
Top-5 writeup rules: curly apostrophe (’) never Claude/GLM; curly quotes (“) absent
Claude/GLM; spaced em-dash — only Claude Opus 4.6/Opus5/GLM5.3/GLM5.3-flash;
standard em-dash absent Gemini 3.1/3.6/3.8.
Measure per-class violation rates and standalone BA, then build a soft penalty logit
usable in the k=2 gate.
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
K = len(CLASSES)
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
y = np.array([CLASSES.index(m) for m in train["model"]])
texts = train["text"].astype(str).tolist()
CACHE = OUT / "typography_logits.npy"
if CACHE.exists():
    L = np.load(CACHE)
    print("reuse", L.shape)
    raise SystemExit(0)

idx = {c: i for i, c in enumerate(CLASSES)}
forbidden = {
    "\u2019": [
        idx[c]
        for c in [
            "claude-fable-5",
            "claude-opus-4-6",
            "claude-opus-4-8",
            "claude-opus-5",
            "claude-sonnet-5",
            "glm-5.3",
            "glm-5.3-flash",
        ]
    ],
    "\u201c": [
        idx[c]
        for c in [
            "claude-fable-5",
            "claude-opus-4-6",
            "claude-opus-4-8",
            "claude-opus-5",
            "claude-sonnet-5",
            "glm-5.3",
            "glm-5.3-flash",
        ]
    ],
    " \u2014": [
        i
        for i in range(K)
        if i
        not in [idx["claude-opus-4-6"], idx["claude-opus-5"], idx["glm-5.3"], idx["glm-5.3-flash"]]
    ],
    "\u2014": [idx[c] for c in ["gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.8-flash"]],
}
L = np.zeros((len(texts), K), float)
for i, t in enumerate(texts):
    for ch, cls in forbidden.items():
        if ch in t:
            for c in cls:
                L[i, c] -= 1.0
print("rows with any penalty", (L < 0).any(1).sum(), "/", len(texts))
# standalone argmax: unpenalised classes tied at 0 -> uniform among them
P = np.exp(L)
P /= P.sum(1, keepdims=True)
pred = P.argmax(1)
print("standalone argmax BA", balanced_accuracy_score(y, pred))
# per-class violation rate
viol = {CLASSES[c]: float((L[y == c] < 0).any(1).mean()) for c in range(K)}
print("violation rates", {k: round(v, 3) for k, v in viol.items()})
np.save(CACHE, L)
json.dump(
    {"standalone_ba": float(balanced_accuracy_score(y, pred)), "violation": viol},
    open(OUT / "typography_guard_meta.json", "w"),
    indent=2,
)
print("saved")
