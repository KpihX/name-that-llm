#!/usr/bin/env python3
"""Assemble the 5 Qwen3Emb fold logits into a full (2699,18) CLASSES-order OOF.

Each fold file is (540,18) log-probs in CLASSES order from train_qwen3emb06b.py.
Fold k covers rows where utkarsh folds.npy == k. Scatter by id alignment:
the script's held-out rows follow train.csv order for that fold, so rows with
folds==k (in ascending train order) receive fold k's logits in order.

Writes assets/outputs/qwen3emb06b_oof.npy atomically. Refuses to run unless
all 5 fold files exist and every row is finite. Prints per-fold sanity stats.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
CLASSES = sorted(pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")["model"].unique())
N = 2699
K = len(CLASSES)
folds = np.load(ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy")

oof = np.full((N, K), np.nan, dtype=float)
for f in range(5):
    p = OUT / f"qwen3emb06b_fold{f}.npy"
    if not p.exists():
        raise FileNotFoundError(f"missing fold {f}: {p} (cannot assemble partial OOF)")
    a = np.load(p).astype(float)
    idx = np.where(folds == f)[0]
    if a.shape != (len(idx), K):
        raise ValueError(f"fold {f}: shape {a.shape} != {(len(idx), K)}")
    if not np.isfinite(a).all():
        raise ValueError(f"fold {f}: non-finite logits")
    oof[idx] = a

if not np.isfinite(oof).all():
    raise ValueError("assembled OOF has non-finite rows")
assert oof.shape == (N, K)
tmp = OUT / "qwen3emb06b_oof.npy.tmp"
# np.save appends ".npy" when the path lacks it; use an explicit handle so the
# atomic temp name is written verbatim (otherwise replace() cannot find it).
with tmp.open("wb") as fh:
    np.save(fh, oof)
tmp.replace(OUT / "qwen3emb06b_oof.npy")

y = np.array([CLASSES.index(m) for m in pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")["model"]])
print("assembled", oof.shape, "finite", bool(np.isfinite(oof).all()))
print("plain_argmax_ba", round(float((oof.argmax(1) == y).mean()), 6))
print("centered_argmax_ba", round(float(((oof - oof.mean(0)).argmax(1) == y).mean()), 6))
