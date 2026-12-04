#!/usr/bin/env python3
"""188 - Local centered-OOF rebuild for halley 14B variants (CPU matmul, exp166 port)."""

import warnings

warnings.filterwarnings("ignore")
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax

ROOT = Path(".")
AD = ROOT / "assets/inputs/halley_rebuild"
OUT = ROOT / "assets/outputs"
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
g = train["prompt_id"].values
N = len(train)
model = sys.argv[1]
D = AD / f"halley_{model}"


def fp(k, name):
    return (D / f"val_{name}.npy") if k == 0 else (D / f"fold{k}_val_{name}.npy")


def hp(k):
    return (D / "heads.pt") if k == 0 else (D / f"fold{k}_heads.pt")


import torch


def centred(F, groups, Wc, bc, loo=False):
    Fc = np.zeros(F.shape, np.float32)
    for gg in np.unique(groups):
        m = groups == gg
        n = int(m.sum())
        sc = (n / (n - 1)) if (loo and n > 1) else 1.0
        Fc[m] = (F[m] - F[m].mean(0)) * sc
    return log_softmax(Fc @ Wc.T + bc, axis=1)


out = np.full((N, 18), np.nan, np.float32)
for k in range(5):
    F = np.load(fp(k, "feats")).astype(np.float32)
    idx = np.load(fp(k, "idx")).astype(int)
    pub = np.load(fp(k, "logp"))
    h = torch.load(hp(k), map_location="cpu", weights_only=True)
    Wp = h["plain.weight"].numpy().astype(np.float32)
    bp = h["plain.bias"].numpy().astype(np.float32)
    Wc = h["centered.weight"].numpy().astype(np.float32)
    bc = h["centered.bias"].numpy().astype(np.float32)
    err = float(np.abs(log_softmax(F @ Wp.T + bp, axis=1) - pub).max())
    print(f"{model} fold{k} n={len(idx)} align_err={err:.3g}", flush=True)
    if err > 0.05:
        print("ALIGNMENT FAIL - abort", flush=True)
        raise SystemExit(1)
    out[idx] = np.exp(centred(F, g[idx], Wc, bc))
    del F, h
assert np.isfinite(out).all()
p = OUT / f"{model}_centered_group_oof.npy"
t = Path(str(p) + ".tmp")
with open(t, "wb") as fh:
    np.save(fh, out)
t.replace(p)
print(f"SAVED {p} shape={out.shape}", flush=True)
