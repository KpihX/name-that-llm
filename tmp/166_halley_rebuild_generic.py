#!/usr/bin/env python3
"""166 - Generic centered-OOF rebuild for any halley model with per-fold val_feats + heads.pt.
Usage: python 166_halley_rebuild_generic.py <model_name>
Expects files in /tmp/ntl/assets/inputs/halley_<model>/ :
  fold0: val_feats.npy, heads.pt, val_idx.npy, val_logp.npy
  fold k: fold{k}_val_feats.npy, fold{k}_heads.pt, fold{k}_val_idx.npy, fold{k}_val_logp.npy
Writes /tmp/ntl/assets/inputs/<model>_centered_group_oof.npy (softmax, halley column order).
Aborts if plain head fails to reproduce published val_logp within 0.05 on any fold.
"""

import warnings

warnings.filterwarnings("ignore")
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import log_softmax

model = sys.argv[1]
ROOT = Path("/tmp/ntl")
D = ROOT / "assets/inputs" / f"halley_{model}"
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
g = train["prompt_id"].values
N = len(train)


def fp(k, name):
    return (D / f"val_{name}.npy") if k == 0 else (D / f"fold{k}_val_{name}.npy")


def hp(k):
    return (D / "heads.pt") if k == 0 else (D / f"fold{k}_heads.pt")


def centred(F, groups, W, b, loo=False):
    Fc = np.zeros(F.shape, np.float32)
    for gg in np.unique(groups):
        m = groups == gg
        n = int(m.sum())
        sc = (n / (n - 1)) if (loo and n > 1) else 1.0
        Fc[m] = (F[m] - F[m].mean(0)) * sc
    return log_softmax(Fc @ W.T + b, axis=1)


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
p = ROOT / "assets/inputs" / f"{model}_centered_group_oof.npy"
t = Path(str(p) + ".tmp")
with open(t, "wb") as fh:
    np.save(fh, out)
t.replace(p)
print(f"SAVED {p} shape={out.shape}", flush=True)
