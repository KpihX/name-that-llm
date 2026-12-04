#!/usr/bin/env python3
"""214 - rebuild LOO-centered OOF for 6 halley 14B models from cached val_feats (CPU matmul)."""

import warnings

warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import log_softmax

ROOT = Path(".")
OUT = ROOT / "assets/outputs"
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
g = train["prompt_id"].values
N = len(train)
POOL = [2, 4, 6, 8, 12, 16, 20, 24]
MODELS = [
    "lora14b_e2",
    "lora14b_p9",
    "lora14b_p10",
    "lora14b_v1",
    "lora14b_p2x_g1",
    "lora14b_p2x_h2",
]


def centred(F, groups, Wc, bc, loo=True):
    Fc = np.zeros(F.shape, np.float32)
    for gg in np.unique(groups):
        m = groups == gg
        n = int(m.sum())
        sc = (n / (n - 1)) if (loo and n > 1) else 1.0
        Fc[m] = (F[m] - F[m].mean(0)) * sc
    return log_softmax(Fc @ Wc.T + bc, axis=1)


for m in MODELS:
    D = ROOT / "assets/inputs/halley_rebuild" / f"halley_{m}"
    out = np.full((N, 18), np.nan, np.float32)
    for k in range(5):
        f = D / "val_feats.npy" if k == 0 else D / f"fold{k}_val_feats.npy"
        i = D / "val_idx.npy" if k == 0 else D / f"fold{k}_val_idx.npy"
        h = D / "heads.pt" if k == 0 else D / f"fold{k}_heads.pt"
        F = np.load(f).astype(np.float32)
        idx = np.load(i).astype(int)
        hd = torch.load(h, map_location="cpu", weights_only=True)
        Wc = hd["centered.weight"].numpy().astype(np.float32)
        bc = hd["centered.bias"].numpy().astype(np.float32)
        # plain-head alignment check
        Wp = hd["plain.weight"].numpy().astype(np.float32)
        bp = hd["plain.bias"].numpy().astype(np.float32)
        pub = np.load(D / ("val_logp.npy" if k == 0 else f"fold{k}_val_logp.npy"))
        err = float(np.abs(log_softmax(F @ Wp.T + bp, axis=1) - pub).max())
        assert err < 0.05, f"{m} fold{k} align_err={err}"
        out[idx] = np.exp(centred(F, g[idx], Wc, bc, loo=True))
        del F, hd
    assert np.isfinite(out).all()
    p = OUT / f"{m}_centered_loo_oof.npy"
    t = Path(str(p) + ".tmp")
    with open(t, "wb") as fh:
        np.save(fh, out)
    t.replace(p)
    print(f"{m}: LOO OOF saved, align OK all folds", flush=True)
print("DONE", flush=True)
