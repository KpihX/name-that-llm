#!/usr/bin/env python3
"""218 - rebuild centered OOF for GLM/OLMo/Gemma families from cached val_feats."""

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


def centered_row(F, Wc, bc):
    return log_softmax((F - F.mean(1, keepdims=True)) @ Wc.T + bc, axis=1)


def centered_grp(F, groups, Wc, bc):
    Fc = np.zeros(F.shape, np.float32)
    for gg in np.unique(groups):
        m = groups == gg
        Fc[m] = F[m] - F[m].mean(0)
    return log_softmax(Fc @ Wc.T + bc, axis=1)


MODELS = ["glm9b_p4", "olmo13b_p5", "gemma9b_v1"]
for m in MODELS:
    D = ROOT / "assets/inputs/halley_rebuild" / f"halley_{m}"
    pref = np.full((N, 18), np.nan, np.float32)
    grp = np.full((N, 18), np.nan, np.float32)
    for k in range(5):
        f = D / "val_feats.npy" if k == 0 else D / f"fold{k}_val_feats.npy"
        i = D / "val_idx.npy" if k == 0 else D / f"fold{k}_val_idx.npy"
        h = D / "heads.pt" if k == 0 else D / f"fold{k}_heads.pt"
        F = np.load(f).astype(np.float32)
        idx = np.load(i).astype(int)
        hd = torch.load(h, map_location="cpu", weights_only=True)
        Wc = hd["centered.weight"].numpy().astype(np.float32)
        bc = hd["centered.bias"].numpy().astype(np.float32)
        Wp = hd["plain.weight"].numpy().astype(np.float32)
        bp = hd["plain.bias"].numpy().astype(np.float32)
        pub = np.load(D / ("val_logp.npy" if k == 0 else f"fold{k}_val_logp.npy"))
        err = float(np.abs(log_softmax(F @ Wp.T + bp, axis=1) - pub).max())
        if err > 0.05:
            print(f"{m} fold{k} align_err={err:.3g} SKIP (head/feat mismatch)", flush=True)
            break
        pref[idx] = np.exp(centered_row(F, Wc, bc))
        grp[idx] = np.exp(centered_grp(F, g[idx], Wc, bc))
        del F, hd
    else:
        assert np.isfinite(pref).all() and np.isfinite(grp).all()
        for tag, a in [("pref", pref), ("group", grp)]:
            p = OUT / f"{m}_centered_{tag}_oof.npy"
            t = Path(str(p) + ".tmp")
            with open(t, "wb") as fh:
                np.save(fh, a)
            t.replace(p)
        print(f"{m}: BOTH OOF saved (align OK all folds)", flush=True)
print("DONE", flush=True)
