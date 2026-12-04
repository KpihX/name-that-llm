#!/usr/bin/env python3
"""161 - Rebuild centered OOF for halley llama8b_p2x from per-fold val_feats + heads.pt.
CPU-only. Verifies the plain head reproduces published val_logp before applying the
centered head. Writes softmax probabilities in HALLEY column order for tmp/160_oof_guard.py.
"""

import warnings

warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import log_softmax

ROOT = Path("/tmp/ntl")
D = ROOT / "assets/inputs/halley_llama8b"
OUT = ROOT / "assets/inputs"
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
g = train["prompt_id"].values
N = len(train)
HALLEY = [
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "qwen3.8-max",
    "glm-5.3",
    "glm-5.3-flash",
    "kimi-k3",
]


def fp(k, name):
    return (D / f"val_{name}.npy") if k == 0 else (D / f"fold{k}_val_{name}.npy")


def hp(k):
    return (D / "heads.pt") if k == 0 else (D / f"fold{k}_heads.pt")


def centred(F, groups, W, b, loo):
    Fc = np.zeros(F.shape, np.float32)
    for gg in np.unique(groups):
        m = groups == gg
        n = int(m.sum())
        scale = (n / (n - 1)) if (loo and n > 1) else 1.0
        Fc[m] = (F[m] - F[m].mean(0)) * scale
    return log_softmax(Fc @ W.T + b, axis=1)


res = {False: np.full((N, 18), np.nan, np.float32), True: np.full((N, 18), np.nan, np.float32)}
plain = np.full((N, 18), np.nan, np.float32)
for k in range(5):
    F = np.load(fp(k, "feats")).astype(np.float32)
    idx = np.load(fp(k, "idx")).astype(int)
    val_logp = np.load(fp(k, "logp"))
    h = torch.load(hp(k), map_location="cpu", weights_only=True)
    Wp = h["plain.weight"].numpy().astype(np.float32)
    bp = h["plain.bias"].numpy().astype(np.float32)
    Wc = h["centered.weight"].numpy().astype(np.float32)
    bc = h["centered.bias"].numpy().astype(np.float32)
    lp_plain = log_softmax(F @ Wp.T + bp, axis=1)
    err = float(np.abs(lp_plain - val_logp).max())
    print(f"fold{k} n={len(idx)} plain-vs-published max|err|={err:.6g}", flush=True)
    if err > 0.05:
        print(f"ALIGNMENT FAIL fold{k} - abort", flush=True)
        raise SystemExit(1)
    groups = g[idx]
    plain[idx] = np.exp(lp_plain)
    for loo in (False, True):
        res[loo][idx] = np.exp(centred(F, groups, Wc, bc, loo))
    del F, h, lp_plain
for loo in (False, True):
    assert np.isfinite(res[loo]).all()
    p = OUT / f"llama8b_centered_{'loo' if loo else 'group'}_oof.npy"
    tmp = Path(str(p) + ".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, res[loo])
    tmp.replace(p)
    print(f"saved {p} shape={res[loo].shape} outer0_ref_acc pending", flush=True)
p = OUT / "llama8b_plain_oof.npy"
with open(str(p) + ".tmp", "wb") as fh:
    np.save(fh, plain)
Path(str(p) + ".tmp").replace(p)
print("saved plain", flush=True)
