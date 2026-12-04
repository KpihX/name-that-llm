#!/usr/bin/env python3
"""202 - extract kokatrn centered OOF: fold k scores outer{k} rows. Two variants."""

import warnings

warnings.filterwarnings("ignore")
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from safetensors.torch import load_file
from scipy.special import log_softmax
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path("/tmp/ntl")
BASE = ROOT / "Qwen3-14B-Base"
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
N = len(train)
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}
texts = train["text"].astype(str).tolist()
POOL = [2, 4, 6, 8, 12, 16, 20, 24]
KEEP = 27
MAXLEN = 447
perm = list(range(K))
tok = AutoTokenizer.from_pretrained(BASE)
tok.padding_side = "right"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
cfg = AutoConfig.from_pretrained(BASE)
cfg.num_hidden_layers = KEEP
cfg.use_cache = False
v1 = np.full((N, K), np.nan, np.float32)
v2 = np.full((N, K), np.nan, np.float32)
v1p = np.full((N, K), np.nan, np.float32)
for k in range(5):
    adp = ROOT / "assets/inputs" / f"kokatrn_f{k}"
    z = np.load(
        ROOT
        / f"assets/inputs/second_split/ntl-lora24-fivefold-training/lora24/outer{k}/validation_features.npz",
        allow_pickle=True,
    )
    ids = z["ids"].tolist()
    rows = np.array([id2row[i] for i in ids])
    enc = [
        tok(texts[i], add_special_tokens=False, truncation=True, max_length=MAXLEN)["input_ids"]
        for i in rows
    ]
    trunk = AutoModel.from_pretrained(
        BASE, config=cfg, dtype=torch.bfloat16, device_map={"": "cuda:0"}
    ).eval()
    lm = PeftModel.from_pretrained(trunk, adp / "adapter").eval()
    h = load_file(adp / "heads.safetensors")
    Wc = h["centered.weight"].float().cuda()
    Bc = h["centered.bias"].float().cuda()
    Wp = h["plain.weight"].float().cuda()
    Bp = h["plain.bias"].float().cuda()
    norms = torch.nn.ModuleList([torch.nn.LayerNorm(5120) for _ in POOL])
    sd = {}
    for j in range(len(POOL)):
        for nm2 in ["weight", "bias"]:
            sd[f"{j}.{nm2}"] = h[f"norms.{j}.{nm2}"].float()
    norms.load_state_dict(sd)
    norms = norms.cuda().float()
    Fs = []
    for s in range(0, len(enc), 2):
        batch = tok.pad({"input_ids": enc[s : s + 2]}, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            hs = lm(**batch, output_hidden_states=True, use_cache=False).hidden_states
            m = batch["attention_mask"].unsqueeze(-1).float()
            m[:, 0] = 0
            F = torch.cat(
                [
                    nm((hs[L].float() * m).sum(1) / m.sum(1).clamp(min=1))
                    for L, nm in zip(POOL, norms)
                ],
                -1,
            )
        Fs.append(F.float().cpu().numpy())
        del hs, batch, F
        gc.collect()
        torch.cuda.empty_cache()
    F = np.concatenate(Fs, 0).astype(np.float32)  # (n,40960)
    # V1: prefilter style (per-row feature mean subtract) then centered head
    L1 = (F - F.mean(1, keepdims=True)) @ Wc.cpu().numpy().T + Bc.cpu().numpy()
    L1p = (F - F.mean(1, keepdims=True)) @ Wp.cpu().numpy().T + Bp.cpu().numpy()
    # V2: group-center across rows of same prompt, then centered head
    Fg = F.copy()
    for p in np.unique(g[rows]):
        ix = np.where(g[rows] == p)[0]
        Fg[ix] -= F[ix].mean(0)
    L2 = Fg @ Wc.cpu().numpy().T + Bc.cpu().numpy()
    v1[rows] = np.exp(L1[:, perm])
    v1p[rows] = np.exp(L1p[:, perm])
    v2[rows] = np.exp(L2[:, perm])
    a1 = (L1.argmax(1) == y[rows]).mean()
    a2 = (L2.argmax(1) == y[rows]).mean()
    ap = (L1p.argmax(1) == y[rows]).mean()
    print(
        f"fold{k} n={len(rows)} outer0-style centered={a1:.4f} group-centered={a2:.4f} plain={ap:.4f}",
        flush=True,
    )
    del trunk, lm, Wc, Bc, Wp, Bp, norms, F
    gc.collect()
    torch.cuda.empty_cache()
assert np.isfinite(v1).all() and np.isfinite(v2).all() and np.isfinite(v1p).all()
for tag, arr in [("pref", v1), ("group", v2), ("plain", v1p)]:
    p = OUT / f"kokatrn_centered_{tag}_oof.npy"
    t = Path(str(p) + ".tmp")
    with open(t, "wb") as fh:
        np.save(fh, arr)
    t.replace(p)
    print("SAVED", p, flush=True)
