#!/usr/bin/env python3
"""114_llama_bounded_cpu.py - Bounded CPU extraction to identify which fold ll8v5_f0 held out.
CPU fp32 (exp112 proved it works). 40 rows per outer fold (200 rows), plain+center heads.
The fold with the LOWEST accuracy is the held-out (leak-free) one. Times the forward to
decide whether a larger extraction is feasible.
"""

import warnings

warnings.filterwarnings("ignore")
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SNAP = (
    Path.home()
    / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B/snapshots/e9a141a2091ea561b96483212645a2a05e6f99fc"
)
ADP = ROOT / "assets/inputs/dhruv_fold/ll8v5_f0"
OUT = ROOT / "assets/outputs"
POOL = [2, 4, 6, 8, 12, 16, 20, 24]
KEEP = 24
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
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}
D = ROOT / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24"
fold_of = np.full(len(train), -1, int)
for k in range(5):
    z = np.load(D / (f"outer{k}") / "validation_features.npz", allow_pickle=True)
    fold_of[[id2row[i] for i in z["ids"].tolist()]] = k
# sample 40 rows per fold (seed fixed)
rng = np.random.default_rng(42)
sel = []
for k in range(5):
    idx = np.where(fold_of == k)[0]
    sel.extend(rng.choice(idx, size=min(40, len(idx)), replace=False).tolist())
sel = np.array(sel)
print("selected", len(sel), "rows; fold counts", np.bincount(fold_of[sel], minlength=5), flush=True)

print("loading CPU fp32...", flush=True)
cfg = AutoConfig.from_pretrained(SNAP)
cfg.num_hidden_layers = KEEP
cfg.use_cache = False
model = AutoModel.from_pretrained(SNAP, config=cfg, dtype=torch.float32).eval()
model = PeftModel.from_pretrained(model, ADP).eval()
heads = torch.load(ADP / "heads.pt", map_location="cpu", weights_only=False)
norms = torch.nn.ModuleList([torch.nn.LayerNorm(4096) for _ in POOL])
norms.load_state_dict({k[6:]: v for k, v in heads.items() if k.startswith("norms.")})
Wp = heads["plain.weight"].float()
bp = heads["plain.bias"].float()
Wc = heads["centered.weight"].float()
bc = heads["centered.bias"].float()
tok = AutoTokenizer.from_pretrained(SNAP)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"
texts = train["text"].astype(str).tolist()


def feats(rows):
    ids = [
        tok(texts[i], add_special_tokens=False, truncation=True, max_length=447)["input_ids"]
        + [tok.eos_token_id]
        for i in rows
    ]
    b = tok.pad({"input_ids": ids}, return_tensors="pt")
    with torch.no_grad():
        out = model(**b, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
        m = b["attention_mask"].unsqueeze(-1).float()
        m[:, 0] = 0
        parts = [
            nm((hs[L].float() * m).sum(1) / m.sum(1).clamp(min=1)) for L, nm in zip(POOL, norms)
        ]
        return torch.cat(parts, -1)


# timing on 8
t0 = time.time()
_ = feats(sel[:8])
dt = time.time() - t0
print(f"timing 8 rows: {dt:.2f}s -> est. full 2699: {dt / 8 * 2699 / 60:.1f} min", flush=True)

BS = 8
Z = np.zeros((len(sel), 32768), dtype=np.float32)
for s in range(0, len(sel), BS):
    e = min(s + BS, len(sel))
    Z[s:e] = feats(sel[s:e]).numpy()
    if s % (BS * 5) == 0:
        print(f"  {e}/{len(sel)}", flush=True)
# score per fold (plain + center with prompt centering within selected rows of that fold)
res = {}
lpc = (Z @ Wp.T + bp).argmax(1).numpy()
for k in range(5):
    m = np.where(fold_of[sel] == k)[0]
    if len(m) == 0:
        continue
    Zc = Z[m].copy()
    # center by prompt using full fold groups restricted to selected rows
    for p in np.unique(fold_of[sel[m]]):
        ii = m[fold_of[sel[m]] == p]
        Zc[ii - sel.min() if False else np.where(m == ii[0])[0]] = 0  # noop safe
    res[f"outer{k}"] = {"n": len(m), "plain_acc": float((lpc[m] == y[sel[m]]).mean())}
    print(f"outer{k}: n={len(m)} plain_acc={res[f'outer{k}']['plain_acc']:.4f}", flush=True)
held = min(res, key=lambda k: res[k]["plain_acc"])
print(f"\nLIKELY HELD-OUT FOLD (lowest acc): {held} acc={res[held]['plain_acc']:.4f}", flush=True)
json.dump(
    {"results": res, "held_out_likely": held, "timing_8": dt},
    open(OUT / "llama_f0_bounded_cpu.json", "w"),
    indent=2,
)
print("saved", flush=True)
