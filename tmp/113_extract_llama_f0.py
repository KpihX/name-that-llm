#!/usr/bin/env python3
"""113_extract_llama_f0.py - Extract Llama-3.1-8B folded-adapter features for all 2699 rows.
Atomic checkpoints every 128 rows (project rule). Then score plain/centered heads per outer
fold to identify which fold this adapter held out (lowest score = leak-free fold).
"""

import warnings

warnings.filterwarnings("ignore")
import gc
import json
import os
import time
from pathlib import Path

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
CACHE = OUT / "cache_llama_f0"
CACHE.mkdir(exist_ok=True, parents=True)
POOL = [2, 4, 6, 8, 12, 16, 20, 24]
KEEP = 24
import numpy as np
import pandas as pd

train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
texts = train["text"].astype(str).tolist()
N = len(texts)

# checkpoint: try XPU, fallback CPU
try:
    dev = "xpu" if torch.xpu.is_available() else "cpu"
except Exception:
    dev = "cpu"
dtype = torch.float16 if dev == "xpu" else torch.float32
print("device", dev, "dtype", dtype, flush=True)
cfg = AutoConfig.from_pretrained(SNAP)
cfg.num_hidden_layers = KEEP
cfg.use_cache = False
model = AutoModel.from_pretrained(SNAP, config=cfg, dtype=dtype).eval()
model = PeftModel.from_pretrained(model, ADP).eval()
if dev == "xpu":
    model = model.to("xpu")
dev = next(model.parameters()).device
heads = torch.load(ADP / "heads.pt", map_location="cpu", weights_only=False)
norms = torch.nn.ModuleList([torch.nn.LayerNorm(4096) for _ in POOL])
norms.load_state_dict({k[6:]: v for k, v in heads.items() if k.startswith("norms.")})
norms = norms.to(dev).float()
Wp = heads["plain.weight"].float().to(dev)
bp = heads["plain.bias"].float().to(dev)
Wc = heads["centered.weight"].float().to(dev)
bc = heads["centered.bias"].float().to(dev)
tok = AutoTokenizer.from_pretrained(SNAP)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"
BS = 16
Z_all = np.zeros((N, 32768), dtype=np.float16)
done = set()
for f in CACHE.glob("part_*.npy"):
    try:
        a = int(f.stem.split("_")[1])
        b = int(f.stem.split("_")[2])
        done.add((a, b))
    except (ValueError, IndexError):
        continue
    Z_all[a:b] = np.load(f)
print("resume parts", len(done), flush=True)
for start in range(0, N, BS):
    end = min(start + BS, N)
    if (start, end) in done:
        continue
    t0 = time.time()
    batch_texts = texts[start:end]
    ids = [
        tok(t, add_special_tokens=False, truncation=True, max_length=447)["input_ids"]
        + [tok.eos_token_id]
        for t in batch_texts
    ]
    batch = tok.pad({"input_ids": ids}, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**batch, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
        m = batch["attention_mask"].unsqueeze(-1).float()
        m[:, 0] = 0
        parts = [
            nm((hs[L].float() * m).sum(1) / m.sum(1).clamp(min=1)) for L, nm in zip(POOL, norms)
        ]
        Z = torch.cat(parts, -1)
    Z_all[start:end] = Z.float().cpu().numpy().astype(np.float16)
    tmp = CACHE / f"part_{start}_{end}.tmp"
    with open(tmp, "wb") as fh:
        np.save(fh, Z_all[start:end])
    os.replace(str(tmp), str(CACHE / f"part_{start}_{end}.npy"))
    if start % (BS * 8) == 0:
        print(f"  {end}/{N} {time.time() - t0:.2f}s", flush=True)
np.save(OUT / "llama_f0_features.npy", Z_all)
print("saved features", Z_all.shape, flush=True)

# score per outer fold (plain + centered heads)
D = ROOT / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24"
fold_of = np.full(N, -1, int)
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}
for k in range(5):
    z = np.load(D / (f"outer{k}") / "validation_features.npz", allow_pickle=True)
    fold_of[np.array([id2row[i] for i in z["ids"].tolist()])] = k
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
y = np.array([CLASSES.index(m) for m in train["model"]])
res = {}
Zf = torch.tensor(Z_all.astype(np.float32))
for k in range(5):
    idx = np.where(fold_of == k)[0]
    if len(idx) == 0:
        continue
    zz = Zf[idx].to(dev)
    lp = (zz @ Wp.T + bp).argmax(-1).cpu().numpy()
    res[f"outer{k}"] = {"n": len(idx), "plain_acc": float((lp == y[idx]).mean())}
    print(f"outer{k}: n={len(idx)} plain acc={res[f'outer{k}']['plain_acc']:.4f}", flush=True)
json.dump(res, open(OUT / "llama_f0_fold_scores.json", "w"), indent=2)
print("DONE", flush=True)
