#!/usr/bin/env python3
"""118 - Resume folded Llama extraction on XPU: explicit cache clear + memory guard.
Resumes from cache_llama_f0_xpu/z_*.npy (16/100 done). Stops cleanly at 75% RAM.
20 rows per outer fold -> identify which fold ll8v5_f0 held out (leak-free signal).
"""

import warnings

warnings.filterwarnings("ignore")
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import peft.import_utils as pi
import torch
from peft import PeftModel
from transformers import AutoConfig, AutoModel, AutoTokenizer

pi.is_torchao_available = lambda *a, **k: False

ROOT = Path(__file__).resolve().parents[1]
SNAP = (
    Path.home()
    / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B/snapshots/e9a141a2091ea561b96483212645a2a05e6f99fc"
)
ADP = ROOT / "assets/inputs/dhruv_fold/ll8v5_f0"
OUT = ROOT / "assets/outputs"
CACHE = OUT / "cache_llama_f0_xpu"
CACHE.mkdir(exist_ok=True, parents=True)
POOL = [2, 4, 6, 8, 12, 16, 20, 24]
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
rng = np.random.default_rng(42)
sel = []
for k in range(5):
    idx = np.where(fold_of == k)[0]
    sel.extend(rng.choice(idx, size=20, replace=False).tolist())
sel = np.array(sel)
print("selected", len(sel), flush=True)


def ram_pct():
    tot = avail = 0
    for line in open("/proc/meminfo"):
        if line.startswith("MemTotal:"):
            tot = int(line.split()[1])
        if line.startswith("MemAvailable:"):
            avail = int(line.split()[1])
    return 100 * (1 - avail / tot)


cfg = AutoConfig.from_pretrained(SNAP)
cfg.num_hidden_layers = 24
cfg.use_cache = False
trunk = AutoModel.from_pretrained(SNAP, config=cfg, dtype=torch.float16).to("xpu").eval()
lm = PeftModel.from_pretrained(trunk, ADP).eval()
heads = torch.load(ADP / "heads.pt", map_location="cpu", weights_only=False)
norms = torch.nn.ModuleList([torch.nn.LayerNorm(4096) for _ in POOL])
norms.load_state_dict({k[6:]: v for k, v in heads.items() if k.startswith("norms.")})
norms = norms.to("xpu").float()
Wp = heads["plain.weight"].float().to("xpu")
bp = heads["plain.bias"].float().to("xpu")
print(f"model on xpu RAM={ram_pct():.0f}%", flush=True)
tok = AutoTokenizer.from_pretrained(SNAP)
tok.padding_side = "right"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
texts = train["text"].astype(str).tolist()
ids = [
    tok(texts[i], add_special_tokens=False, truncation=True, max_length=256)["input_ids"]
    + [tok.eos_token_id]
    for i in sel
]

Z = np.zeros((len(sel), 32768), dtype=np.float32)
BS = 8
for s in range(0, len(sel), BS):
    cf = CACHE / f"z_{s}.npy"
    if cf.exists():
        Z[s : s + BS] = np.load(cf)
        continue
    if ram_pct() > 75:
        print(f"MEMGUARD stop {s}/{len(sel)} RAM={ram_pct():.0f}% (resume)", flush=True)
        break
    e = min(s + BS, len(sel))
    b = tok.pad({"input_ids": ids[s:e]}, return_tensors="pt").to("xpu")
    with torch.no_grad():
        hs = lm(**b, output_hidden_states=True, use_cache=False).hidden_states
        m = b["attention_mask"].unsqueeze(-1).float()
        m[:, 0] = 0
        z = (
            torch.cat(
                [
                    nm((hs[L].float() * m).sum(1) / m.sum(1).clamp(min=1))
                    for L, nm in zip(POOL, norms)
                ],
                -1,
            )
            .cpu()
            .numpy()
        )
    Z[s:e] = z
    tmp = CACHE / f"z_{s}.tmp"
    with open(tmp, "wb") as fh:
        np.save(fh, z)
    os.replace(str(tmp), str(cf))
    del hs, b, z
    gc.collect()
    torch.xpu.empty_cache()
    print(f"  {e}/{len(sel)} RAM={ram_pct():.0f}%", flush=True)

nck = len(list(CACHE.glob("z_*.npy")))
need = (len(sel) + BS - 1) // BS
print(f"checkpoints={nck}/{need} RAM={ram_pct():.0f}%", flush=True)
if nck < need:
    print("INCOMPLETE - resume needed", flush=True)
    raise SystemExit(0)
print(f"features {Z.shape} finite={np.isfinite(Z).all()}", flush=True)
lp = (Z @ Wp.cpu().numpy().T + bp.cpu().numpy()).argmax(1)
res = {}
for k in range(5):
    m = np.where(fold_of[sel] == k)[0]
    res[f"outer{k}"] = {"n": len(m), "plain_acc": float((lp[m] == y[sel[m]]).mean())}
    print(f"outer{k}: plain acc={res[f'outer{k}']['plain_acc']:.4f}", flush=True)
held = min(res, key=lambda k: res[k]["plain_acc"])
print(f"LIKELY HELD-OUT: {held} acc={res[held]['plain_acc']:.4f}", flush=True)
json.dump(
    {"results": res, "held_out_likely": held},
    open(OUT / "llama_f0_bounded_cpu.json", "w"),
    indent=2,
)
print("saved", flush=True)
