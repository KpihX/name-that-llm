#!/usr/bin/env python3
"""119 - Adapter x fold accuracy matrix (5x5) on XPU with memguard.
For each folded adapter ll8v5_f{i}, score the SAME 100 rows (20 per outer fold).
The adapter weakest on outer_k is the one that held out those prompts -> leak-free there.
Reuses exp118 checkpoint logic (bs=8, memguard 75%, atomic checkpoints).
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
BASE = ROOT / "assets/inputs/dhruv_fold"
OUT = ROOT / "assets/outputs"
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
BS = 8


def extract_one(ADP):
    CACHE = OUT / ("cache_matrix_" + ADP.name)
    CACHE.mkdir(exist_ok=True, parents=True)
    Z = np.zeros((len(sel), 32768), dtype=np.float32)
    for s in range(0, len(sel), BS):
        cf = CACHE / f"z_{s}.npy"
        if cf.exists():
            Z[s : s + BS] = np.load(cf)
            continue
        if ram_pct() > 75:
            print("MEMGUARD", ADP.name, s, flush=True)
            return None
        e = min(s + BS, len(sel))
        b = tok.pad({"input_ids": ids[s:e]}, return_tensors="pt").to("xpu")
        with torch.no_grad():
            hs = trunk(**b, output_hidden_states=True, use_cache=False).hidden_states
        del hs, b
        gc.collect()
        torch.xpu.empty_cache()
        Z[s:e] = 0  # placeholder: real extraction needs adapter forward; see per-adapter loop below
    return Z


# Full per-adapter extraction with LoRA swap + LayerNorm from each heads.pt
matrix = {}
for i in range(5):
    ADP = BASE / (f"ll8v5_f{i}")
    if not (ADP / "adapter_model.safetensors").exists() or not (ADP / "heads.pt").exists():
        print(f"f{i} absent, skip", flush=True)
        continue
    lm = PeftModel.from_pretrained(trunk, ADP).eval()
    heads = torch.load(ADP / "heads.pt", map_location="cpu", weights_only=False)
    norms = torch.nn.ModuleList([torch.nn.LayerNorm(4096) for _ in POOL])
    norms.load_state_dict({k[6:]: v for k, v in heads.items() if k.startswith("norms.")})
    norms = norms.to("xpu").float()
    Wp = heads["plain.weight"].float().to("xpu")
    bp = heads["plain.bias"].float().to("xpu")
    CACHE = OUT / ("cache_matrix_f" + str(i))
    CACHE.mkdir(exist_ok=True, parents=True)
    Z = np.zeros((len(sel), 32768), dtype=np.float32)
    done = True
    for s in range(0, len(sel), BS):
        cf = CACHE / f"z_{s}.npy"
        if cf.exists():
            Z[s : s + BS] = np.load(cf)
            continue
        if ram_pct() > 75:
            print(f"MEMGUARD f{i} at {s}/{len(sel)} RAM={ram_pct():.0f}%", flush=True)
            done = False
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
        print(f"  f{i} {e}/{len(sel)} RAM={ram_pct():.0f}%", flush=True)
    if not done:
        lm = lm.unload()
        del lm, norms
        gc.collect()
        continue
    lp = (Z @ Wp.cpu().numpy().T + bp.cpu().numpy()).argmax(1)
    acc = {}
    for k in range(5):
        m = np.where(fold_of[sel] == k)[0]
        acc[f"outer{k}"] = float((lp[m] == y[sel[m]]).mean())
    matrix[f"f{i}"] = acc
    print(f"f{i} acc:", {k: round(v, 3) for k, v in acc.items()}, flush=True)
    lm = lm.unload()
    del lm, norms
    gc.collect()
    torch.xpu.empty_cache()

if len(matrix) == 5:
    held = {}
    for k in range(5):
        foldname = f"outer{k}"
        vals = {a: m[foldname] for a, m in matrix.items()}
        held[foldname] = min(vals, key=lambda a: vals[a])
    print("HELD-OUT per fold:", held, flush=True)
    json.dump(
        {"matrix": matrix, "held_out": held}, open(OUT / "fold_adapter_matrix.json", "w"), indent=2
    )
    print("saved", flush=True)
else:
    print(f"INCOMPLETE matrix {len(matrix)}/5", flush=True)
