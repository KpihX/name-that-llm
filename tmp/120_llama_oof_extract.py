#!/usr/bin/env python3
"""120 - Build leak-free folded-Llama OOF features for ALL 2699 rows.

For each outer fold k, use the adapter that exp119 identified as held-out on k
(lowest plain accuracy => never saw those prompts). Extract 8x4096 mean-pooled
hidden states (POOL layers) with bs=8, XPU memguard 75%, atomic checkpoints.
Output: assets/outputs/llama_oof_features_f{k}.npy (n_k, 32768) float32.
Resumable: skips existing z_*.npy checkpoints.
"""

import warnings

warnings.filterwarnings("ignore")
import gc
import json
import os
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
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}
D = ROOT / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24"
fold_of = np.full(len(train), -1, int)
for k in range(5):
    z = np.load(D / (f"outer{k}") / "validation_features.npz", allow_pickle=True)
    fold_of[[id2row[i] for i in z["ids"].tolist()]] = k

meta = json.load(open(OUT / "fold_adapter_matrix.json"))
adapter_of = {
    int(k.replace("outer", "")): ("ll8v5_" + v if not v.startswith("ll8v5_") else v)
    for k, v in meta["held_out"].items()
}
print("adapter per fold:", adapter_of, flush=True)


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
BS = 8
LIM = 75
for k in range(5):
    ADP = BASE / adapter_of[k]
    rows = np.where(fold_of == k)[0]
    outf = OUT / f"llama_oof_features_f{k}.npy"
    if outf.exists():
        print(f"f{k} already done {outf.name}", flush=True)
        continue
    CACHE = OUT / f"cache_oof_f{k}"
    CACHE.mkdir(exist_ok=True, parents=True)
    lm = PeftModel.from_pretrained(trunk, ADP).eval()
    heads = torch.load(ADP / "heads.pt", map_location="cpu", weights_only=False)
    norms = torch.nn.ModuleList([torch.nn.LayerNorm(4096) for _ in POOL])
    norms.load_state_dict({kk[6:]: vv for kk, vv in heads.items() if kk.startswith("norms.")})
    norms = norms.to("xpu").float()
    ids = [
        tok(texts[i], add_special_tokens=False, truncation=True, max_length=256)["input_ids"]
        + [tok.eos_token_id]
        for i in rows
    ]
    Z = np.zeros((len(rows), 32768), dtype=np.float32)
    ok = True
    for s in range(0, len(rows), BS):
        cf = CACHE / f"z_{s}.npy"
        if cf.exists():
            Z[s : s + BS] = np.load(cf)
            continue
        if ram_pct() > LIM:
            print(f"MEMGUARD f{k} {s}/{len(rows)} RAM={ram_pct():.0f}%", flush=True)
            ok = False
            break
        e = min(s + BS, len(rows))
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
        if (s // BS) % 10 == 9:
            print(f"  f{k} {e}/{len(rows)} RAM={ram_pct():.0f}%", flush=True)
    if ok:
        with open(str(outf) + ".tmp", "wb") as fh:
            np.save(fh, Z)
        os.replace(str(outf) + ".tmp", str(outf))
        print(
            f"f{k} SAVED {Z.shape} finite={np.isfinite(Z).all()} adapter={adapter_of[k]}",
            flush=True,
        )
    lm = lm.unload()
    del lm, norms
    gc.collect()
    torch.xpu.empty_cache()
print("DONE", flush=True)
