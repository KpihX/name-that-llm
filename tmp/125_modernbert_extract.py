#!/usr/bin/env python3
"""125 - Extract ModernBERT 18-class sequence-classifier logits on all 2699 train rows.
XPU, fp32 (config dtype bf16 emulated too slow on Arc), bs=8, memguard 75%, atomic checkpoints.
The encoder was fit on external data (probe_ids 0/300 overlap with official train); we verify
contamination by measuring accuracy on the 2699 rows: ~1.0 => contaminated, ~0.5-0.6 => usable.
"""

import warnings

warnings.filterwarnings("ignore")
import gc
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
MD = ROOT / "assets/inputs/deberta_oof/modernbert/modernbert"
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
texts = train["text"].astype(str).tolist()


def ram_pct():
    tot = avail = 0
    for line in open("/proc/meminfo"):
        if line.startswith("MemTotal:"):
            tot = int(line.split()[1])
        if line.startswith("MemAvailable:"):
            avail = int(line.split()[1])
    return 100 * (1 - avail / tot)


cfg = AutoConfig.from_pretrained(MD)
print("id2label", cfg.id2label, flush=True)
model = (
    AutoModelForSequenceClassification.from_pretrained(MD, config=cfg, dtype=torch.float32)
    .to("xpu")
    .eval()
)
tok = AutoTokenizer.from_pretrained(MD)
tok.padding_side = "right"
print(f"model loaded RAM={ram_pct():.0f}%", flush=True)

ids = [
    tok(t, add_special_tokens=False, truncation=True, max_length=512)["input_ids"] for t in texts
]
CACHE = OUT / "cache_modernbert"
CACHE.mkdir(exist_ok=True, parents=True)
BS = 8
LOG = np.zeros((len(texts), 18), dtype=np.float32)
for s in range(0, len(texts), BS):
    cf = CACHE / f"z_{s}.npy"
    if cf.exists():
        LOG[s : s + BS] = np.load(cf)
        continue
    if ram_pct() > 75:
        print(f"MEMGUARD {s}/{len(texts)} RAM={ram_pct():.0f}%", flush=True)
        break
    e = min(s + BS, len(texts))
    b = tok.pad({"input_ids": ids[s:e]}, return_tensors="pt").to("xpu")
    with torch.no_grad():
        z = model(**b).logits.float().cpu().numpy()
    LOG[s:e] = z
    tmp = CACHE / f"z_{s}.tmp"
    with open(tmp, "wb") as fh:
        np.save(fh, z)
    os.replace(str(tmp), str(cf))
    del b, z
    gc.collect()
    torch.xpu.empty_cache()
    if (s // BS) % 20 == 19:
        print(f"  {e}/{len(texts)} RAM={ram_pct():.0f}%", flush=True)

nck = len(list(CACHE.glob("z_*.npy")))
need = (len(texts) + BS - 1) // BS
print(f"ckpt {nck}/{need}", flush=True)
if nck < need:
    print("INCOMPLETE", flush=True)
    raise SystemExit(0)
np.save(OUT / "modernbert_oof_logits.npy", LOG)
acc = float((LOG.argmax(1) == y).mean())
print(f"SAVED modernbert_oof_logits.npy {LOG.shape} acc_on_train={acc:.4f}", flush=True)
json.dump(
    {"acc_on_train": acc, "ckpt": nck, "source": "nuridudak/ntl-two-stage-encoders"},
    open(OUT / "modernbert_extract_meta.json", "w"),
    indent=2,
)
