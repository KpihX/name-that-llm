#!/usr/bin/env python3
"""44_smoke.py -- quick load + encode-speed benchmark for Qwen3-Embedding-4B on XPU."""

import time
import warnings

warnings.filterwarnings("ignore")
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "/home/kpihx/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-4B/snapshots/5cf2132abc99cad020ac570b19d031efec650f2b"
device = (
    "xpu"
    if hasattr(torch, "xpu") and torch.xpu.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print("device:", device, flush=True)

t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
print("tokenizer loaded in %.1fs" % (time.time() - t0), flush=True)
t0 = time.time()
model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, torch_dtype=torch.bfloat16).to(
    device
)
model.eval()
print("model loaded in %.1fs" % (time.time() - t0), flush=True)

INSTR = "Instruct: Identify the language model that generated the text based on its writing style.\nQuery: "
import pandas as pd

_df = pd.read_csv("/home/kpihx/Labs/Pro/Kaggle/name-that-llm/assets/inputs/name-that-llm/train.csv")
texts = _df.text.fillna("").astype(str).tolist()[:16]


def encode(texts, bs):
    out = []
    for i in range(0, len(texts), bs):
        batch = [INSTR + t for t in texts[i : i + bs]]
        enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(
            device
        )
        with torch.no_grad():
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1)
            e = (h * m).sum(1) / m.sum(1).clamp(min=1)
        out.append(e.float().cpu().numpy())
    return out


for bs in (4, 8):
    t0 = time.time()
    res = encode(texts, bs)
    dt = time.time() - t0
    print(
        "bs=%d: %d batches in %.2fs -> %.3fs/batch, %.3fs/row, dim=%d"
        % (bs, len(res), dt, dt / len(res), dt / len(texts), res[0].shape[1]),
        flush=True,
    )
print("SMOKE OK", flush=True)
