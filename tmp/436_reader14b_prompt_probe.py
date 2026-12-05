#!/usr/bin/env python3
"""Test prompt-wrapped tokenisation variants against reader14b Zt blocks.

Loads public Qwen3-14B-Base once on remote scratch and probes two wrapped-input
variants (generic chat template, 'Text: ... Model:' prefix) on 64 official train
texts. Extracts only the candidate grid layers {2,4,6,8,12,16,20,24}.

Usage (on xssh host)::

    NTL_MODEL_DIR=/tmp/ntl/qwen14b /tmp/ntl/venv_distil/bin/python \
        436_reader14b_prompt_probe.py 64
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path("/tmp/ntl/reader14b")
MODEL = Path(os.environ.get("NTL_MODEL_DIR", "/tmp/ntl/qwen14b"))
GRID = [2, 4, 6, 8, 12, 16, 20, 24]
MAXLEN = 768
BATCH = 2


def variants(tok, texts: list[str]) -> dict[str, list[str]]:
    """Return prompt-wrapped text variants."""
    chat = [tok.apply_chat_template(
        [{"role": "user", "content":
          "Analyse the writing style of the passage below and identify which "
          "language model wrote it.\n\n" + t}],
        tokenize=False, add_generation_prompt=True) for t in texts]
    simple = ["Text: " + t + "\nModel:" for t in texts]
    return {"chat": chat, "simple": simple}


def main() -> None:
    """Probe each variant with atomic checkpoints."""
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    t0 = time.time()
    texts = pd.read_csv("/tmp/ntl/ownadapter/train.csv")["text"].astype(str).tolist()[:n]
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    vs = variants(tok, texts)
    model = AutoModel.from_pretrained(
        str(MODEL), torch_dtype=torch.bfloat16, device_map="auto",
        max_memory={0: "10GiB", "cpu": "45GiB"}, low_cpu_mem_usage=True,
        use_kernels=False)
    model.eval()
    z = np.load(ROOT / "features.npz")
    target = z["Zt"][:n].astype(np.float32).reshape(n, 8, 5120)

    for name, lines in vs.items():
        enc = tok(lines, return_tensors="pt", padding=True, truncation=True,
                  max_length=MAXLEN)
        store = {f"{p}_L{l:02d}": [] for p in ("mean", "norm_mean") for l in GRID}
        with torch.no_grad():
            for s in range(0, n, BATCH):
                ids = enc["input_ids"][s:s + BATCH].to(model.device)
                msk = enc["attention_mask"][s:s + BATCH].to(model.device)
                hs = model(input_ids=ids, attention_mask=msk,
                           use_cache=False, output_hidden_states=True).hidden_states
                em = msk.unsqueeze(-1).to(torch.float32)
                cnt = em.sum(1).clamp(min=1)
                for l in GRID:
                    h = hs[l].float().cpu()
                    mean = (h * em.cpu()).sum(1) / cnt.cpu()
                    hn = model.norm(h.to(model.device)).float().cpu()
                    nmean = (hn * em.cpu()).sum(1) / cnt.cpu()
                    store[f"mean_L{l:02d}"].append(mean.numpy())
                    store[f"norm_mean_L{l:02d}"].append(nmean.numpy())
        data = {k: np.asarray(v, dtype=np.float32).reshape(-1, 5120)
                for k, v in store.items()}
        data["target"] = target
        out = ROOT / f"prompt_probe_{name}_{n}.npz"
        tmp = out.with_suffix(".npz.tmp")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **data)
        tmp.replace(out)
        print("saved", out, "elapsed", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
