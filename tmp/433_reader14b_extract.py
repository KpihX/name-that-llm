#!/usr/bin/env python3
"""Probe Qwen3-14B-Base hidden states to reverse-engineer reader14b Zt features.

Runs on a remote xssh scratch host with the model downloaded to /tmp/ntl/qwen14b.
Computes per-layer pooled vectors for several pooling/normalisation variants on a
subset of official train texts, checkpointing atomically after every batch.

Usage (on xssh host)::

    UV_CACHE_DIR=/tmp/ntl/uvcache /tmp/ntl/venv_distil/bin/python \
        433_reader14b_extract.py 64

Outputs: /tmp/ntl/reader14b/probe_<N>.npz with arrays
`masked_mean_L00`, `raw_mean_L00`, `last_L00`, `norm_masked_mean_L00`, ...
plus `indices` (train row indices) and `tokcounts`.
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
TAG = os.environ.get("NTL_TAG", "base")
FEATS = ROOT / "features.npz"
TRAIN = Path("/tmp/ntl/ownadapter/train.csv")
MAXLEN = 768
BATCH = 2


def pooled(hidden: torch.Tensor, mask: torch.Tensor) -> dict[str, np.ndarray]:
    """Return pooled variants for one layer's (batch, seq, dim) tensor."""
    h = hidden.float()
    m = mask.to(h.dtype)
    counts = m.sum(1, keepdim=True).clamp(min=1)
    masked_mean = (h * m[:, :, None]).sum(1) / counts
    raw_mean = h.mean(1)
    lens = counts.squeeze(1).long()
    last = h[torch.arange(h.shape[0], device=h.device), lens - 1]
    return {
        "masked_mean": masked_mean,
        "raw_mean": raw_mean,
        "last": last,
    }


def main() -> None:
    """Extract per-layer pooled vectors with atomic checkpoints."""
    n_text = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    t0 = time.time()
    train = pd.read_csv(TRAIN)
    texts = train["text"].astype(str).tolist()[:n_text]
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    batch_enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
                    max_length=MAXLEN)
    print("tokens", batch_enc["input_ids"].shape, flush=True)
    ids = batch_enc["input_ids"]
    mask = batch_enc["attention_mask"]
    n_layers = 40
    variants = ["masked_mean", "raw_mean", "last", "norm_masked_mean", "norm_raw_mean"]
    store = {f"{v}_L{l:02d}": [] for v in variants for l in range(n_layers + 1)}
    out = ROOT / f"probe_{TAG}_{n_text}.npz"
    tmp = out.with_suffix(".npz.tmp")

    print("loading model", flush=True)
    model = AutoModel.from_pretrained(
        str(MODEL),
        torch_dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "10GiB", "cpu": "45GiB"},
        low_cpu_mem_usage=True,
        use_kernels=False,
    )
    model.eval()
    print("model loaded", time.time() - t0, flush=True)
    print("device map", model.hf_device_map if hasattr(model, "hf_device_map") else None,
          flush=True)

    counts: list[int] = []
    done = 0
    with torch.no_grad():
        for start in range(0, len(texts), BATCH):
            sl = slice(start, min(start + BATCH, len(texts)))
            b_ids = ids[sl].to(model.device)
            b_mask = mask[sl].to(model.device)
            out_h = model(input_ids=b_ids, attention_mask=b_mask,
                          use_cache=False, output_hidden_states=True)
            hs = out_h.hidden_states
            assert len(hs) == n_layers + 1, len(hs)
            for li, h in enumerate(hs):
                h = h.detach().cpu()
                base = pooled(h, b_mask.detach().cpu())
                for v, arr in base.items():
                    store[f"{v}_L{li:02d}"].append(arr.numpy())
                # LayerNorm/RMSNorm variant, applied per token before pooling.
                hn = model.norm(h.to(model.device)).detach().cpu()
                base_n = pooled(hn, b_mask.detach().cpu())
                store[f"norm_masked_mean_L{li:02d}"].append(base_n["masked_mean"].numpy())
                store[f"norm_raw_mean_L{li:02d}"].append(base_n["raw_mean"].numpy())
            counts.extend(b_mask.sum(1).cpu().tolist())
            done = min(start + BATCH, len(texts))
            if done % 8 == 0 or done == len(texts):
                data = {k: np.asarray(v, dtype=np.float32)
                        for k, v in store.items() if v}
                data["indices"] = np.arange(done)
                data["tokcounts"] = np.asarray(counts)
                with open(tmp, "wb") as fh:
                    np.savez_compressed(fh, **data)
                tmp.replace(out)
                print(f"checkpoint {done}/{len(texts)} elapsed={time.time()-t0:.1f}s",
                      flush=True)
    print("DONE", out, time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
