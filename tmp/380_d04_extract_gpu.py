#!/usr/bin/env python3
"""380 - Empirical guard for cedricyux/ntl-v33-m6-d04-adapters-public.

Fold adapters + heads published 2026-12-03, previously rejected only on
provenance metadata (no held-out ids / split sha). This script tests the
contamination hypothesis directly: apply fold-k adapter to utkarsh fold-k
rows (same split convention as exp147 TS14B), ship head classifier, assemble
a (2699,18) OOF logit matrix in canonical CLASSES order. The outer0 guard
then decides clean vs contaminated.

Base = public Qwen/Qwen3-14B-Base HF mirror (the published base name
ky8ori/qwen3-14b is not publicly accessible). Geometry matches exactly:
8 blocks x 5120 hidden = 40960-d head input; LoRA r=16 on q/k/v/o_proj.

Run on remote xssh GPU host under /tmp/ntl/d04run/ ONLY.
"""

import json
import os
import warnings

warnings.filterwarnings("ignore")
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from safetensors.torch import load_file as load_safetensors
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path("/tmp/ntl/d04run")
# base24 = 24-layer trimmed view (shards 1-5, layers 0-23 + embed_tokens).
# KEEP=24 and POOL max 23 mean shards 6-8 are never read; only shard 2 is
# required beyond what is already staged. See tmp/387_d04_make_base24.py.
BASE = ROOT / "base24"
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True, parents=True)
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
LABELS = json.load(open(ROOT / "labels.json"))["id_to_label"]
assert len(LABELS) == K and set(LABELS) == set(CLASSES)
PERM = [LABELS.index(c) for c in CLASSES]

train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
y = np.array([CLASSES.index(m) for m in train["model"]])
texts = train["text"].astype(str).tolist()
N = len(texts)
folds = np.load(ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy")
assert folds.shape == (N,)
# Configurable for the geometry probe: two candidate layer-index conventions
# exist for the published head (1-indexed 1,3,...,23 or 2,4,...,24). Both are
# valid hidden_states indices for a 24-layer trunk; the probe decides.
POOL = [int(x) for x in os.environ.get("D04_POOL", "1,3,5,7,11,15,19,23").split(",")]
KEEP = int(os.environ.get("D04_KEEP", "24"))
GEOM = "_".join(str(x) for x in POOL) + f"_k{KEEP}"
PROBE = os.environ.get("D04_PROBE", "") == "1"
# One fold per process avoids GPU memory accumulating across folds (a single
# process OOMs at fold 2 because PeftModel keeps refs to the trunk).
ONLY_FOLD = int(os.environ.get("D04_FOLD", "-1"))
BS = 2 if not PROBE else 2
MAXLEN = 447

# local_files_only: base24 holds all tokenizer/config files on NVMe; without
# this, a missing optional file triggers an HF xet download into the NFS home
# and fails with "Disk quota exceeded".
tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
tok.padding_side = "right"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
ids = [
    tok(t, add_special_tokens=False, truncation=True, max_length=MAXLEN)["input_ids"] for t in texts
]
print(f"tokenized {N} probe={PROBE}", flush=True)

cfg = AutoConfig.from_pretrained(BASE, local_files_only=True)
cfg.num_hidden_layers = KEEP
cfg.use_cache = False
LOG = np.full((N, K), np.nan)

for f in range(5):
    if ONLY_FOLD >= 0 and f != ONLY_FOLD:
        continue
    outf = OUT / f"d04_logits_f{f}_{GEOM}.npy"
    if outf.exists():
        LOG[folds == f] = np.load(outf)
        print(f"fold{f} reuse {outf}", flush=True)
        continue
    adp = ROOT / f"adapter_f{f}"
    adp.mkdir(exist_ok=True, parents=True)
    (adp / "adapter_config.json").write_text((ROOT / f"fold{f}_adapter_config.json").read_text())
    (adp / "adapter_model.safetensors").write_bytes((ROOT / f"fold{f}_adapter_model.safetensors").read_bytes())

    t0 = time.time()
    # The trimmed base24 index omits model.norm.weight / lm_head (never read
    # for output_hidden_states); transformers initialises them to defaults and
    # logs missing-key warnings, which is harmless here.
    # Load on CPU then move to GPU: device_map triggers a 16 GiB caching
    # allocator warmup that OOMs alongside the 16.6 GiB model on a 24 GiB card.
    trunk = AutoModel.from_pretrained(
        BASE, config=cfg, dtype=torch.bfloat16, local_files_only=True,
    ).eval()
    trunk = trunk.to("cuda:0")
    lm = PeftModel.from_pretrained(trunk, str(adp)).eval()
    h = torch.load(ROOT / f"fold{f}_head.pt", map_location="cpu", weights_only=True)
    W = h["classifier.weight"].float().cuda()
    B = h["classifier.bias"].float().cuda()
    norms = torch.nn.ModuleList([torch.nn.LayerNorm(5120) for _ in POOL])
    sd = {}
    for j in range(len(POOL)):
        for kk in ["weight", "bias"]:
            sd[f"{j}.{kk}"] = h[f"norms.{j}.{kk}"].float()
    norms.load_state_dict(sd)
    norms = norms.cuda().float()
    del h, sd
    gc.collect()
    print(
        f"fold{f} loaded {time.time()-t0:.1f}s GPU_free={torch.cuda.mem_get_info()[0]/1e9:.1f}GB",
        flush=True,
    )

    rows = np.where(folds == f)[0]
    if PROBE:
        rows = rows[:8]
    CACHE = OUT / f"cache_d04_f{f}_{GEOM}"
    CACHE.mkdir(exist_ok=True, parents=True)
    Zs = []
    for s in range(0, len(rows), BS):
        cf = CACHE / f"z_{s}.npy"
        if cf.exists():
            Zs.append(np.load(cf))
            continue
        e = min(s + BS, len(rows))
        btoks = [ids[i] for i in rows[s:e]]
        batch = tok.pad({"input_ids": btoks}, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            hs = lm(**batch, output_hidden_states=True, use_cache=False).hidden_states
            m = batch["attention_mask"].unsqueeze(-1).float()
            m[:, 0] = 0
            z = torch.cat(
                [
                    nm((hs[L].float() * m).sum(1) / m.sum(1).clamp(min=1))
                    for L, nm in zip(POOL, norms)
                ],
                -1,
            )
            lg = (z @ W.T + B)[:, PERM].float().cpu().numpy()
        tmp = CACHE / f"z_{s}.tmp"
        with open(tmp, "wb") as fh:
            np.save(fh, lg)
        os.replace(str(tmp), str(cf))
        del hs, batch, z, lg
        gc.collect()
        torch.cuda.empty_cache()
        if (s // BS) % 50 == 49:
            print(f"  fold{f} {e}/{len(rows)} GPU={torch.cuda.mem_get_info()[0]/1e9:.1f}GB", flush=True)
    # Verify every batch cache file exists rather than counting Zs (newly
    # computed batches are written to cache but not appended to Zs).
    n_batches = (len(rows) + BS - 1) // BS
    if not all((CACHE / f"z_{s}.npy").exists() for s in range(0, len(rows), BS)):
        print(f"fold{f} INCOMPLETE - resuming from cache", flush=True)
        continue
    Lfull = np.concatenate(
        [np.load(CACHE / f"z_{s}.npy") for s in range(0, len(rows), BS)], axis=0
    )
    assert Lfull.shape == (len(rows), K), (f, Lfull.shape, len(rows))
    if not PROBE:
        LOG[rows] = Lfull
        tmp = str(outf) + ".tmp"
        with open(tmp, "wb") as fh:
            np.save(fh, Lfull)
        os.replace(tmp, str(outf))
    acc = float((Lfull.argmax(1) == y[rows]).mean())
    print(
        f"fold{f} DONE {Lfull.shape} acc={acc:.4f} elapsed={time.time()-t0:.1f}s "
        f"range=[{Lfull.min():.2f},{Lfull.max():.2f}]",
        flush=True,
    )
    del Lfull, lm, trunk, W, B, norms
    lm = trunk = W = B = norms = None
    gc.collect(); gc.collect()
    torch.cuda.empty_cache()

if ONLY_FOLD < 0 and not PROBE and np.isfinite(LOG).all():
    tmp = str(OUT / "cedricyux_v33_oof.npy") + ".tmp"
    with open(tmp, "wb") as fh:
        np.save(fh, LOG)
    os.replace(tmp, str(OUT / "cedricyux_v33_oof.npy"))
    print("ALL SAVED", flush=True)
else:
    print(f"coverage={np.isfinite(LOG).all()} probe={PROBE}", flush=True)
