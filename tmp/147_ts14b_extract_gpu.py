#!/usr/bin/env python3
"""147 - Extract folded Qwen3-14B two-stage adapter logits on GPU (brochet, RTX 3090 24GB).
Per fold f: load base truncated to keep=27 layers, apply adapter ts14b_f{f} (held out on f),
mean-pool layers [2,4,6,8,12,16,20,24] -> 8x5120=40960, LayerNorm from heads, centered readout.
Atomic checkpoints. Then external script applies guarded_accept (outer0/corr/gain).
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
import torch
from peft import PeftModel
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path("/tmp/ntl")
OUT = ROOT / "assets/outputs"
BASE = ROOT / "Qwen3-14B-Base"
ADPDIR = ROOT / "assets/inputs/ts14b"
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
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
y = np.array([CLASSES.index(m) for m in train["model"]])
texts = train["text"].astype(str).tolist()
N = len(texts)
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}
folds = np.load(ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy")
POOL = [2, 4, 6, 8, 12, 16, 20, 24]
KEEP = 27

tok = AutoTokenizer.from_pretrained(BASE)
tok.padding_side = "right"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
ids = [
    tok(t, add_special_tokens=False, truncation=True, max_length=447)["input_ids"] for t in texts
]


def _ram():
    tot = av = 0
    for l in open("/proc/meminfo"):
        if l.startswith("MemTotal:"):
            tot = int(l.split()[1])
        if l.startswith("MemAvailable:"):
            av = int(l.split()[1])
    return 100 * (1 - av / tot) if tot else 0


print(f"tokenized {N} RAM={_ram():.0f}%", flush=True)

cfg = AutoConfig.from_pretrained(BASE)
cfg.num_hidden_layers = KEEP
cfg.use_cache = False
LOG = np.full((N, K), np.nan)
BS = 2
for f in range(5):
    outf = OUT / f"ts14b_oof_logits_f{f}.npy"
    if outf.exists():
        LOG[folds == f] = np.load(outf)
        print(f"fold{f} reuse", flush=True)
        continue
    CACHE = OUT / f"cache_ts14b_f{f}"
    CACHE.mkdir(exist_ok=True, parents=True)
    adp = ADPDIR / f"ts14b_f{f}"
    meta = json.load(open(adp / "meta.json"))
    perm = [meta["labels"].index(c) for c in CLASSES]
    trunk = AutoModel.from_pretrained(
        BASE, config=cfg, dtype=torch.bfloat16, device_map={"": "cuda:0"}
    ).eval()
    lm = PeftModel.from_pretrained(trunk, adp / "adapter").eval()
    from safetensors.torch import load_file

    h = load_file(adp / "heads.safetensors")
    W = h["centered.weight"].float().cuda()
    BIAS = h["centered.bias"].float().cuda()
    norms = torch.nn.ModuleList([torch.nn.LayerNorm(5120) for _ in POOL])
    sd = {}
    for j in range(len(POOL)):
        for k in ["weight", "bias"]:
            sd[f"{j}.{k}"] = h[f"norms.{j}.{k}"].float()
    norms.load_state_dict(sd)
    norms = norms.cuda().float()
    print(f"fold{f} model loaded GPU_free={torch.cuda.mem_get_info()[0] / 1e9:.1f}GB", flush=True)
    rows = np.where(folds == f)[0]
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
            zc = z - z.mean(1, keepdims=True)
            lg = (zc @ W.T + BIAS)[:, perm].float().cpu().numpy()
        tmp = CACHE / f"z_{s}.tmp"
        with open(tmp, "wb") as fh:
            np.save(fh, lg)
        os.replace(str(tmp), str(cf))
        del hs, batch, z, zc, lg
        gc.collect()
        torch.cuda.empty_cache()
        if (s // BS) % 20 == 19:
            print(
                f"  fold{f} {e}/{len(rows)} GPU={torch.cuda.mem_get_info()[0] / 1e9:.1f}GB",
                flush=True,
            )
    nck = len(list(CACHE.glob("z_*.npy")))
    need = (len(rows) + BS - 1) // BS
    if nck < need:
        print(f"fold{f} INCOMPLETE {nck}/{need} - will resume", flush=True)
    else:
        Lfull = np.concatenate(
            [np.load(CACHE / f"z_{s}.npy") for s in range(0, len(rows), BS)], axis=0
        )
        LOG[rows] = Lfull
        with open(str(outf) + ".tmp", "wb") as fh:
            np.save(fh, Lfull)
        os.replace(str(outf) + ".tmp", str(outf))
        print(f"fold{f} SAVED {Lfull.shape}", flush=True)
    del lm, trunk, W, BIAS, norms
    gc.collect()
    torch.cuda.empty_cache()

print(f"coverage={np.isfinite(LOG).all()}", flush=True)
if np.isfinite(LOG).all():
    np.save(OUT / "ts14b_oof_logits.npy", LOG)
    print("ALL SAVED", flush=True)
