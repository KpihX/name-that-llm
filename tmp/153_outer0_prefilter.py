#!/usr/bin/env python3
"""153 - CHEAP outer0 pre-filter for a candidate 14B adapter (539 rows, ~2min GPU).
Usage: python 153_outer0_prefilter.py <adapter_dir> <label_key>
Rejects immediately if outer0 accuracy > 0.75. Prevents wasting 40min on contaminated adapters.
"""

import warnings

warnings.filterwarnings("ignore")
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path("/tmp/ntl")
BASE = ROOT / "Qwen3-14B-Base"
OUT = ROOT / "assets/outputs"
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
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}
adp = Path(sys.argv[1])
z = np.load(
    ROOT
    / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24/outer0/validation_features.npz",
    allow_pickle=True,
)
rows = np.array([id2row[i] for i in z["ids"].tolist()])
m0 = np.zeros(len(train), bool)
m0[rows] = True
texts = train["text"].astype(str).tolist()
meta = json.load(open(adp / "meta.json")) if (adp / "meta.json").exists() else {}
labels = meta.get("labels", CLASSES)
perm = [labels.index(c) for c in CLASSES]
cfgm = meta.get("cfg", {})
KEEP = cfgm.get("keep", 27)
POOL = cfgm.get("layers", [2, 4, 6, 8, 12, 16, 20, 24])
MAXLEN = cfgm.get("max_len", 447)
print(
    f"adapter={adp.name} keep={KEEP} layers={POOL} maxlen={MAXLEN} perm_len={len(perm)}", flush=True
)

tok = AutoTokenizer.from_pretrained(BASE)
tok.padding_side = "right"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
ids = [
    tok(texts[i], add_special_tokens=False, truncation=True, max_length=MAXLEN)["input_ids"]
    for i in rows
]
cfg = AutoConfig.from_pretrained(BASE)
cfg.num_hidden_layers = KEEP
cfg.use_cache = False
trunk = AutoModel.from_pretrained(
    BASE, config=cfg, dtype=torch.bfloat16, device_map={"": "cuda:0"}
).eval()
lm = PeftModel.from_pretrained(trunk, adp / "adapter" if (adp / "adapter").exists() else adp).eval()
h = load_file(adp / "heads.safetensors")
from sklearn.metrics import balanced_accuracy_score

results = {}
for rk in ["centered", "plain"]:
    if f"{rk}.weight" not in h:
        continue
    W = h[f"{rk}.weight"].float().cuda()
    B = h[f"{rk}.bias"].float().cuda()
    norms = torch.nn.ModuleList([torch.nn.LayerNorm(5120) for _ in POOL])
    sd = {}
    for j in range(len(POOL)):
        for k in ["weight", "bias"]:
            sd[f"{j}.{k}"] = h[f"norms.{j}.{k}"].float()
    norms.load_state_dict(sd)
    norms = norms.cuda().float()
    P = []
    for s in range(0, len(ids), 2):
        batch = tok.pad({"input_ids": ids[s : s + 2]}, return_tensors="pt").to("cuda:0")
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
            if rk == "centered":
                z = z - z.mean(1, keepdims=True)
            P.append((z @ W.T + B)[:, perm].float().cpu().numpy())
        del hs, batch, z
        gc.collect()
        torch.cuda.empty_cache()
    L = np.concatenate(P, 0)
    acc = (L.argmax(1) == y[rows]).mean()
    results[rk] = float(acc)
    print(f"{rk}: outer0={acc:.4f} {'PASS' if acc < 0.75 else 'REJECT'}", flush=True)
    del W, B, norms
    gc.collect()
    torch.cuda.empty_cache()
json.dump(
    {"adapter": str(adp), "outer0": results, "ref": 0.4838},
    open(OUT / f"prefilter_{adp.name}.json", "w"),
    indent=2,
)
print("saved", flush=True)
