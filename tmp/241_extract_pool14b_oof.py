#!/usr/bin/env python3
"""Extract pool14b centered-readout OOF logits for ALL 2699 official train rows.

FULL prompt-group centering (all 17-18 rows of a prompt), matching pool training.
Arg 1: output path (default assets/outputs/pool14b_oof_logits.npy). Atomic os.replace.
"""

import warnings

warnings.filterwarnings("ignore")
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path("/tmp/ntl")
SD = ROOT / "assets/inputs/pooladapt/pool14b"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("assets/outputs/pool14b_oof_logits.npy")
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
BASE = ROOT / "Qwen3-14B-Base"
POOL = [2, 4, 6, 8, 12, 16, 20, 24]
KEEP = 27
MAXLEN = 256
t0 = time.time()

train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
N = len(train)
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}
y = np.array([CLASSES.index(m) for m in train["model"]])
print(f"train N={N} classes_ok={np.isfinite(y).all()}", flush=True)

tok = AutoTokenizer.from_pretrained(BASE)
tok.padding_side = "right"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
texts = train["text"].astype(str).tolist()


def toks(rows):
    return [
        tok(texts[i], add_special_tokens=False, truncation=True, max_length=MAXLEN)["input_ids"]
        for i in rows
    ]


bnf = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
cfg = AutoConfig.from_pretrained(BASE)
cfg.num_hidden_layers = KEEP
cfg.use_cache = False
model = AutoModelForCausalLM.from_pretrained(
    BASE, config=cfg, quantization_config=bnf, device_map={"": "cuda:0"}, dtype=torch.bfloat16
)
peft_cfg = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type=TaskType.CAUSAL_LM,
)
model = get_peft_model(model, peft_cfg)
sd_adp = load_file(str(SD / "adapter/adapter_model.safetensors"))
sd_adp = {
    k.replace("lora_A.weight", "lora_A.default.weight").replace(
        "lora_B.weight", "lora_B.default.weight"
    ): v
    for k, v in sd_adp.items()
}
missing, unexpected = model.load_state_dict(sd_adp, strict=False)
assert not [k for k in missing if "lora_" in k] and not unexpected, (missing[:3], unexpected[:3])
print("adapter loaded", flush=True)

head = torch.nn.Linear(40960, K).cuda().float()
norms = torch.nn.ModuleList([torch.nn.LayerNorm(5120) for _ in POOL]).cuda().float()
hd = load_file(str(SD / "heads.safetensors"))
head.load_state_dict({"weight": hd["centered.weight"], "bias": hd["centered.bias"]})
for j in range(len(POOL)):
    norms[j].load_state_dict({"weight": hd[f"norms.{j}.weight"], "bias": hd[f"norms.{j}.bias"]})
print("heads loaded", flush=True)


def feats(btoks):
    b = tok.pad({"input_ids": btoks}, return_tensors="pt").to("cuda:0")
    hs = model(**b, output_hidden_states=True, use_cache=False).hidden_states
    m = b["attention_mask"].unsqueeze(-1).float()
    m[:, 0] = 0
    return torch.cat(
        [nm((hs[L].float() * m).sum(1) / m.sum(1).clamp(min=1)) for L, nm in zip(POOL, norms)], -1
    )


model.eval()
head.eval()
norms.eval()
LOG = np.full((N, K), np.nan, dtype=np.float32)
groups = train.groupby("prompt_id", sort=False).indices
for pi, (prompt, loc) in enumerate(groups.items()):
    loc = np.asarray(loc)
    with torch.no_grad():
        zs = [feats(toks(loc[s : s + 6].tolist())) for s in range(0, len(loc), 6)]
        z = torch.cat(zs, 0)
        zc = z - z.mean(0, keepdim=True)  # FULL prompt-group centering
        out = head(zc).float().cpu().numpy()
    LOG[loc] = out
    if (pi + 1) % 30 == 0:
        print(f"groups {pi + 1}/{len(groups)} t={time.time() - t0:.0f}s", flush=True)

assert np.isfinite(LOG).all(), "non-finite logits"
assert LOG.shape == (N, K)
OUT.parent.mkdir(parents=True, exist_ok=True)
tmp = str(OUT) + ".tmp"
np.save(tmp, LOG)
os.replace(tmp, str(OUT))
arg = LOG.argmax(1)
print(
    f"SAVED {OUT} shape={LOG.shape} argmax_train_acc={float((arg == y).mean()):.6f} t={time.time() - t0:.0f}s",
    flush=True,
)
del model, head, norms
torch.cuda.empty_cache()
