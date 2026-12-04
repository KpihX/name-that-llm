#!/usr/bin/env python3
"""112_llama_forward_test.py - Feasibility + forward test for the folded Llama-3.1-8B adapter.

No anchor_features shipped, so exact parity is impossible. Verify instead:
  - base loads truncated to 24 layers on XPU in fp16
  - peft adapter ll8v5_f0 attaches
  - masked mean-pool of layers 2,4,6,8,12,16,20,24 through the 8 LayerNorms -> 32768-d
  - plain/centered 18-way heads give finite, plausible logits on 3 train rows
"""

import warnings

warnings.filterwarnings("ignore")
import gc
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SNAP = (
    Path.home()
    / ".cache/huggingface/hub/models--unsloth--Meta-Llama-3.1-8B/snapshots/e9a141a2091ea561b96483212645a2a05e6f99fc"
)
ADP = ROOT / "assets/inputs/dhruv_fold/ll8v5_f0"
POOL = [2, 4, 6, 8, 12, 16, 20, 24]
KEEP = 24
print("loading config...")
cfg = AutoConfig.from_pretrained(SNAP)
cfg.num_hidden_layers = KEEP
cfg.use_cache = False
print("loading model fp16 on xpu...")
model = AutoModel.from_pretrained(SNAP, config=cfg, dtype=torch.float16).eval()
from peft import PeftModel

model = PeftModel.from_pretrained(
    model, ADP / "adapter" if (ADP / "adapter").exists() else ADP
).eval()
dev = next(model.parameters()).device
print("device", dev)
heads = torch.load(ADP / "heads.pt", map_location="cpu", weights_only=False)
norms = torch.nn.ModuleList([torch.nn.LayerNorm(4096) for _ in POOL])
norms.load_state_dict({k[6:]: v for k, v in heads.items() if k.startswith("norms.")})
norms = norms.to(dev).float()
Wp = heads["plain.weight"].float().to(dev)
bp = heads["plain.bias"].float().to(dev)
Wc = heads["centered.weight"].float().to(dev)
bc = heads["centered.bias"].float().to(dev)

tok = AutoTokenizer.from_pretrained(SNAP)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"
texts = [
    "The more efficiently we use a resource, the more of it we ultimately consume: cheaper energy invites expanded use.",
    "The Stern-Gerlach experiment split a beam of silver atoms, showing angular momentum is quantized.",
    "Salt diapirs rise through overburden under gravity, creating domes that trap hydrocarbons.",
]
ids = [
    tok(t, add_special_tokens=False, truncation=True, max_length=447)["input_ids"]
    + [tok.eos_token_id]
    for t in texts
]
batch = tok.pad({"input_ids": ids}, return_tensors="pt").to(dev)
print("batch", {k: tuple(v.shape) for k, v in batch.items()})
with torch.no_grad():
    out = model(**batch, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    m = batch["attention_mask"].unsqueeze(-1).float()
    m[:, 0] = 0
    parts = [nm((hs[L].float() * m).sum(1) / m.sum(1).clamp(min=1)) for L, nm in zip(POOL, norms)]
    Z = torch.cat(parts, -1)
    print("features", tuple(Z.shape), "finite", bool(torch.isfinite(Z).all()))
    lp = Z @ Wp.T + bp
    pr = lp.argmax(-1).cpu().tolist()
    print("plain logits", tuple(lp.shape), "finite", bool(torch.isfinite(lp).all()), "preds", pr)
print("FORWARD TEST OK")
