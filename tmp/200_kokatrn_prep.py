#!/usr/bin/env python3
"""200 - remap kokatrn fold0_trainables.safetensors into 153-prefilter adapter dir format."""

import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

SRC = Path("assets/inputs/kokatrn_probe/fold0_trainables.safetensors")
OUT = Path("assets/inputs/kokatrn_f0")
ADP = OUT / "adapter"
ADP.mkdir(parents=True, exist_ok=True)
POOL = [2, 4, 6, 8, 12, 16, 20, 24]
KEEP = 27
MAXLEN = 447

with safe_open(str(SRC), framework="pt", device="cpu") as f:
    keys = list(f.keys())
    # adapter: strip leading 'adapter.' -> PEFT naming with .default
    adapter = {}
    heads = {}
    for k in keys:
        t = f.get_tensor(k)
        if k.startswith("adapter."):
            adapter[k[len("adapter.") :]] = t
        elif k == "centered_head.weight":
            heads["centered.weight"] = t
        elif k == "centered_head.bias":
            heads["centered.bias"] = t
        elif k == "plain_head.weight":
            heads["plain.weight"] = t
        elif k == "plain_head.bias":
            heads["plain.bias"] = t
        elif k.startswith("norms."):
            heads[k] = t
        else:
            print("UNMAPPED", k)
save_file(adapter, str(ADP / "adapter_model.safetensors"))
save_file(heads, str(OUT / "heads.safetensors"))
cfg = {
    "peft_type": "LORA",
    "task_type": None,
    "inference_mode": True,
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "bias": "none",
    "target_modules": ["k_proj", "o_proj", "v_proj", "down_proj", "q_proj", "gate_proj", "up_proj"],
    "init_lora_weights": True,
    "fan_in_fan_out": False,
    "use_dora": False,
    "use_rslora": False,
    "rank_pattern": {},
    "alpha_pattern": {},
    "base_model_name_or_path": "Qwen/Qwen3-14B-Base",
}
(ADP / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
meta = {
    "labels": None,
    "cfg": {"keep": KEEP, "layers": POOL, "max_len": MAXLEN},
    "source": "kokatrn/ntl-qwen3-14b-stage2-weights fold0",
}
(OUT / "meta.json").write_text(json.dumps(meta, indent=2))
print("adapter tensors", len(adapter), "head tensors", len(heads))
print(OUT)
