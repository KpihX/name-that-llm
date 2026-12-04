#!/usr/bin/env python3
"""201 - remap ALL kokatrn fold trainables into 153-prefilter adapter dirs."""

import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

POOL = [2, 4, 6, 8, 12, 16, 20, 24]
for k in range(5):
    SRC = Path(f"assets/inputs/kokatrn_probe/fold{k}_trainables.safetensors")
    OUT = Path(f"assets/inputs/kokatrn_f{k}")
    ADP = OUT / "adapter"
    ADP.mkdir(parents=True, exist_ok=True)
    with safe_open(str(SRC), framework="pt", device="cpu") as f:
        adapter = {}
        heads = {}
        for key in f.keys():
            t = f.get_tensor(key)
            if key.startswith("adapter."):
                adapter[key[len("adapter.") :]] = t
            elif key == "centered_head.weight":
                heads["centered.weight"] = t
            elif key == "centered_head.bias":
                heads["centered.bias"] = t
            elif key == "plain_head.weight":
                heads["plain.weight"] = t
            elif key == "plain_head.bias":
                heads["plain.bias"] = t
            elif key.startswith("norms."):
                heads[key] = t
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
        "target_modules": [
            "k_proj",
            "o_proj",
            "v_proj",
            "down_proj",
            "q_proj",
            "gate_proj",
            "up_proj",
        ],
        "init_lora_weights": True,
        "fan_in_fan_out": False,
        "use_dora": False,
        "use_rslora": False,
        "rank_pattern": {},
        "alpha_pattern": {},
        "base_model_name_or_path": "Qwen/Qwen3-14B-Base",
    }
    (ADP / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    (OUT / "meta.json").write_text(
        json.dumps(
            {"cfg": {"keep": 27, "layers": POOL, "max_len": 447}, "source": f"kokatrn fold{k}"},
            indent=2,
        )
    )
    print(f"fold{k}: {len(adapter)} adapter, {len(heads)} head tensors")
