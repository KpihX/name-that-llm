#!/usr/bin/env python3
"""Build a 24-layer Qwen3-14B-Base view from the shards already on murene.

The D04 extraction truncates to KEEP=24 layers and reads hidden_states[L] for
L in [1,3,5,7,11,15,19,23] — all <= 23. Shards 1-5 hold layers 0-27 and
embed_tokens, so shards 6-8 (layers 27-39 + final norm + lm_head) are never
read. This rewrites the safetensors index to keep only layers 0-23 and
embed_tokens, and symlinks the 5 needed shards. `model.norm.weight` is left
missing on purpose: from_pretrained logs missing keys but loads fine, and the
final norm is not applied to output_hidden_states.

Run on murene only. Idempotent.

Examples::

    >>> /tmp/ntl/venv/bin/python 387_d04_make_base24.py  # doctest: +SKIP
    BASE24 READY shards=5 keys=...
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

ROOT = Path("/tmp/ntl/d04run")
BASE = ROOT / "base"
BASE24 = ROOT / "base24"
KEEP = 24
NEEDED = [f"model-{i:05d}-of-00008.safetensors" for i in range(1, 6)]


def main() -> None:
    """Assemble the truncated base view and verify every needed shard exists."""
    BASE24.mkdir(exist_ok=True, parents=True)
    idx = json.loads((BASE / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    keep: dict[str, str] = {}
    for k, v in wm.items():
        if v not in NEEDED:
            continue
        m = re.search(r"layers\.(\d+)\.", k)
        if m and int(m.group(1)) >= KEEP:
            continue
        if k.startswith("lm_head.") or k == "model.norm.weight":
            continue
        keep[k] = v
    assert "model.embed_tokens.weight" in keep
    out_idx = {"metadata": idx["metadata"], "weight_map": keep}
    tmp = BASE24 / "model.safetensors.index.json.tmp"
    tmp.write_text(json.dumps(out_idx) + "\n")
    tmp.replace(BASE24 / "model.safetensors.index.json")

    for name in NEEDED:
        src, dst = BASE / name, BASE24 / name
        if not src.exists():
            raise SystemExit(f"MISSING {src}")
        if not dst.exists():
            dst.symlink_to(src)

    for fn in ("config.json", "generation_config.json", "tokenizer.json",
               "tokenizer_config.json", "vocab.json", "merges.txt",
               "special_tokens_map.json"):
        src = BASE / fn
        if src.exists() and not (BASE24 / fn).exists():
            shutil.copy2(src, BASE24 / fn)

    cfg = json.loads((BASE24 / "config.json").read_text())
    cfg["num_hidden_layers"] = KEEP
    c = BASE24 / "config.json.tmp"
    c.write_text(json.dumps(cfg) + "\n")
    c.replace(BASE24 / "config.json")

    print(f"BASE24 READY shards={len(NEEDED)} keys={len(keep)}")


if __name__ == "__main__":
    main()
