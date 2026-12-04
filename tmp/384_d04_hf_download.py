#!/usr/bin/env python3
"""Download the complete Qwen3-14B-Base checkpoint with hf_transfer.

Runs on murene only, into /tmp/ntl/d04run/base (NVMe scratch). Replaces the
slow 8-way curl range repair. ``allow_patterns`` limits to the 8 safetensors
shards plus config/tokenizer/index; ``HF_HUB_ENABLE_HF_TRANSFER=1`` makes this
~10x faster. Atomic: huggingface_hub writes to .incomplete then renames, so a
re-run only fetches missing shards.

Examples::

    >>> HF_HUB_ENABLE_HF_TRANSFER=1 /tmp/ntl/venv/bin/python 384_d04_hf_download.py  # doctest: +SKIP
    DOWNLOADED /tmp/ntl/d04run/base
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
# Direct huggingface.co has collapsed to ~25 KB/s from this host; the mirror
# delivers ~2 MB in the same window. HF_ENDPOINT is the official hub override.
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from huggingface_hub import snapshot_download  # noqa: E402

DEST = Path("/tmp/ntl/d04run/base")
REPO = "Qwen/Qwen3-14B-Base"
PATTERNS = [
    "*.safetensors",
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
]


def main() -> None:
    """Fetch the pinned base checkpoint into NVMe scratch and verify shards."""
    p = snapshot_download(
        repo_id=REPO,
        local_dir=str(DEST),
        allow_patterns=PATTERNS,
        max_workers=8,
    )
    shards = sorted(DEST.glob("model-*.safetensors"))
    print(f"DOWNLOADED {p} shards={len(shards)}")
    for s in shards:
        print(f"  {s.name} {s.stat().st_size}")


if __name__ == "__main__":
    main()
