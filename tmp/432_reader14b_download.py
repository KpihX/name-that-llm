#!/usr/bin/env python3
"""Download public Qwen3-14B-Base weights to remote scratch (atomic checkpoints).

Usage (on xssh host):
    UV_CACHE_DIR=/tmp/ntl/uvcache /tmp/ntl/venv_distil/bin/python 432_reader14b_download.py
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from huggingface_hub import hf_hub_download

MODEL = os.environ.get("NTL_MODEL", "Qwen/Qwen3-14B-Base")
DEST = Path(os.environ.get("NTL_DEST", "/tmp/ntl/qwen14b"))
FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "model.safetensors.index.json",
] + [f"model-{i:05d}-of-00008.safetensors" for i in range(1, 9)]
DONE = DEST / "download_complete.flag"


def main() -> None:
    """Download each file with retries; write a completion sentinel."""
    DEST.mkdir(parents=True, exist_ok=True)
    if DONE.exists():
        print("already complete", flush=True)
        return
    t0 = time.time()
    for name in FILES:
        target = DEST / name
        if target.exists() and target.stat().st_size > 0:
            print("skip", name, target.stat().st_size, flush=True)
            continue
        for attempt in range(8):
            try:
                p = hf_hub_download(
                    repo_id=MODEL,
                    filename=name,
                    local_dir=str(DEST),
                )
                print("got", name, Path(p).stat().st_size, flush=True)
                break
            except Exception as exc:  # noqa: BLE001
                print(f"retry {attempt} {name}: {type(exc).__name__}: {exc}", flush=True)
                time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError(f"failed download {name}")
    DONE.write_text(f"elapsed={time.time() - t0:.1f}\n")
    print("complete", DONE.read_text().strip(), flush=True)


if __name__ == "__main__":
    main()
