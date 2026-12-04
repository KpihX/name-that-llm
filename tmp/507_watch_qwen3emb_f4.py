#!/usr/bin/env python3
"""Dedicated collector for the last Qwen3Emb-novel fold, then assemble/gate.

The shared `tmp/418` watcher hits its 7 h cap before lotte's fold 4 finishes.
This reuses its proven collect/gate functions for just that arm with a 3 h
window, so the 5-fold OOF, guard and stability are not lost.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/507_watch_qwen3emb_f4.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
MAX_WAIT_S = 3 * 3600
POLL_S = 120


def load_418() -> Any:
    """Load the shared collector module.

    Returns:
        The tmp/418 module.

    Examples::

        >>> m = load_418()  # doctest: +SKIP
    """
    spec = importlib.util.spec_from_file_location("w418", ROOT / "tmp" / "418_watch_remote_oofs.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    """Wait for fold 4, then assemble/gate/stability.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    w = load_418()
    arm = next(a for a in w.ARMS if a["tag"] == "novelpool_qwen3emb")
    t0 = time.time()
    result: dict[str, Any] = {"tag": arm["tag"], "note": "dedicated f4 collector"}
    while time.time() - t0 < MAX_WAIT_S:
        done = w.collect(arm)
        w.log(f"507 poll done={done}")
        if done:
            result = w.gate(arm)
            result["at"] = w.utc()
            break
        time.sleep(POLL_S)
    else:
        result["status"] = "timeout"
    p = OUT / "qwen3emb_f4_collect_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(result, indent=2) + "\n")
    t.replace(p)
    w.log(f"507 FINAL {json.dumps(result)[:300]}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
