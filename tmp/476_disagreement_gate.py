#!/usr/bin/env python3
"""Pre-declared disagreement gate on the frozen base using the family marginal.

New mechanism: where the base margin is small (uncertain rows), suppress the
dominant signal's boost proportionally, letting the other 11 signals decide.
Label-free at inference; pre-declared threshold grid, full guards + stability.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/476_disagreement_gate.py  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

THRESHOLDS = (0.5, 1.0, 2.0)


def atomic(obj: dict[str, Any]) -> None:
    """Persist the report atomically.

    Args:
        obj: result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "disagreement_gate_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Run the pre-declared disagreement grid.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError("REF drift")
    z = base["base_reference"]
    am = z.argmax(1)
    top = z[np.arange(len(z)), am]
    second = np.max(np.where(np.arange(cg.K)[None, :] == am[:, None], -np.inf, z), axis=1)
    margin = top - second
    report: dict[str, Any] = {"ref": cg.REF, "cells": {}}
    for th in THRESHOLDS:
        suppress = np.clip((th - margin) / th, 0.0, 1.0)
        alt = z.copy()
        alt[np.arange(len(z)), am] -= 0.45 * suppress
        g = cg.guarded_accept(alt, f"disgate_{th}", ctx, base)
        report["cells"][f"th{th}"] = {"guard": g, "suppressed_rows": int((suppress > 0).sum())}
        print(f"th={th} suppressed={int((suppress>0).sum())} corr {g['corr']:.4f} "
              f"gain {g['gain']:+.6f} pass {g['all_guards_pass']}", flush=True)
    report["passing"] = [k for k, v in report["cells"].items() if v["guard"]["all_guards_pass"]]
    atomic(report)


if __name__ == "__main__":
    main()
