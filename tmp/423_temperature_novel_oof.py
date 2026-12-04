#!/usr/bin/env python3
"""Pre-declared temperature sweep on the novel-pool OOFs, gated canonically.

Motivated by the glm_marginal mechanism (entropy-matched temperature changed the
geometry enough to turn a correlated PB-115 delta into a corr 0.21 signal). This
applies a fixed temperature grid to the already-computed 410 OOF logits, re-z-
scores through the canonical guard, and reports corr/F3. Pure decision-layer,
no fitting on eval folds, no retraining.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/423_temperature_novel_oof.py  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import log_softmax

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

TEMPS = (0.25, 0.5, 1.0, 2.0, 4.0)
ARMS = ("no_new_pool", "stage1_only", "plus_newauth")


def atomic(obj: dict[str, Any]) -> None:
    """Write the result atomically.

    Args:
        obj: serialisable result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "temperature_novel_oof_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Sweep temperature over the three 410 OOF arms and gate each cell.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(base["baseline_nm"] - cg.REF) >= 1e-9:
        raise RuntimeError(f"REF drift {base['baseline_nm']}")
    results: dict[str, Any] = {"ref": cg.REF, "cells": {}}
    for arm in ARMS:
        src = OUT / f"410_{arm}_oof.npy"
        if not src.exists():
            continue
        mat = np.load(src).astype(float)
        for temp in TEMPS:
            name = f"t{str(temp).replace('.', 'p')}_{arm}"
            z = log_softmax(mat / temp, axis=1)
            g = cg.guarded_accept(z, name, ctx, base)
            results["cells"][name] = {"T": temp, "guard": g}
            print(name, "corr", round(g["corr"], 4), "gain", round(g["gain"], 6), "pass", g["all_guards_pass"], flush=True)
    results["any_pass"] = any(v["guard"]["all_guards_pass"] for v in results["cells"].values())
    atomic(results)


if __name__ == "__main__":
    main()
