#!/usr/bin/env python3
"""Pre-declared fixed-weight sweep: v44 GLM rule + novel-pool 18-way head.

The GLM marginal rule (v44, gate 0.755887) is the only deployable guard-passing
signal. The novel-pool 18-way head raises unseen-prompt BA by ~+0.20 in the
deployment proxy but dilutes the official gate alone (F3 -0.0029). This test
checks whether a SMALL fixed weight of the novel head preserves the gate gain
while adding unseen-prompt generalization. Pre-declared weights, no eval tuning.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/440_glm_novel_weights.py  # doctest: +SKIP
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

WEIGHTS = (0.0, 0.02, 0.05, 0.10, 0.20)


def atomic(obj: dict[str, Any]) -> None:
    """Write the result atomically.

    Args:
        obj: result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "glm_novel_weights_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Sweep fixed weights of the novel head on top of the v44 rule.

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
    glm = cg.normz(np.load(OUT / "lr_glm_060_oof.npy"))
    novel = cg.normz(np.load(OUT / "410_plus_newauth_oof.npy"))
    report: dict[str, Any] = {"ref": cg.REF, "cells": {}}
    for w in WEIGHTS:
        name = f"glm_novel_w{w}"
        arr = glm + w * novel
        g = cg.guarded_accept(arr, name, ctx, base)
        report["cells"][name] = g
        print(f"w={w:.2f} corr {g['corr']:.4f} gate {g['gate']:.6f} gain {g['gain']:+.6f} pass {g['all_guards_pass']}", flush=True)
    report["passing"] = [k for k, v in report["cells"].items() if v["all_guards_pass"]]
    atomic(report)
    print("PASSING", report["passing"])


if __name__ == "__main__":
    main()
