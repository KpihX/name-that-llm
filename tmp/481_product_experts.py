#!/usr/bin/env python3
"""Pre-declared product-of-experts combo of the 12 base signals.

The canonical gate combines 12 z-scored signals by a weighted SUM. A
product-of-experts (weighted geometric mean of each signal's softmax
probabilities, i.e. weighted sum of LOG-probs) has never been tested on the
frozen base. Pre-declared temperature grid; compare k=2 BA to canonical.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/481_product_experts.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import log_softmax
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

TEMPS = (0.5, 1.0, 2.0)


def load_mod(alias: str, filename: str) -> Any:
    """Import a numbered tmp experiment module.

    Args:
        alias: stable alias.
        filename: file name under ``tmp/``.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('m321', '321_k3_decoder_sweep.py')  # doctest: +SKIP
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def atomic(obj: dict[str, Any]) -> None:
    """Persist the report atomically.

    Args:
        obj: result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "product_experts_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Score product-of-experts variants against canonical base.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    m321 = load_mod("m321_481", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError("REF drift")
    zbase = base["base_reference"]
    groups = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    canonical = zbase.argmax(1)

    def k2_ba(pred: np.ndarray) -> float:
        """Mean k=2 BA over 16 canonical seeds."""
        vals = []
        for s in range(16):
            rows = m321.sample_k(groups, s, 2)
            vals.append(balanced_accuracy_score(ctx["y"][rows], pred[rows]))
        return float(np.mean(vals))

    canon_ba = k2_ba(canonical)
    report: dict[str, Any] = {"ref": cg.REF, "canonical_k2": canon_ba, "cells": {}}
    for temp in TEMPS:
        keys = sorted(base["signals"])
        mixed = np.zeros((ctx["N"], cg.K), dtype=float)
        for k in keys:
            mixed += float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * log_softmax(base["signals"][k] * temp, axis=1)
        pred = mixed.argmax(1)
        g = cg.guarded_accept(mixed, f"poe_t{temp}", ctx, base)
        report["cells"][f"t{temp}"] = {"k2_ba": k2_ba(pred), "guard": g}
        print(f"temp={temp} k2={k2_ba(pred):.6f} corr={g['corr']:.4f} F3={g['gain']:+.6f} pass={g['all_guards_pass']}", flush=True)
    report["elapsed_s"] = round(time.time() - t0, 1)
    atomic(report)


if __name__ == "__main__":
    main()
