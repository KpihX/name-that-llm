#!/usr/bin/env python3
"""Pre-declared reciprocal-rank fusion of the 12 base signals.

The canonical gate sums z-scored logits. Reciprocal-rank fusion (sum over
signals of 1/(k + rank_of_class_within_signal)) is a different, scale-free
combination rule never tested here. Pre-declared k grid {10, 60}; full guards.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/485_rank_fusion.py  # doctest: +SKIP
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
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

KS = (10, 60)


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
    path = OUT / "rank_fusion_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Score reciprocal-rank fusion variants.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    m321 = load_mod("m321_485", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError("REF drift")
    keys = sorted(base["signals"])
    sig = np.stack([base["signals"][k] for k in keys], axis=0)
    groups = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    y = ctx["y"]

    def k2(pred: np.ndarray) -> float:
        return float(np.mean([balanced_accuracy_score(y[m321.sample_k(groups, s, 2)],
                                                       pred[m321.sample_k(groups, s, 2)]) for s in range(16)]))

    report: dict[str, Any] = {"ref": cg.REF, "canonical_k2": k2(base["base_reference"].argmax(1)), "cells": {}}
    for k in KS:
        ranks = np.argsort(np.argsort(-sig, axis=2), axis=2) + 1
        fused = np.sum(1.0 / (k + ranks), axis=0)
        pred = fused.argmax(1)
        g = cg.guarded_accept(fused, f"rrf{k}", ctx, base)
        report["cells"][f"k{k}"] = {"k2_ba": k2(pred), "guard": g}
        print(f"rrf k={k} k2={k2(pred):.6f} corr={g['corr']:.4f} F3={g['gain']:+.6f} pass={g['all_guards_pass']}", flush=True)
    report["elapsed_s"] = round(time.time() - t0, 1)
    atomic(report)


if __name__ == "__main__":
    main()
