#!/usr/bin/env python3
"""Pre-declared exact class-distinct decoder on label-free inferred groups.

The hidden test has 1-3 passages per prompt and no prompt_id. A 2x2/3x3 class-
distinct Hungarian over the frozen base stack is label-free and deployable; §53
found +0.005 on ORACLE k=2 groups, §1361 found k=3 fails strict stability, but
the combination with text-INFERRED groups at k=150 (the deployment regime) on the
current frozen base has never been scored. Pre-declared, no tuning.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/445_classdist_inferred.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

KS = (2, 3)
GROUPS_K = 150
BLOCKS = {
    "canonical": list(range(16)),
    "fresh8000": list(range(8000, 8016)),
    "fresh16000": list(range(16000, 16016)),
}
BAR = 0.765


def load_mod(name: str, alias: str) -> Any:
    """Load a numbered tmp/ helper module.

    Args:
        name: file name inside ``tmp/``.
        alias: import alias.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('321_k3_decoder_sweep.py', 'm321')  # doctest: +SKIP
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / name)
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
    path = OUT / "classdist_inferred_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Score class-distinct decoding on inferred groups at k=2/3.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ctx = cg.context()
    m321 = load_mod("321_k3_decoder_sweep.py", "m321")
    m257 = load_mod("257_pb115_inferred_groups.py", "m257")
    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    base = cg.baseline(ctx)["base_reference"]
    groups = m257.infer_groups(list(train["text"].astype(str)), GROUPS_K)
    report: dict[str, Any] = {"groups_k": GROUPS_K, "cells": {}}
    for k in KS:
        for bname, seeds in BLOCKS.items():
            plain, distinct = [], []
            for sd in seeds:
                rows = m321.sample_k(groups, sd, k)
                pred = base[rows].argmax(1)
                plain.append(balanced_accuracy_score(ctx["y"][rows], pred))
                r, c = linear_sum_assignment(-base[rows])
                adj = pred.copy()
                adj[r] = c
                distinct.append(balanced_accuracy_score(ctx["y"][rows], adj))
            name = f"k{k}_{bname}"
            report["cells"][name] = {
                "plain": float(np.mean(plain)),
                "distinct": float(np.mean(distinct)),
                "delta": float(np.mean(distinct) - np.mean(plain)),
            }
            print(name, "plain", round(np.mean(plain), 4), "distinct", round(np.mean(distinct), 4),
                  "delta", round(report["cells"][name]["delta"], 4), flush=True)
    atomic(report)


if __name__ == "__main__":
    main()
