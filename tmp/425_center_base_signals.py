#!/usr/bin/env python3
"""Pre-declared label-free group centering applied to each of the 12 base signals.

The famspec/pb115_center gains came from centering features BEFORE a fitted head.
The 12 base signals are already fold-held (2699,18) logit matrices in the
canonical baseline; applying the same label-free k-group centering to each
creates an orthogonal VARIANT of an existing strong signal at zero training
cost. This script pre-declares k in {100,150} and all 12 signals, writes each
centered variant atomically, and gates it with the untouched canonical protocol.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/425_center_base_signals.py  # doctest: +SKIP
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

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

KS = (100, 150)


def load_mod(name: str, alias: str) -> Any:
    """Load a numbered tmp/ helper module under a stable alias.

    Args:
        name: file name inside ``tmp/``.
        alias: import alias.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('257_pb115_inferred_groups.py', 'g')  # doctest: +SKIP
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / name)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def atomic(obj: dict[str, Any]) -> None:
    """Persist the report atomically.

    Args:
        obj: serialisable result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "center_base_signals_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Center each of the 12 canonical base signals at k=100/150 and gate it.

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
    mod257 = load_mod("257_pb115_inferred_groups.py", "g257")
    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    groups = {k: mod257.infer_groups(list(train["text"].astype(str)), k) for k in KS}

    report: dict[str, Any] = {"ref": cg.REF, "signals": sorted(base["signals"]), "cells": {}}
    for key, raw in base["signals"].items():
        mat = np.asarray(raw, dtype=float)
        for k in KS:
            centered = mat.copy()
            for rows in groups[k]:
                centered[rows] -= mat[rows].mean(0)
            name = f"c{key}_k{k}"
            g = cg.guarded_accept(centered, name, ctx, base)
            report["cells"][name] = {"guard": g}
            print(name, "corr", round(g["corr"], 4), "gain", round(g["gain"], 6), "pass", g["all_guards_pass"], flush=True)
            path = OUT / f"425_{name}_oof.npy"
            tmp = path.with_suffix(".npy.tmp")
            with tmp.open("wb") as fh:
                np.save(fh, centered)
            tmp.replace(path)
    report["passing"] = [k for k, v in report["cells"].items() if v["guard"]["all_guards_pass"]]
    report["positive_gain"] = [k for k, v in report["cells"].items() if v["guard"]["gain"] > 0]
    atomic(report)
    print("PASSING", report["passing"], "POSITIVE", report["positive_gain"])


if __name__ == "__main__":
    main()
