#!/usr/bin/env python3
"""Cheap decisive test: label-free group centering applied to existing novel-pool OOFs.

The orthogonality law (STATE 19:31Z) says every large-gain signal used either
label-free group centering or a log-odds marginal rule. The novel-pool TF-IDF
OOFs from tmp/410 have corr 0.56-0.66 and F3 <= +0.002. This script takes those
already-computed (2699,18) matrices, subtracts the mean score of each label-free
text-inferred group (k in a PRE-DECLARED grid {100,150}), and re-gates. No model
is retrained, no label is used in the centering statistic — a pure decision-layer
transform, so the delta is exactly attributable to centering.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/422_center_existing_oof.py  # doctest: +SKIP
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
BASE = ("no_new_pool", "stage1_only", "plus_newauth")


def load_mod(name: str, alias: str) -> Any:
    """Load a numbered tmp/ helper module under a stable alias.

    Args:
        name: file name inside tmp/.
        alias: import alias.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('257_group_center.py', 'g')  # doctest: +SKIP
    """
    path = ROOT / "tmp" / name
    spec = importlib.util.spec_from_file_location(alias, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def atomic(obj: dict[str, Any]) -> None:
    """Write the result atomically.

    Args:
        obj: serialisable result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "center_existing_oof_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Center the three 410 OOF matrices at k=100/150 and gate each variant.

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
    m257_files = sorted(ROOT.glob("tmp/257*.py"))
    if not m257_files:
        raise RuntimeError("tmp/257 group-center module not found")
    m257 = load_mod(m257_files[0].name, "g257")
    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    results: dict[str, Any] = {"ref": cg.REF, "ars": {}}
    for k in KS:
        groups = m257.infer_groups(list(train["text"].astype(str)), k)
        for arm in BASE:
            name = f"{arm}_ck{k}"
            src = OUT / f"410_{arm}_oof.npy"
            if not src.exists():
                continue
            mat = np.load(src).astype(float)
            centered = mat.copy()
            for rows in groups:
                centered[rows] -= mat[rows].mean(0)
            path = OUT / f"422_{name}_oof.npy"
            tmp = path.with_suffix(".npy.tmp")
            with tmp.open("wb") as fh:
                np.save(fh, centered)
            tmp.replace(path)
            g = cg.guarded_accept(centered, name, ctx, base)
            results["ars"][name] = {"guard": g, "groups": len(groups)}
            print(name, "corr", round(g["corr"], 4), "gain", round(g["gain"], 6), "pass", g["all_guards_pass"], flush=True)
    results["verdict"] = {
        "any_pass": any(v["guard"]["all_guards_pass"] for v in results["ars"].values()),
        "best_gain": max((v["guard"]["gain"] for v in results["ars"].values()), default=None),
    }
    atomic(results)


if __name__ == "__main__":
    main()
