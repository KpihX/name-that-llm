#!/usr/bin/env python3
"""Pre-declared cross-fitted base-weight fit with k=1 / k=3 objective.

The canonical gate fits the 12 base weights on k=2 prompt-group draws, but the
hidden test has 1-3 passages per prompt. This test re-fits the SAME weights with
a pre-declared k=1 or k=3 objective on 4 folds and evaluates on the 5th under
all three regimes. No eval-fold tuning beyond the declared grid.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/479_k1_weight_fit.py  # doctest: +SKIP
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
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

KS = (1, 2, 3)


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
    path = OUT / "k1_weight_fit_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Fit weights at k in {1,2,3} and score cross-regime.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    m321 = load_mod("m321_479", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError("REF drift")
    keys = sorted(base["signals"])
    signals = np.stack([base["signals"][k] for k in keys], axis=0)
    y = ctx["y"]
    folds = ctx["folds"]
    report: dict[str, Any] = {"ref": cg.REF, "cells": {}}
    for fit_k in KS:
        preds = np.zeros(ctx["N"], dtype=int)
        w = np.array([cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05) for k in keys])
        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]
            groups = m321.k_groups(tr, ctx, fit_k)
            pos = {int(g): i for i, g in enumerate(tr)}

            def neg_ba(x: np.ndarray, tr: np.ndarray = tr, groups: list[np.ndarray] = groups,
                       pos: dict[int, int] = pos, fit_k: int = fit_k) -> float:
                x = np.clip(x, 0.0, 1.0)
                mixed = np.tensordot(x, signals[:, tr, :], axes=(0, 0))
                p = mixed.argmax(1)
                vals = []
                for s in range(8):
                    rows = m321.sample_k(groups, s, fit_k)
                    local = np.array([pos[int(r)] for r in rows])
                    vals.append(balanced_accuracy_score(y[rows], p[local]))
                return -float(np.mean(vals))

            w0 = np.array([cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05) for k in keys])
            res = minimize(neg_ba, w0, method="Nelder-Mead",
                           options={"maxiter": 40, "xatol": 0.02, "fatol": 0.002})
            w = np.clip(res.x, 0.0, 1.0)
            mixed_te = np.tensordot(w, signals[:, te, :], axes=(0, 0))
            preds[te] = mixed_te.argmax(1)
        cell: dict[str, Any] = {"weights": dict(zip(keys, np.round(w, 4).tolist(), strict=True)), "regimes": {}}
        for eval_k in KS:
            groups = [g for f in range(5) for g in m321.k_groups(np.where(folds == f)[0], ctx, eval_k)]
            accs = [balanced_accuracy_score(y[m321.sample_k(groups, s, eval_k)],
                                            preds[m321.sample_k(groups, s, eval_k)]) for s in range(16)]
            cell["regimes"][f"k{eval_k}"] = float(np.mean(accs))
        report["cells"][f"fit_k{fit_k}"] = cell
        print(f"fit_k={fit_k}", {k: round(v, 4) for k, v in cell["regimes"].items()}, flush=True)
    report["elapsed_s"] = round(time.time() - t0, 1)
    atomic(report)


if __name__ == "__main__":
    main()
