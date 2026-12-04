#!/usr/bin/env python3
"""Pre-declared bootstrap-bagged base-weight fitting with strict evaluation.

The canonical gate fits 12 base weights by one Nelder-Mead run per fold on 16
k=2 draws. This tests averaging weights over B=3/5 pre-declared independent draw
blocks (different seed families), reducing weight variance without touching the
eval fold. Full guards + strict stability.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/484_bagged_weights.py  # doctest: +SKIP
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

B = (3, 5)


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
    path = OUT / "bagged_weights_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Run the pre-declared bagged-weight grid.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    m321 = load_mod("m321_484", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError("REF drift")
    keys = sorted(base["signals"])
    sig = np.stack([base["signals"][k] for k in keys], axis=0)
    y = ctx["y"]
    folds = ctx["folds"]
    w0 = np.array([cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05) for k in keys])
    report: dict[str, Any] = {"ref": cg.REF, "cells": {}}
    for nbag in B:
        preds = np.zeros(ctx["N"], dtype=int)
        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]
            groups = m321.k_groups(tr, ctx, 2)
            pos = {int(g): i for i, g in enumerate(tr)}
            ws = []
            for b in range(nbag):
                draws = list(range(b * 16, b * 16 + 16))

                def neg(ww: np.ndarray, groups=groups, pos=pos, draws=draws, tr=tr) -> float:
                    ww = np.clip(ww, 0, 1)
                    mixed = np.tensordot(ww, sig[:, tr, :], axes=(0, 0)).argmax(1)
                    vals = []
                    for s in draws:
                        rows = m321.sample_k(groups, s, 2)
                        local = np.array([pos[int(r)] for r in rows])
                        vals.append(balanced_accuracy_score(y[rows], mixed[local]))
                    return -float(np.mean(vals))

                res = minimize(neg, w0, method="Nelder-Mead",
                               options={"maxiter": 40, "xatol": 0.02, "fatol": 0.002})
                ws.append(np.clip(res.x, 0, 1))
            w = np.mean(ws, axis=0)
            preds[te] = np.tensordot(w, sig[:, te, :], axes=(0, 0)).argmax(1)
        mixed = np.tensordot(w, sig, axes=(0, 0))
        g = cg.guarded_accept(mixed, f"bag{nbag}", ctx, base)
        groups = [g2 for f in range(5) for g2 in m321.k_groups(np.where(folds == f)[0], ctx, 2)]
        ba = float(np.mean([balanced_accuracy_score(y[m321.sample_k(groups, s, 2)],
                                                     preds[m321.sample_k(groups, s, 2)]) for s in range(16)]))
        report["cells"][f"b{nbag}"] = {"guard": g, "k2_ba": ba}
        print(f"bag={nbag} k2={ba:.6f} corr={g['corr']:.4f} F3={g['gain']:+.6f} pass={g['all_guards_pass']}", flush=True)
    report["elapsed_s"] = round(time.time() - t0, 1)
    atomic(report)


if __name__ == "__main__":
    main()
