#!/usr/bin/env python3
"""Fresh-seed validation of FAM+GLM+glm9b vs FAM+GLM and frozen base.

The broad OOF scan (tmp/491) found `glm9b_p4_centered_group_oof.npy` adds
+0.010777 to the deployed FAM+GLM pair (cross-fit gate 0.779252) and passes
F1/F2/F3 as a singleton. To rule out selection bias over 70 screened artifacts,
this scores the three mixes on 100 UNTOUCHED k=2 draws (8000-8099) with fixed
full-fit NM weights (no eval-seed fitting).

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/492_triple_freshseeds.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
FRESH = list(range(8000, 8100))


def load_mod(alias: str, filename: str) -> Any:
    """Import a numbered tmp experiment module.

    Args:
        alias: import alias.
        filename: file under ``tmp/``.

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


def main() -> None:
    """Fit full weights once, then score three mixes on fresh seeds.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    m321 = load_mod("m321_492", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    y = ctx["y"]
    keys = sorted(base["signals"])
    signals: dict[str, np.ndarray] = dict(base["signals"])
    signals["FAM"] = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    signals["GLM"] = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    signals["G9"] = cg.normz(np.load(OUT / "glm9b_p4_centered_group_oof.npy"))
    names = list(signals)
    X = np.stack([signals[k] for k in names])
    fixed_idx = {names.index(k): v for k, v in cg.FIX.items() if k in names}
    free = [i for i in range(len(names)) if i not in fixed_idx]

    def build(v: np.ndarray) -> np.ndarray:
        w = np.zeros(len(names))
        for i, vv in fixed_idx.items():
            w[i] = vv
        w[free] = v
        return w / w.sum()

    def loss(v: np.ndarray) -> float:
        return -float(balanced_accuracy_score(y, np.tensordot(build(v), X, axes=1).argmax(1)))

    best: np.ndarray | None = None
    best_val = -1.0
    for seed in range(8):
        r = minimize(loss, np.random.default_rng(seed).random(len(free)),
                     method="Nelder-Mead", options={"maxiter": 120})
        if -r.fun > best_val:
            best_val, best = -r.fun, build(r.x)
    assert best is not None
    w = best
    print(f"full-fit BA={best_val:.6f}", flush=True)
    for k, v in zip(names, w, strict=True):
        print(f"  {k:6s} {v:.5f}", flush=True)

    preds = {
        "base": np.tensordot(np.array([cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05) for k in keys]),
                             np.stack([base["signals"][k] for k in keys]), axes=1).argmax(1),
        "triple": np.tensordot(w, X, axes=1).argmax(1),
    }
    groups = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    report: dict[str, Any] = {"seeds": [FRESH[0], FRESH[-1]], "weights": {k: float(v) for k, v in zip(names, w, strict=True)}, "cells": {}}
    for name, p in preds.items():
        vals = [balanced_accuracy_score(y[m321.sample_k(groups, s, 2)], p[m321.sample_k(groups, s, 2)]) for s in FRESH]
        report["cells"][name] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
        print(name, f"mean={np.mean(vals):.6f} std={np.std(vals):.6f}", flush=True)
    d = report["cells"]["triple"]["mean"] - report["cells"]["base"]["mean"]
    report["cells"]["triple"]["gain_vs_base"] = d
    print(f"triple gain={d:+.6f}", flush=True)
    dest = OUT / "triple_freshseeds_meta.json"
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(dest)


if __name__ == "__main__":
    main()
