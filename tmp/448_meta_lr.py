#!/usr/bin/env python3
"""Pre-declared fold-held 18-way meta-head on the 12 base signals' 216 logits.

The canonical gate combines 12 z-scored base signals with fixed or Nelder-Mead
weights (18 decisions). A learned LogisticRegression on all 216 logits (12x18)
has never been tested. It is fitted strictly inside each prompt-disjoint fold;
pre-declared C grid {0.01,0.1,1.0}, class_weight balanced, canonical class order.
Full canonical guard + strict stability.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/448_meta_lr.py  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

CS = (0.01, 0.1, 1.0)


def atomic(obj: dict[str, Any]) -> None:
    """Write the result atomically.

    Args:
        obj: result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "meta_lr_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Fit fold-held meta-heads and gate each.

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
    sig = np.concatenate([base["signals"][k] for k in sorted(base["signals"])], axis=1)
    y = ctx["y"]
    folds = ctx["folds"]
    report: dict[str, Any] = {"ref": cg.REF, "cells": {}}
    for c in CS:
        proba = np.zeros((ctx["N"], cg.K), dtype=float)
        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]
            lr = LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=42)
            lr.fit(sig[tr], y[tr])
            proba[te] = lr.predict_proba(sig[te])
        oof = np.log(np.clip(proba, 1e-12, 1.0))
        name = f"meta_lr_c{c}"
        path = OUT / f"448_{name}_oof.npy"
        tmp = path.with_suffix(".npy.tmp")
        with tmp.open("wb") as fh:
            np.save(fh, oof)
        tmp.replace(path)
        g = cg.guarded_accept(oof, name, ctx, base)
        report["cells"][name] = {
            "guard": g,
            "argmax_acc": float((oof.argmax(1) == y).mean()),
        }
        print(name, "acc", round(report["cells"][name]["argmax_acc"], 4),
              "corr", round(g["corr"], 4), "gain", round(g["gain"], 6), "pass", g["all_guards_pass"], flush=True)
    report["passing"] = [k for k, v in report["cells"].items() if v["guard"]["all_guards_pass"]]
    atomic(report)
    print("PASSING", report["passing"])


if __name__ == "__main__":
    main()
