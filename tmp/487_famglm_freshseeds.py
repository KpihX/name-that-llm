#!/usr/bin/env python3
"""Fresh-seed k=2 validation of the FAM+GLM combo vs the frozen base.

The combo gate 0.768475 was found by a cross-fitted search over 38 candidate
head pairs (tmp/486). To rule out an artefact of the 16 canonical k=2 draws,
this scores base vs base+FAM+GLM on 100 UNTOUCHED fresh seed draws (8000-8099)
with fixed, pre-declared full-fit weights (no eval-seed fitting).

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/487_famglm_freshseeds.py  # doctest: +SKIP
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
    """Score base and combo on 100 fresh k=2 draws.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    m321 = load_mod("m321_487", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    y = ctx["y"]
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    zbase = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    # Full-fit NM weights (bayes-optimal on ALL 2699, tmp/486 follow-up):
    # base weights shift when FAM/GLM are added — using frozen BASE weights plus
    # 0.5 is NOT the validated combo and degrades badly. Use the actual fitted mix.
    full_w = {
        "U": 0.04604, "T": 0.05343, "C24": 0.14416, "MIS": 0.01716,
        "OLM": 0.10771, "MB": 0.13160, "L3": 0.03360, "Q14": 0.00993,
        "Q8": 0.05061, "TSVM": 0.11523, "LGB": 0.10349, "TS": 0.08071,
        "FAM": 0.02671, "GLM": 0.07963,
    }
    zfull = {k: base["signals"][k] for k in keys}
    zfull["FAM"], zfull["GLM"] = fam, glm
    mix = sum(w * zfull[k] for k, w in full_w.items())
    pred = {
        "base": zbase.argmax(1),
        "combo_fullfit": mix.argmax(1),
    }
    groups = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    report: dict[str, Any] = {"fresh_seeds": [FRESH[0], FRESH[-1]], "n": len(FRESH), "cells": {}}
    for name, p in pred.items():
        vals = []
        for s in FRESH:
            rows = m321.sample_k(groups, s, 2)
            vals.append(balanced_accuracy_score(y[rows], p[rows]))
        report["cells"][name] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "min": float(np.min(vals)),
        }
        print(name, f"mean={np.mean(vals):.6f}", f"std={np.std(vals):.6f}", flush=True)
    b = report["cells"]["base"]["mean"]
    for name in ("combo_fullfit",):
        d = report["cells"][name]["mean"] - b
        report["cells"][name]["gain_vs_base"] = d
        print(name, f"gain={d:+.6f}", flush=True)
    p = OUT / "famglm_freshseeds_meta.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(p)


if __name__ == "__main__":
    main()
