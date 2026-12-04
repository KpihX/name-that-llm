#!/usr/bin/env python3
"""Pre-declared label-free group centering on the high-correlation family OOFs.

tmp/422 showed inference-only centering did not help the 410 lexical signals
(corr 0.56-0.66). The 419 family priors have HIGHER correlation (0.49-0.81) and
the glm_marginal signal is the strongest guard-passing rule (gain +0.0132), so
they have more correlation to remove. This test applies the same k=100/150
label-free group centering to those matrices and re-gates. All cells pre-declared.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/432_center_highcorr_oof.py  # doctest: +SKIP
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
SOURCES = {
    "fam419": "419_fam_broadcast_novel_only.npy",
    "poe419": "419_fam_poe_a0p5_novel_only.npy",
    "glm060": "glm_marginal_0.60_oof.npy",
    "hgb_l31": "hgb_l31_oof.npy",
}


def load_mod(name: str, alias: str) -> Any:
    """Load a numbered tmp/ helper module.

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
    """Write the result atomically.

    Args:
        obj: result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "center_highcorr_oof_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Center and gate the four high-correlation OOF matrices.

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
    g257 = load_mod("257_pb115_inferred_groups.py", "g257")
    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    groups = {k: g257.infer_groups(list(train["text"].astype(str)), k) for k in KS}
    report: dict[str, Any] = {"ref": cg.REF, "cells": {}}
    for name, fn in SOURCES.items():
        path = OUT / fn
        if not path.exists():
            continue
        mat = np.load(path).astype(float)
        for k in KS:
            centered = mat.copy()
            for rows in groups[k]:
                centered[rows] -= mat[rows].mean(0)
            label = f"{name}_ck{k}"
            g = cg.guarded_accept(centered, label, ctx, base)
            report["cells"][label] = g
            print(label, "corr", round(g["corr"], 4), "gain", round(g["gain"], 6), "pass", g["all_guards_pass"], flush=True)
    report["passing"] = [k for k, v in report["cells"].items() if v["all_guards_pass"]]
    atomic(report)
    print("PASSING", report["passing"])


if __name__ == "__main__":
    main()
