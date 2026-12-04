#!/usr/bin/env python3
"""Pre-declared compact MLP PB-115 head, fold-held, canonical gate.

A 2-layer MLP (115->64->18) has only ~8.6K parameters (~35 KB JSON), small
enough to embed in a Kaggle notebook cell. Three pre-declared hidden sizes
{32,64,128} are fitted strictly inside each prompt-disjoint fold with a fixed
seed and early stopping disabled. This is the first non-LR compact deployable
head for the 115 PB-115 likelihood features.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/433_mlp_head_oof.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

HIDDEN = (32, 64, 128)


def load_mod(name: str, alias: str) -> Any:
    """Load a numbered tmp/ helper module.

    Args:
        name: file name inside ``tmp/``.
        alias: import alias.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('249_pb115_oof.py', 'p')  # doctest: +SKIP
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
    path = OUT / "mlp_head_oof_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Fit fold-held MLP heads at three widths and gate each.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    p249 = load_mod("249_pb115_oof.py", "p249")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError("REF drift")
    X = np.asarray(p249.load_features(), dtype=float)
    y = ctx["y"]
    folds = ctx["folds"]
    report: dict[str, Any] = {"ref": cg.REF, "cells": {}}
    for h in HIDDEN:
        proba = np.zeros((ctx["N"], cg.K), dtype=float)
        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]
            sc = StandardScaler().fit(X[tr])
            mlp = MLPClassifier(
                hidden_layer_sizes=(h,), activation="relu", alpha=1.0,
                max_iter=600, random_state=42, early_stopping=False,
            )
            mlp.fit(sc.transform(X[tr]), y[tr])
            proba[te] = np.clip(mlp.predict_proba(sc.transform(X[te])), 1e-10, 1.0)
        ll = np.log(proba)
        name = f"mlp{h}"
        path = OUT / f"433_{name}_oof.npy"
        tmp = path.with_suffix(".npy.tmp")
        with tmp.open("wb") as fh:
            np.save(fh, ll)
        tmp.replace(path)
        g = cg.guarded_accept(ll, name, ctx, base)
        report["cells"][name] = g
        print(name, "acc", round(float((ll.argmax(1) == y).mean()), 4),
              "outer0", round(g["outer0"], 4), "corr", round(g["corr"], 4),
              "gain", round(g["gain"], 6), "pass", g["all_guards_pass"], flush=True)
    report["passing"] = [k for k, v in report["cells"].items() if v["all_guards_pass"]]
    atomic(report)
    print("PASSING", report["passing"])


if __name__ == "__main__":
    main()
