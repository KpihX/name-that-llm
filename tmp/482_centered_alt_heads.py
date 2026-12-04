#!/usr/bin/env python3
"""Pre-declared alternative readouts on group-CENTERED PB-115 features.

exp307 compared heads (HGB/ET/SVC/RBF) on RAW PB-115 features; exp383 showed
the famspec orthogonality comes from label-free group CENTERING. This crosses
the two: each alt head fitted on centered features, fold-held, scored on held
official features centered by inferred k=100 groups. Pre-declared head grid.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/482_centered_alt_heads.py  # doctest: +SKIP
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
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

HEADS = ("lr", "lda", "hgb", "rbf")


def load_mod(name: str, alias: str) -> Any:
    """Load a numbered tmp helper module.

    Args:
        name: filename in tmp/.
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
    """Write the report atomically.

    Args:
        obj: result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "centered_alt_heads_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Fit fold-held alt heads on centered features and gate.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    p249 = load_mod("249_pb115_oof.py", "p249")
    m257 = load_mod("257_pb115_inferred_groups.py", "m257")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError("REF drift")
    X = np.asarray(p249.load_features(), dtype=float)
    y = ctx["y"]
    folds = ctx["folds"]
    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    groups = m257.infer_groups(list(train["text"].astype(str)), 100)
    report: dict[str, Any] = {"ref": cg.REF, "cells": {}}
    for head_name in HEADS:
        proba = np.zeros((ctx["N"], cg.K), dtype=float)
        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]
            Xc = X.copy()
            for rows in groups:
                Xc[rows] -= X[rows].mean(0)
            sc = StandardScaler().fit(Xc[tr])
            Xtr = sc.transform(Xc[tr])
            Xte = sc.transform(Xc[te])
            if head_name == "lr":
                model = LogisticRegression(C=0.025, class_weight="balanced", max_iter=2000)
            elif head_name == "lda":
                model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            elif head_name == "hgb":
                model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15)
            else:
                model = SVC(C=1.0, kernel="rbf", gamma="scale", probability=True, random_state=0)
            model.fit(Xtr, y[tr])
            proba[te] = np.clip(model.predict_proba(Xte), 1e-10, 1.0)
        oof = np.log(proba)
        name = f"cent_{head_name}"
        path = OUT / f"482_{name}_oof.npy"
        tmp = path.with_suffix(".npy.tmp")
        with tmp.open("wb") as fh:
            np.save(fh, oof)
        tmp.replace(path)
        g = cg.guarded_accept(oof, name, ctx, base)
        report["cells"][name] = {"guard": g, "argmax": float((oof.argmax(1) == y).mean())}
        print(name, "acc", round(report["cells"][name]["argmax"], 4),
              "corr", round(g["corr"], 4), "gain", round(g["gain"], 6), "pass", g["all_guards_pass"], flush=True)
    report["passing"] = [k for k, v in report["cells"].items() if v["guard"]["all_guards_pass"]]
    atomic(report)


if __name__ == "__main__":
    main()
