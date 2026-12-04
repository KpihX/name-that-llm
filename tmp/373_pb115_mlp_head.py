#!/usr/bin/env python3
"""Pre-declared MLP head on the 115 PB-115 likelihood features (fold-held OOF).

The PB-115 feature matrix was modeled by LR+LightGBM (STATE §39), HGB,
ExtraTrees, calibrated LinearSVC, RBF-SVC and family specialists (§45), but
never by a small multilayer perceptron. This script fits ONE fixed MLP
configuration strictly inside each prompt-disjoint utkarsh fold (fit on the
2160 other rows, predict the held fold), producing a (2699, 18) log-prob matrix
in CLASSES order for the canonical k=2 gate and the mandatory F1/F2/F3 guard.

No labels from an evaluated fold are used for fitting; no tuning is performed;
the hyperparameters are declared here before any score is computed.

Examples::

    >>> import tmp.373_pb115_mlp_head as m  # doctest: +SKIP
    >>> m.CONFIG['hidden_layer_sizes']  # doctest: +SKIP
    (128, 64)
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tmp"))
sys.path.insert(0, str(ROOT / "scripts"))

import canonical_gate as cg  # noqa: E402


def load_pb115_features() -> np.ndarray:
    """Load the 115 PB-115 features via the canonical tmp/249 loader.

    Returns:
        Float array of shape ``(2699, 115)`` aligned to official train rows.

    Examples::

        >>> load_pb115_features().shape  # doctest: +SKIP
        (2699, 115)
    """
    path = ROOT / "tmp" / "249_pb115_oof.py"
    spec = importlib.util.spec_from_file_location("pb115_loader", path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load tmp/249_pb115_oof.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_features()


CONFIG = {
    "hidden_layer_sizes": (128, 64),
    "activation": "relu",
    "alpha": 1.0,
    "learning_rate_init": 0.001,
    "max_iter": 300,
    "early_stopping": True,
    "validation_fraction": 0.15,
    "random_state": 42,
}


def build_oof() -> np.ndarray:
    """Fit the declared MLP in each fold and assemble the row-aligned OOF.

    Returns:
        ``(2699, 18)`` log-probability matrix in CLASSES order, one prediction
        per official train row, produced by a model that never saw that row's
        fold.

    Examples::

        >>> a = build_oof()  # doctest: +SKIP
        >>> a.shape
        (2699, 18)
    """
    F = load_pb115_features()
    y = cg.context()["y"]
    folds = cg.context()["folds"]
    out = np.full((len(y), 18), np.nan, dtype=float)
    for f in sorted(np.unique(folds)):
        te = np.where(folds == f)[0]
        tr = np.where(folds != f)[0]
        scaler = StandardScaler().fit(F[tr])
        clf = MLPClassifier(**CONFIG).fit(scaler.transform(F[tr]), y[tr])
        prob = np.clip(clf.predict_proba(scaler.transform(F[te])), 1e-12, 1)
        out[te] = np.log(prob)
        print(f"fold{f} n={len(te)} argmax={(out[te].argmax(1) == y[te]).mean():.6f}", flush=True)
    if not np.isfinite(out).all():
        raise ValueError("non-finite OOF")
    return out


def main() -> None:
    """Write the atomic OOF artifact and print its guard report.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    oof = build_oof()
    dest = ROOT / "assets" / "outputs" / "pb115_mlp_oof.npy"
    tmp = dest.with_suffix(".npy.tmp")
    with tmp.open("wb") as fh:
        np.save(fh, oof)
    tmp.replace(dest)
    print(f"SAVED {dest}", flush=True)
    report = cg.guarded_accept(oof, "pb115_mlp")
    meta = ROOT / "assets" / "outputs" / "pb115_mlp_meta.json"
    mt = meta.with_suffix(".json.tmp")
    mt.write_text(json.dumps({"config": CONFIG, "guard": report}, indent=2) + "\n")
    mt.replace(meta)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
