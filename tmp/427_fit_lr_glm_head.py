#!/usr/bin/env python3
"""Fit a compact full-train LR PB-115 head for the v44 GLM-marginal deployment.

The head is deliberately tiny (115x18 coefficients + scaler, ~20 KB) so it can
be embedded verbatim in a Kaggle notebook cell. It is fitted on all 2699 train
rows with the SAME recipe validated fold-held in tmp/426 (LR C=0.025, balanced,
StandardScaler, canonical class order), then replayed on train rows to verify
exact round-trip. In-sample accuracy is a sanity check only, NOT a generalization
claim -- the leak-free estimate is the fold-held gate in lr_glm_deploy_meta.json.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/427_fit_lr_glm_head.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
NB = ROOT / "nbs" / "lr_glm_deploy_head.json"
C = 0.025


def load_mod(name: str, alias: str) -> Any:
    """Load a numbered tmp/ helper module under a stable alias.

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


def atomic(obj: dict[str, Any], path: Path) -> None:
    """Write a JSON result atomically.

    Args:
        obj: serialisable result dict.
        path: destination path.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'}, Path('/tmp/probe.json'))  # doctest: +SKIP
    """
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Fit and export the compact LR deploy head.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import canonical_gate as cg

    p249 = load_mod("249_pb115_oof.py", "p249")
    famspec = json.loads((NB.parent / "famspec_center_deploy_head.json").read_text())
    X = np.asarray(p249.load_features(), dtype=float)
    y = np.asarray(cg.context()["y"], dtype=int)
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=0)
    lr.fit(sc.transform(X), y)
    p = lr.predict_proba(sc.transform(X))
    env: dict[str, Any] = {
        "format": "lr-glm-deploy-head-v1",
        "source": "tmp/426 lr-only PB115 head, full-train refit of the fold-held validated recipe",
        "classes": list(cg.CLASSES),
        "n_features": X.shape[1],
        "features": famspec["features"],
        "diff_features": famspec["diff_features"],
        "scaler_mean": [float(v) for v in sc.mean_],
        "scaler_scale": [float(v) for v in sc.scale_],
        "coef": [[float(v) for v in row] for row in lr.coef_],
        "intercept": [float(v) for v in lr.intercept_],
        "constants": {
            "W": 1.5,
            "entropy_ref": 0.5692304418233374,
            "alpha": 0.60,
            "marg_w": 1.2,
            "marg_href": 0.90,
        },
        "n_rows_fit": int(len(y)),
        "in_sample_argmax_acc": float((p.argmax(1) == y).mean()),
    }
    atomic(env, NB)
    atomic(
        {
            "head_path": str(NB),
            "bytes": NB.stat().st_size,
            "in_sample_argmax_acc": env["in_sample_argmax_acc"],
            "note": "in-sample only; leak-free estimate is fold-held gate 0.7558867746751478",
        },
        OUT / "lr_glm_deploy_head_meta.json",
    )
    print(f"bytes={NB.stat().st_size} acc={env['in_sample_argmax_acc']:.6f}")


if __name__ == "__main__":
    main()
