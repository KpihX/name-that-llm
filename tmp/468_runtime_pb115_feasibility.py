#!/usr/bin/env python3
"""Feasibility check: runtime full-train LR+LGB PB-115 head for v46 deployment.

exp464's family-marginal gate 0.7585 used the exp249 LR+LGB blend head (2.7 MB
serialized, too big to embed). A Kaggle notebook CAN refit this head at runtime
on the attached train PB-115 features, avoiding serialization. This verifies
the recipe trains in reasonable time and produces finite probabilities.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/468_runtime_pb115_feasibility.py  # doctest: +SKIP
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
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"


def atomic(obj: dict[str, Any]) -> None:
    """Persist the report atomically.

    Args:
        obj: result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "runtime_pb115_feasibility_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Fit the full-train LR+LGB blend and report timing + sanity.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    spec = importlib.util.spec_from_file_location("p249", ROOT / "tmp" / "249_pb115_oof.py")
    assert spec and spec.loader
    p249 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p249)
    sys.path.insert(0, str(ROOT / "scripts"))
    import canonical_gate as cg

    X = np.asarray(p249.load_features(), dtype=float)
    ctx = cg.context()
    y = ctx["y"]
    t0 = time.time()
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=0.025, class_weight="balanced", max_iter=2000)
    lr.fit(sc.transform(X), y)
    p_lr = lr.predict_proba(sc.transform(X))
    lgb_probs = []
    for seed in (42, 1042, 2042):
        model = LGBMClassifier(
            objective="multiclass", num_class=18, n_estimators=220, learning_rate=0.03,
            num_leaves=15, min_child_samples=25, subsample=0.8, colsample_bytree=0.7,
            reg_alpha=1.0, reg_lambda=5.0, random_state=seed, verbose=-1, n_jobs=4,
        )
        model.fit(X, y)
        lgb_probs.append(model.predict_proba(X))
    elapsed = time.time() - t0
    p = 0.55 * p_lr + 0.45 * np.mean(lgb_probs, axis=0)
    report: dict[str, Any] = {
        "status": "PASS",
        "rows": int(len(y)),
        "features": int(X.shape[1]),
        "fit_seconds": round(elapsed, 1),
        "in_sample_ba": float(balanced_accuracy_score(y, p.argmax(1))),
        "finite": bool(np.isfinite(p).all() and np.allclose(p.sum(1), 1.0, atol=1e-6)),
        "note": "in-sample value only; leak-free gate is exp464/466 OOF",
    }
    atomic(report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
