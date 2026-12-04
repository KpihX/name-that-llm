#!/usr/bin/env python3
"""Compact LR-only PB-115 head + GLM marginal rule, fold-held gate verification.

The published ``glm_marginal_0.60`` signal uses PB-115 ll_18 from a LR+LGB blend
head (2.7 MB deploy blob, too large to embed in a notebook). This script tests
whether an LR-only head (18x115 coefficients, ~16 KB, embeddable) still produces
a guard-passing marginal-rule signal. The ONLY estimator is the LR fitted inside
each prompt-disjoint fold; the marginal rule is deterministic and label-free.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/426_lr_glm_deploy.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

W = 1.5
ENTROPY_REF = 0.5692304418233374
MARG_W = 1.2
MARG_HREF = 0.90
ALPHA = 0.60


def load_mod(name: str, alias: str) -> Any:
    """Load a numbered tmp/ helper module under a stable alias.

    Args:
        name: file name inside ``tmp/``.
        alias: import alias.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('311_glm_marginal_oof.py', 'g')  # doctest: +SKIP
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / name)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def atomic(obj: dict[str, Any]) -> None:
    """Persist the result atomically.

    Args:
        obj: serialisable result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "lr_glm_deploy_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Build LR-only PB115 OOF, apply the marginal rule, gate, export head.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    m249 = load_mod("249_pb115_oof.py", "p249")
    m311 = load_mod("311_glm_marginal_oof.py", "p311")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError("REF drift")
    X = np.asarray(m249.load_features(), dtype=float)
    y = ctx["y"]
    folds = ctx["folds"]
    ll = np.zeros((ctx["N"], cg.K), dtype=float)
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(C=0.025, class_weight="balanced", max_iter=2000)
        lr.fit(sc.transform(X[tr]), y[tr])
        ll[te] = log_softmax(lr.decision_function(sc.transform(X[te])), axis=1)
    z = cg.base_z(ctx)
    mixed = sum(float(w) * z[k] for k, w in cg.BASE_REFERENCE_WEIGHTS.items())
    zl = log_softmax(mixed, axis=1)
    marg = m311.marginal_logodds(ll, list(cg.CLASSES))
    delta = np.zeros_like(ll)
    for f in range(5):
        te = np.where(folds == f)[0]
        d, _ = m311.compute_hybrid_delta(
            zl[te], ll[te], list(cg.CLASSES), W, ENTROPY_REF,
            hybrid_alpha=ALPHA, marg_w=MARG_W, marg_href=MARG_HREF,
            ll_m3_override=marg[te],
        )
        delta[te] = d
    path = OUT / "lr_glm_060_oof.npy"
    tmp = path.with_suffix(".npy.tmp")
    with tmp.open("wb") as fh:
        np.save(fh, delta)
    tmp.replace(path)
    g = cg.guarded_accept(delta, "lr_glm_060", ctx, base)
    report: dict[str, Any] = {
        "ref": cg.REF,
        "head": "LR C=0.025 balanced on 115 PB-115 features, fold-held",
        "rule": "compute_hybrid_delta alpha=0.60 W=1.5 h_ref=0.5692304418233374 marg_w=1.2 marg_href=0.90",
        "guard": g,
        "class_order": list(cg.CLASSES),
    }
    atomic(report)
    print(json.dumps(g, indent=2))


if __name__ == "__main__":
    main()
