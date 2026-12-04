#!/usr/bin/env python3
"""Smoke test the v44 embedded-head decision path on 2699 train PB-115 features.

Extracts the v44 deployment cell's embedded envelope, replays the LR head on
train features, and verifies: finite class-ordered ll_18, marginal rule touches
ONLY the two GLM classes, bounded delta finite. This is a mechanism sanity check,
NOT a generalization claim: the leak-free estimate is the fold-held gate in
assets/outputs/lr_glm_deploy_meta.json.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/429_smoke_v44_head.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import log_softmax

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"


def load_mod(name: str, alias: str) -> Any:
    """Load a numbered tmp/ helper module under a stable alias.

    Args:
        name: file name inside ``tmp/``.
        alias: import alias.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('249_pb115_oof.py', 'p249')  # doctest: +SKIP
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / name)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    """Replay the v44 embedded head + marginal rule locally on train features.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import canonical_gate as cg

    nb = json.loads((ROOT / "nbs" / "Name_That_LLM_v44_lr_glm.ipynb").read_text())
    cell = "".join(nb["cells"][37]["source"])
    marker = "_V44_EMBEDDED_HEAD = "
    line = next(x for x in cell.splitlines() if x.startswith(marker))
    embedded = json.loads(json.loads(line[len(marker):]))
    assert embedded["format"] == "lr-glm-deploy-head-v1" and len(embedded["features"]) == 115

    p249 = load_mod("249_pb115_oof.py", "p249")
    m311 = load_mod("311_glm_marginal_oof.py", "p311")
    X = p249.load_features()  # (2699,115) already in the published feature order
    mean = np.asarray(embedded["scaler_mean"])
    scale = np.asarray(embedded["scaler_scale"])
    coef = np.asarray(embedded["coef"])
    inter = np.asarray(embedded["intercept"])
    ll = log_softmax(((X - mean) / scale) @ coef.T + inter, axis=1)
    assert ll.shape == (2699, 18) and np.isfinite(ll).all()
    marg = m311.marginal_logodds(ll, list(cg.CLASSES))
    nz = np.flatnonzero(np.abs(marg).sum(0) > 1e-12)
    expected = sorted([cg.CLASSES.index("glm-5.3"), cg.CLASSES.index("glm-5.3-flash")])
    assert nz.tolist() == expected, f"marginal touched unexpected classes {nz}"
    ctx = cg.context()
    z = cg.base_z(ctx)
    mixed = sum(float(w) * z[k] for k, w in cg.BASE_REFERENCE_WEIGHTS.items())
    zl = log_softmax(mixed, axis=1)
    const = embedded["constants"]
    delta = np.zeros_like(ll)
    for f in range(5):
        te = np.where(ctx["folds"] == f)[0]
        d, _ = m311.compute_hybrid_delta(
            zl[te], ll[te], list(cg.CLASSES), float(const["W"]), float(const["entropy_ref"]),
            hybrid_alpha=float(const["alpha"]), marg_w=float(const["marg_w"]),
            marg_href=float(const["marg_href"]), ll_m3_override=marg[te],
        )
        delta[te] = d
    assert np.isfinite(delta).all()
    report = {
        "status": "PASS",
        "head_format": embedded["format"],
        "head_bytes": len(json.dumps(embedded)),
        "ll_shape": list(ll.shape),
        "marginal_nonzero_classes": [cg.CLASSES[i] for i in nz],
        "delta_finite": True,
        "delta_absmax": float(np.abs(delta).max()),
        "note": "mechanism smoke only; leak-free gate 0.7558867746751478",
    }
    (OUT / "v44_smoke_meta.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
