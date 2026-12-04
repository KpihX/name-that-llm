#!/usr/bin/env python3
"""Deployment-equivalent OOF combining v43 famspec + generalized family marginal.

exp464 showed a generalized family-marginal rule (6 families vs non-family
log-odds on PB-115 ll_18) passes F1/F2/F3; with the orthogonal famspec head it
reaches gate 0.7585 (corr 0.158). This script writes the combined OOF at a
pre-declared weight for a potential deployable v46 candidate and gates it.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/466_fam_fmarg_deploy.py  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

W = 0.20


def main() -> None:
    """Write and gate the combined deployment OOF.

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
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    fmarg = cg.normz(np.load(OUT / "464_fmarg_family_plus_glm_a03_oof.npy"))
    arr = fam + W * fmarg
    path = OUT / "466_fam_fmarg_deploy_oof.npy"
    tmp = path.with_suffix(".npy.tmp")
    with tmp.open("wb") as fh:
        np.save(fh, arr)
    tmp.replace(path)
    g = cg.guarded_accept(arr, "fam_fmarg_deploy", ctx, base)
    (OUT / "fam_fmarg_deploy_meta.json").write_text(
        json.dumps({"ref": cg.REF, "w_fmarg": W, "guard": g,
                    "note": "mechanism equivalent: v43 famspec head + generalized family marginal rule"}, indent=2) + "\n"
    )
    print(json.dumps(g, indent=2))


if __name__ == "__main__":
    main()
