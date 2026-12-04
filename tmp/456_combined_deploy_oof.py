#!/usr/bin/env python3
"""Build the deployment-equivalent combined OOF for v45's two runtime heads.

v45 would apply (a) v44's embedded LR+GLM rule and (b) a runtime-trained
novel-pool TF-IDF+SGD head. The leakage-free OOF equivalent of (b) is
`410_plus_newauth_oof.npy` (fold-held, official rows never in fit). This script
writes the fixed-weight combination at a pre-declared weight and gates it with
the untouched canonical protocol.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/456_combined_deploy_oof.py  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

W_NOVEL = 0.02


def atomic(obj: dict[str, Any]) -> None:
    """Persist the result atomically.

    Args:
        obj: result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "combined_deploy_oof_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Combine the two head OOFs and gate.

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
    glm = np.load(OUT / "lr_glm_060_oof.npy").astype(float)
    novel = np.load(OUT / "410_plus_newauth_oof.npy").astype(float)
    arr = cg.normz(glm) + W_NOVEL * cg.normz(novel)
    path = OUT / "456_combined_deploy_oof.npy"
    tmp = path.with_suffix(".npy.tmp")
    with tmp.open("wb") as fh:
        np.save(fh, arr)
    tmp.replace(path)
    g = cg.guarded_accept(arr, "v45_combined", ctx, base)
    atomic({"ref": cg.REF, "w_novel": W_NOVEL, "guard": g,
            "note": "deployment-equivalent OOF: v44 embedded head + runtime novel-pool head at w=0.02"})
    print(json.dumps(g, indent=2))


if __name__ == "__main__":
    main()
