#!/usr/bin/env python3
"""Apply the published GLM marginal-logodds rule to novel-pool 18-way OOFs.

The marginal rule is the only mechanism that turned a PB-115 head into a
corr 0.21 / gain +0.013 signal (v44). The 410 novel-pool heads are log_softmax
18-way OOFs from TF-IDF+LinearSVC, so the SAME deterministic label-free rule can
be applied verbatim. Pre-declared alpha grid {0.30,0.60}, all three arms.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/437_novel_marginal.py  # doctest: +SKIP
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

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

ALPHAS = (0.30, 0.60)
ARMS = ("no_new_pool", "stage1_only", "plus_newauth")


def load_mod(name: str, alias: str) -> Any:
    """Load a numbered tmp/ helper module.

    Args:
        name: file name inside ``tmp/``.
        alias: import alias.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('311_glm_marginal_oof.py', 'p')  # doctest: +SKIP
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
    path = OUT / "novel_marginal_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Apply the marginal rule to the three 410 OOFs and gate each cell.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    m311 = load_mod("311_glm_marginal_oof.py", "p311")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError("REF drift")
    z = cg.base_z(ctx)
    zl = log_softmax(sum(float(w) * z[k] for k, w in cg.BASE_REFERENCE_WEIGHTS.items()), axis=1)
    report: dict[str, Any] = {"ref": cg.REF, "cells": {}}
    labels = list(cg.CLASSES)
    for arm in ARMS:
        src = OUT / f"410_{arm}_oof.npy"
        if not src.exists():
            continue
        ll = np.load(src).astype(float)
        for alpha in ALPHAS:
            name = f"nmarg_{arm}_a{str(alpha).replace('.', '')}"
            marg = m311.marginal_logodds(ll, labels)
            delta = np.zeros_like(ll)
            for f in range(5):
                te = np.where(ctx["folds"] == f)[0]
                d, _ = m311.compute_hybrid_delta(
                    zl[te], ll[te], labels, m311.W, m311.ENTROPY_REF,
                    hybrid_alpha=alpha, marg_w=m311.MARG_W, marg_href=m311.MARG_HREF,
                    ll_m3_override=marg[te],
                )
                delta[te] = d
            g = cg.guarded_accept(delta, name, ctx, base)
            report["cells"][name] = g
            print(name, "corr", round(g["corr"], 4), "gain", round(g["gain"], 6), "pass", g["all_guards_pass"], flush=True)
    report["passing"] = [k for k, v in report["cells"].items() if v["all_guards_pass"]]
    atomic(report)
    print("PASSING", report["passing"])


if __name__ == "__main__":
    main()
