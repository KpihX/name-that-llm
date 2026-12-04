#!/usr/bin/env python3
"""Fold-held generalized family marginal on the COMPACT LR PB-115 head.

exp464's family marginal used the 2.7 MB LR+LGB blend head, which cannot be
embedded in a notebook. This recomputes ll_18 from the compact fold-held LR head
(the embedded v44 head recipe), applies the identical generalized family-marginal
rule, and gates it. If it passes, the mechanism is notebook-deployable.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/467_lr_family_marginal.py  # doctest: +SKIP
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

FAMS = {
    "claude": ("claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"),
    "gemini": ("gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"),
    "glm": ("glm-5.3", "glm-5.3-flash"),
    "gpt": ("gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"),
    "kimi": ("kimi-k3",),
    "qwen": ("qwen3.8-max",),
}


def load_mod(name: str, alias: str) -> Any:
    """Load a numbered tmp helper module.

    Args:
        name: file name inside ``tmp/``.
        alias: import alias.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('464_family_marginal.py', 'p464')  # doctest: +SKIP
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / name)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def atomic(obj: dict[str, Any]) -> None:
    """Persist the report atomically.

    Args:
        obj: result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "lr_family_marginal_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Compute and gate the compact-head family marginal.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    p249 = load_mod("249_pb115_oof.py", "p249")
    p311 = load_mod("311_glm_marginal_oof.py", "p311")
    p464 = load_mod("464_family_marginal.py", "p464")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError("REF drift")
    X = np.asarray(p249.load_features(), dtype=float)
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
    labels = list(cg.CLASSES)
    marg_all = np.zeros_like(ll)
    for members in FAMS.values():
        marg_all += p464.family_marginal(ll, labels, members)
    z = cg.base_z(ctx)
    zl = log_softmax(sum(float(w) * z[k] for k, w in cg.BASE_REFERENCE_WEIGHTS.items()), axis=1)
    report: dict[str, Any] = {"ref": cg.REF, "cells": {}}
    for alpha in (0.30, 0.60):
        name = f"lr_fmarg_a{str(alpha).replace('.', '')}"
        delta = np.zeros_like(ll)
        for f in range(5):
            te = np.where(folds == f)[0]
            d, _ = p311.compute_hybrid_delta(
                zl[te], ll[te], labels, p311.W, p311.ENTROPY_REF,
                hybrid_alpha=alpha, marg_w=p311.MARG_W, marg_href=p311.MARG_HREF,
                ll_m3_override=marg_all[te],
            )
            delta[te] = d
        path = OUT / f"467_{name}_oof.npy"
        tmp = path.with_suffix(".npy.tmp")
        with tmp.open("wb") as fh:
            np.save(fh, delta)
        tmp.replace(path)
        g = cg.guarded_accept(delta, name, ctx, base)
        report["cells"][name] = g
        print(name, "F1", round(g["outer0"], 4), "F2", round(g["corr"], 4),
              "F3", round(g["gain"], 6), "gate", round(g["gate"], 6), "pass", g["all_guards_pass"], flush=True)
    report["passing"] = [k for k, v in report["cells"].items() if v["all_guards_pass"]]
    atomic(report)


if __name__ == "__main__":
    main()
