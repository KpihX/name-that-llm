#!/usr/bin/env python3
"""Pre-declared fold-held per-family logit bias on the 12-signal base stack.

Within-family ranking is where the k=2 gate loses accuracy (sibling confusion).
No prior work fitted a per-family logit BIAS on other folds' labels, applied to
the frozen base stack. Pre-declared: for each prompt-disjoint fold, fit 6 family
bias scalars + one global temperature by minimising cross-entropy on the other
4 folds' base logits; apply to held fold; assemble OOF. Shrinkage lambda in
{0.1, 1.0} pre-declared. Full guards + strict stability.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/463_family_calibration.py  # doctest: +SKIP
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
from scipy.optimize import minimize
from scipy.special import log_softmax
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

LAMBDAS = (0.1, 1.0)
FAMS = ("claude", "gemini", "glm", "gpt", "kimi", "qwen")
FAM_IDX = np.array([
    next(i for i, f in enumerate(FAMS) if c.startswith(f)) for c in cg.CLASSES
])


def load_mod(alias: str, filename: str) -> Any:
    """Import a numbered tmp experiment module.

    Args:
        alias: stable alias.
        filename: file name under ``tmp/``.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('m321', '321_k3_decoder_sweep.py')  # doctest: +SKIP
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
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
    path = OUT / "family_calibration_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def score(preds: np.ndarray, ctx: dict[str, Any], m: Any, groups: list[np.ndarray], seeds: list[int]) -> float:
    """Mean k=2 balanced accuracy.

    Args:
        preds: (N,) predictions.
        ctx: canonical context.
        m: helper module with ``sample_k``.
        groups: prompt-group row indices.
        seeds: RNG seeds.

    Returns:
        Mean balanced accuracy.

    Examples::

        >>> score(np.zeros(4), {'y': np.array([0, 1, 0, 1])}, None, [], [])  # doctest: +SKIP
    """
    accs = [balanced_accuracy_score(ctx["y"][m.sample_k(groups, s, 2)], preds[m.sample_k(groups, s, 2)]) for s in seeds]
    return float(np.mean(accs)) if accs else float("nan")


def main() -> None:
    """Fit fold-held per-family biases and gate each lambda.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    m321 = load_mod("m321_463", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError("REF drift")
    z = base["base_reference"]
    y = ctx["y"]
    folds = ctx["folds"]
    groups_all = [g for f in range(5) for g in m321.k_groups(np.where(folds == f)[0], ctx, 2)]
    outer_groups = {f: m321.k_groups(np.where(folds == f)[0], ctx, 2) for f in (1, 2, 3, 4)}
    report: dict[str, Any] = {"ref": cg.REF, "cells": {}}
    for lam in LAMBDAS:
        out = np.zeros_like(z)
        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]

            def nll(p: np.ndarray, tr: np.ndarray = tr, lam: float = lam) -> float:
                temp, bias = p[0], p[1:]
                logp = log_softmax((z[tr] + bias[FAM_IDX]) * float(temp), axis=1)
                ce = -float(np.mean(logp[np.arange(len(tr)), y[tr]]))
                return ce + lam * float(np.mean(bias ** 2))

            res = minimize(nll, np.array([1.0] + [0.0] * 6), method="L-BFGS-B",
                           bounds=[(0.5, 2.0)] + [(-2.0, 2.0)] * 6)
            temp, bias = float(res.x[0]), res.x[1:]
            out[te] = (z[te] + bias[FAM_IDX]) * temp
        name = f"famcal_l{lam}"
        path = OUT / f"463_{name}_oof.npy"
        tmp = path.with_suffix(".npy.tmp")
        with tmp.open("wb") as fh:
            np.save(fh, out)
        tmp.replace(path)
        g = cg.guarded_accept(out, name, ctx, base)
        blocks = {b: score(out.argmax(1), ctx, m321, groups_all, s) for b, s in {
            "canonical": list(range(16)), "fresh8000": list(range(8000, 8016)),
            "fresh16000": list(range(16000, 16016)),
        }.items()}
        outer = {str(k): score(out.argmax(1), ctx, m321, g2, list(range(8000, 8016))) for k, g2 in outer_groups.items()}
        report["cells"][name] = {"guard": g, "blocks": blocks, "outer": outer,
                                  "winners": bool(sum(v >= 0.765 for v in blocks.values()) >= 4 and sum(v >= 0.765 for v in outer.values()) >= 3)}
        print(name, "F1", round(g["outer0"], 4), "F2", round(g["corr"], 4), "gain", round(g["gain"], 6),
              "pass", g["all_guards_pass"], "blocks", {k: round(v, 4) for k, v in blocks.items()}, flush=True)
    report["elapsed_s"] = round(time.time() - t0, 1)
    atomic(report)


if __name__ == "__main__":
    main()
