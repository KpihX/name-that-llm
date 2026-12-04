#!/usr/bin/env python3
"""Pre-declared triple fixed-weight injection of the three orthogonal signals.

famspec (corr 0.099), glm_marginal_0.60 (0.214) and hgb_l31 (0.348) all pass
F1/F2/F3 individually but fail strict stability. Their MUTUAL correlations are
low (fam-glm 0.20, fam-hgb 0.29, glm-hgb 0.74), so fam + glm + hgb may provide
enough independent decision mass to clear the stability bar. All weights are
pre-declared (no eval fitting); full strict 5-block + outer1-4 protocol.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/431_triple_fixed.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

REF = 0.7436545527933395
BAR = 0.765
GRID = (0.05, 0.10, 0.15)
BLOCKS = {
    "canonical": list(range(16)),
    "fresh8000": list(range(8000, 8016)),
    "fresh16000": list(range(16000, 16016)),
    "fresh24000": list(range(24000, 24016)),
    "fresh32000": list(range(32000, 32016)),
}
OUTER = (1, 2, 3, 4)
SIGNALS = {
    "fam": "famspec_center_k100_oof.npy",
    "glm": "glm_marginal_0.60_oof.npy",
    "hgb": "hgb_l31_oof.npy",
}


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
        obj: serialisable result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "triple_fixed_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def score(preds: np.ndarray, ctx: dict[str, Any], m: Any, groups: list[np.ndarray], seeds: list[int]) -> float:
    """Mean k=2 balanced accuracy over seeds.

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
    """Run the pre-declared triple-injection grid.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    m = load_mod("m321_431", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - REF) >= 1e-9:
        raise RuntimeError("REF drift")
    z = {k: cg.normz(np.load(OUT / fn)) for k, fn in SIGNALS.items()}
    zbase = base["base_reference"]
    groups_all = [g for f in range(5) for g in m.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    outer_groups = {f: m.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2) for f in OUTER}
    report: dict[str, Any] = {"ref": REF, "bar": BAR, "grid": list(GRID), "cells": {}}
    for wf, wg, wh in itertools.product(GRID, repeat=3):
        name = f"f{wf}_g{wg}_h{wh}"
        preds = (zbase + wf * z["fam"] + wg * z["glm"] + wh * z["hgb"]).argmax(1)
        entry: dict[str, Any] = {"blocks": {}, "outer": {}}
        for b, seeds in BLOCKS.items():
            entry["blocks"][b] = score(preds, ctx, m, groups_all, seeds)
        for f in OUTER:
            entry["outer"][str(f)] = score(preds, ctx, m, outer_groups[f], list(range(8000, 8016)))
        n_in = sum(v >= BAR for v in entry["blocks"].values())
        n_out = sum(v >= BAR for v in entry["outer"].values())
        entry["stable"] = bool(n_in >= 4 and n_out >= 3)
        report["cells"][name] = entry
        print(
            f"{name:14s} canon={entry['blocks']['canonical']:.4f} fresh8k={entry['blocks']['fresh8000']:.4f} "
            f"outer={np.mean(list(entry['outer'].values())):.4f} ({n_out}/4) stable={entry['stable']}",
            flush=True,
        )
    report["winners"] = [k for k, v in report["cells"].items() if v["stable"]]
    report["elapsed_s"] = round(time.time() - t0, 1)
    atomic(report)
    print("WINNERS", report["winners"])


if __name__ == "__main__":
    main()
