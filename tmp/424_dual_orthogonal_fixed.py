#!/usr/bin/env python3
"""Pre-declared fixed-weight dual injection of the two most orthogonal signals.

The orthogonality law (STATE 19:31Z) shows the only gate gains >= +0.006 come
from signals with corr <= 0.39: `famspec_center_k100` (corr 0.099, gain
+0.010456) and `glm_marginal_0.60` (corr 0.214, gain +0.013198). Both passed
F1/F2/F3 but each failed strict fresh-seed/prompt-disjoint stability alone.
This test injects BOTH at fixed, pre-declared weights into the frozen base
reference (no Nelder-Mead fitting, so no weight sees an eval fold) and asks
whether their joint orthogonality clears the strict stability bar.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/424_dual_orthogonal_fixed.py  # doctest: +SKIP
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
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

REF = 0.7436545527933395
BAR = 0.765
# Pre-declared grid: small fixed weights, no fit on any eval block.
W_GRID = (0.05, 0.10, 0.15, 0.20)
BLOCKS = {
    "canonical": list(range(16)),
    "fresh8000": list(range(8000, 8016)),
    "fresh16000": list(range(16000, 16016)),
    "fresh24000": list(range(24000, 24016)),
    "fresh32000": list(range(32000, 32016)),
}
OUTER_FOLDS = (1, 2, 3, 4)
SIGNALS = {
    "famspec": "famspec_center_k100_oof.npy",
    "glm060": "glm_marginal_0.60_oof.npy",
}


def load_mod(alias: str, filename: str) -> Any:
    """Import a numbered tmp experiment module by file name.

    Args:
        alias: stable module alias.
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
    path = OUT / "dual_orthogonal_fixed_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def score_seeds(
    preds: np.ndarray,
    ctx: dict[str, Any],
    m321: Any,
    groups: list[np.ndarray],
    seeds: list[int],
) -> float:
    """Score k=2 group-sampled balanced accuracy over a fixed seed list.

    Args:
        preds: (N,) predicted class indices.
        ctx: canonical context dict (``y`` holds labels).
        m321: helper module with a deterministic ``sample_k(groups, seed, k)``.
        groups: list of prompt-group row-index arrays.
        seeds: RNG seeds to average.

    Returns:
        Mean balanced accuracy over all seeds.

    Examples::

        >>> score_seeds(np.zeros(36), {'y': np.arange(18).tolist()*2}, None, [[0,1]], [])  # doctest: +SKIP
    """
    accs = []
    for sd in seeds:
        rows = m321.sample_k(groups, sd, 2)
        accs.append(balanced_accuracy_score(ctx["y"][rows], preds[rows]))
    return float(np.mean(accs)) if accs else float("nan")


def main() -> None:
    """Run the pre-declared dual fixed-weight stability grid.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    m321 = load_mod("m321_424", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    ref = float(base["baseline_nm"])
    if abs(ref - REF) >= 1e-9:
        raise RuntimeError(f"REF drift {ref}")
    matrix = {k: cg.normz(np.load(OUT / fn)) for k, fn in SIGNALS.items()}
    zbase = base["base_reference"]
    report: dict[str, Any] = {"ref": ref, "bar": BAR, "grid": list(W_GRID), "cells": {}}

    groups_all = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    for wf in W_GRID:
        for wg in W_GRID:
            name = f"fam{wf}_glm{wg}"
            preds = (zbase + wf * matrix["famspec"] + wg * matrix["glm060"]).argmax(1)
            entry: dict[str, Any] = {"blocks": {}, "outer": {}}
            for b, seeds in BLOCKS.items():
                entry["blocks"][b] = score_seeds(preds, ctx, m321, groups_all, seeds)
            for fold in OUTER_FOLDS:
                rows = np.where(ctx["folds"] == fold)[0]
                gs = m321.k_groups(rows, ctx, 2)
                entry["outer"][str(fold)] = score_seeds(preds, ctx, m321, gs, list(range(8000, 8016)))
            n_in = sum(v >= BAR for v in entry["blocks"].values())
            n_out = sum(v >= BAR for v in entry["outer"].values())
            entry["stable"] = bool(n_in >= 4 and n_out >= 3)
            report["cells"][name] = entry
            print(
                f"{name:16s} canon={entry['blocks']['canonical']:.4f} "
                f"fresh8k={entry['blocks']['fresh8000']:.4f} "
                f"outer={np.mean(list(entry['outer'].values())):.4f} ({n_out}/4) stable={entry['stable']}",
                flush=True,
            )
    report["winners"] = [k for k, v in report["cells"].items() if v["stable"]]
    report["elapsed_s"] = round(time.time() - t0, 1)
    atomic(report)
    print("WINNERS", report["winners"])


if __name__ == "__main__":
    main()
