#!/usr/bin/env python3
"""Pre-declared k=2 class-distinct decoder on the deployed v47 mix.

exp121 found k=2 Hungarian adds only +0.0043 on the OLD base; exp321 showed
argmax is k=2-optimal for the base. This tests the label-free k=2 assignment
(linear_sum_assignment on the 2x18 logits per sampled pair) on the STRONGER
deployed v47 mix, at k=1/2/3, with fresh seeds and inferred groups.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/505_v47_hungarian_k2.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")


def load_mod(alias: str, filename: str) -> Any:
    """Import a numbered tmp experiment module.

    Args:
        alias: import alias.
        filename: file under ``tmp/``.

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


def main() -> None:
    """Compare argmax vs k=2 assignment on v47.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_505", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    zbase = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    Z = zbase + 0.02671 * fam + 0.07963 * glm
    y = ctx["y"]
    report: dict[str, Any] = {}
    for k in (1, 2, 3):
        groups = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, k)]
        accum = {"argmax": [], "assign": []}
        for s in range(8000, 8032):
            rows = m321.sample_k(groups, s, k)
            ya = y[rows]
            accum["argmax"].append(balanced_accuracy_score(ya, Z[rows].argmax(1)))
            # k x 18 rectangular assignment per sampled group: use full groups here
            # is not possible after concat; instead assign within each original group.
            pred = Z[rows].argmax(1).copy()
            for g in groups:
                if len(g) < 2 or len(g) > 18:
                    continue
                sub = np.array([int(np.where(rows == r)[0][0]) for r in g if r in rows])
                if len(sub) < 2:
                    continue
                cost = -Z[rows[sub]]
                ri, ci = linear_sum_assignment(cost)
                pred[sub[ri]] = ci
            accum["assign"].append(balanced_accuracy_score(ya, pred))
        report[f"k{k}"] = {n: float(np.mean(v)) for n, v in accum.items()}
        print(f"k={k} argmax={np.mean(accum['argmax']):.6f} assign={np.mean(accum['assign']):.6f} "
              f"delta={np.mean(accum['assign']) - np.mean(accum['argmax']):+.6f}", flush=True)
    p = OUT / "v47_hungarian_k2_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
