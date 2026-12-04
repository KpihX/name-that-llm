#!/usr/bin/env python3
"""Corrected soft-assignment on SAMPLED k=2 rows (deployment regime).

exp520 accidentally applied Sinkhorn over full 17-18-row prompt groups then
scored 2 sampled rows — the k=18 factorial artifact (+0.169). This applies the
soft assignment only within the k=2 sampled rows per group (the real hidden-test
regime). Pre-declared rho grid, fresh seeds.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/520b_soft_assign_k2.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
RHOS = (0.5, 1.0, 2.0)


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
    """Score corrected soft-assignment on sampled k=2 draws.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_520b", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    zbase = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    Z = zbase + 0.02671 * fam + 0.07963 * glm
    y = ctx["y"]
    groups = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    report: dict[str, Any] = {}
    for rho in RHOS:
        vals, basevals = [], []
        for s in range(8000, 8032):
            rows = m321.sample_k(groups, s, 2)
            ya = y[rows]
            basevals.append(balanced_accuracy_score(ya, Z[rows].argmax(1)))
            pred = Z[rows].argmax(1).copy()
            for g in groups:
                gset = set(g.tolist())
                sub = np.array([i for i, r in enumerate(rows) if int(r) in gset])
                if len(sub) < 2:
                    continue
                L = Z[rows[sub]] / rho
                P = np.exp(L - L.max(1, keepdims=True))
                for _ in range(20):
                    P /= P.sum(1, keepdims=True)
                    P /= P.sum(0, keepdims=True)
                pred[sub] = P.argmax(1)
            vals.append(balanced_accuracy_score(ya, pred))
        report[f"rho{rho}"] = {"argmax": float(np.mean(basevals)), "soft": float(np.mean(vals))}
        print(f"rho={rho} argmax={np.mean(basevals):.6f} soft={np.mean(vals):.6f} "
              f"delta={np.mean(vals) - np.mean(basevals):+.6f}", flush=True)
    p = OUT / "soft_assign_k2_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
