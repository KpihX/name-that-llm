#!/usr/bin/env python3
"""Pre-declared paired-seed bootstrap CI on the deployed v47 fresh gain.

v47 shows +0.027 k=2 BA over the frozen base on seeds 8000-8063. This computes
a paired bootstrap CI over those 64 untouched seeds (resample seeds, mean of
per-seed v47-base delta) to quantify whether the gain is seed-robust.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/522_v47_seed_ci.py  # doctest: +SKIP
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
    """Compute paired-seed bootstrap CI.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_522", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    zbase = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    pb, pv = zbase.argmax(1), (zbase + 0.02671 * fam + 0.07963 * glm).argmax(1)
    y = ctx["y"]
    groups = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    deltas = []
    for s in range(8000, 8064):
        rows = m321.sample_k(groups, s, 2)
        deltas.append(balanced_accuracy_score(y[rows], pv[rows]) - balanced_accuracy_score(y[rows], pb[rows]))
    d = np.asarray(deltas)
    rng = np.random.default_rng(522)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    report = {
        "n_seeds": len(d),
        "mean_delta": float(d.mean()),
        "median_delta": float(np.median(d)),
        "frac_positive": float((d > 0).mean()),
        "ci95": [float(lo), float(hi)],
        "min": float(d.min()),
        "max": float(d.max()),
    }
    print(json.dumps(report, indent=2), flush=True)
    p = OUT / "v47_seed_ci_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
