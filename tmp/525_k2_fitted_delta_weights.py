#!/usr/bin/env python3
"""Pre-declared k=2-objective fit of the FAM/GLM delta weights.

The deployed FAM/GLM weights (0.02671/0.07963) were fitted on FULL argmax BA.
The hidden test is k=1-3 passages per prompt. This fits the two delta weights
on the k=2 BA objective (4 folds, held-out 5th cross-fit) and evaluates fresh
k=1/2/3 seeds, testing whether k-aware fitting improves deployment BA.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/525_k2_fitted_delta_weights.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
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
    """Fit delta weights on k=2 BA, evaluate fresh regimes.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_525", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    zbase = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    y, folds = ctx["y"], ctx["folds"]
    w0 = np.array([0.02671, 0.07963])
    Z = np.zeros((ctx["N"], cg.K), dtype=float)
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        groups = m321.k_groups(tr, ctx, 2)
        pos = {int(g): i for i, g in enumerate(tr)}

        def neg(w: np.ndarray, groups=groups, pos=pos, tr=tr) -> float:
            pred = (zbase[tr] + w[0] * fam[tr] + w[1] * glm[tr]).argmax(1)
            vals = []
            for s in range(16):
                rows = m321.sample_k(groups, s, 2)
                local = np.array([pos[int(r)] for r in rows])
                vals.append(balanced_accuracy_score(y[rows], pred[local]))
            return -float(np.mean(vals))

        r = minimize(neg, w0, method="Nelder-Mead", options={"maxiter": 60})
        w = np.clip(r.x, 0, 0.3)
        Z[te] = zbase[te] + w[0] * fam[te] + w[1] * glm[te]
        print(f"fold{f} k2-fit FAM={w[0]:.5f} GLM={w[1]:.5f}", flush=True)
    report: dict[str, Any] = {}
    for k in (1, 2, 3):
        groups = [g for f in range(5) for g in m321.k_groups(np.where(folds == f)[0], ctx, k)]
        vals = [balanced_accuracy_score(y[m321.sample_k(groups, s, k)], Z.argmax(1)[m321.sample_k(groups, s, k)])
                for s in range(8000, 8064)]
        report[f"k{k}"] = float(np.mean(vals))
        print(f"k={k} k2-fitted fresh={np.mean(vals):.6f}", flush=True)
    p = OUT / "k2_fitted_delta_weights_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
