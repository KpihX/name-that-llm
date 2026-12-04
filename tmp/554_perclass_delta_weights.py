#!/usr/bin/env python3
"""Pre-declared per-class adaptive FAM/GLM weights with shrinkage.

exp526 tested per-FAMILY (6-way) shrunk multipliers on FAM/GLM (noise-level).
This tests the finer PER-CLASS (18-way) version on v48's deployable z-mix:
separate scalar multipliers per true class for FAM/GLM, fitted on 4 folds,
shrunk toward the global weight, applied to the 5th. Pre-declared shrinkage
grid; fresh k=1/2/3.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/554_perclass_delta_weights.py  # doctest: +SKIP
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
SHRINK = (0.5, 0.8, 0.95)
WF, WG = 0.02671, 0.07963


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
    """Fit shrunk per-class weights, evaluate fresh regimes.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_554", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    bctx = cg.baseline(ctx)
    z = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * bctx["signals"][k]
            for k in sorted(bctx["signals"]))
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    y, folds = ctx["y"], ctx["folds"]
    report: dict[str, Any] = {}
    for rho in SHRINK:
        Z = np.zeros_like(z)
        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]
            groups = m321.k_groups(tr, ctx, 2)
            pos = {int(gg): i for i, gg in enumerate(tr)}

            def neg(v: np.ndarray, tr=tr, groups=groups, pos=pos, rho=rho) -> float:
                sf = (1 - rho) + rho * v[:cg.K]
                sg = (1 - rho) + rho * v[cg.K:]
                pred = (z[tr] + WF * sf[y[tr]][:, None] * fam[tr]
                        + WG * sg[y[tr]][:, None] * glm[tr]).argmax(1)
                vals = []
                for s in range(16):
                    rows = m321.sample_k(groups, s, 2)
                    local = np.array([pos[int(rr)] for rr in rows])
                    vals.append(balanced_accuracy_score(y[rows], pred[local]))
                return -float(np.mean(vals))

            r = minimize(neg, np.ones(2 * cg.K), method="Nelder-Mead", options={"maxiter": 40})
            v = np.clip(r.x, 0.2, 3.0)
            sf = (1 - rho) + rho * v[:cg.K]
            sg = (1 - rho) + rho * v[cg.K:]
            Z[te] = z[te] + WF * sf[y[te]][:, None] * fam[te] + WG * sg[y[te]][:, None] * glm[te]
        vals = {}
        for k in (1, 2, 3):
            gs = [gg for f in range(5) for gg in m321.k_groups(np.where(folds == f)[0], ctx, k)]
            p = Z.argmax(1)
            vals[f"k{k}"] = float(np.mean([balanced_accuracy_score(y[m321.sample_k(gs, s, k)],
                                                                    p[m321.sample_k(gs, s, k)]) for s in range(8000, 8064)]))
        report[f"rho{rho}"] = vals
        print(f"rho={rho} " + " ".join(f"k{k}={vals[f'k{k}']:.6f}" for k in (1, 2, 3)), flush=True)
    p = OUT / "perclass_delta_weights_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
