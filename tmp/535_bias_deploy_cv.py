#!/usr/bin/env python3
"""Deployment-matched k=2 CV BA for the fixed-bias v48 system.

Computes k=2 BA of the deployed system (fixed 18-vector class bias added to the
v48 z-mix) on canonical seeds 0-15 and fresh seeds 8000-8063, with the bias
derived cross-fitted (honest) and fixed from full-train OOF (deployable).

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/535_bias_deploy_cv.py  # doctest: +SKIP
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
LAM = 2.0


def main() -> None:
    """Compute deployment-matched CV for the biased system.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    spec = importlib.util.spec_from_file_location("m", ROOT / "tmp" / "321_k3_decoder_sweep.py")
    m = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(m)
    ctx = cg.context()
    base = cg.baseline(ctx)
    z = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k]
            for k in sorted(base["signals"]))
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    V = z + 0.02671 * fam + 0.07963 * glm
    y, folds = ctx["y"], ctx["folds"]
    groups = [g for f in range(5) for g in m.k_groups(np.where(folds == f)[0], ctx, 2)]
    pc = np.bincount(V.argmax(1), minlength=cg.K).astype(float) / ctx["N"]
    bias = -np.log(np.clip(pc, 1e-4, 1)) / (1.0 + LAM)
    bias -= bias.mean()
    Zf = V + bias[None, :]
    Zc = np.zeros_like(V)
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        pctr = np.bincount(V[tr].argmax(1), minlength=cg.K).astype(float) / len(tr)
        b = -np.log(np.clip(pctr, 1e-4, 1)) / (1.0 + LAM)
        b -= b.mean()
        Zc[te] = V[te] + b[None, :]
    report: dict[str, Any] = {"lam": LAM, "bias": bias.tolist()}
    for label, P in [("v48", V), ("fixed_bias", Zf), ("crossfit_bias", Zc)]:
        for sname, seeds in [("canonical", range(16)), ("fresh", range(8000, 8064))]:
            vals = []
            for s in seeds:
                rows = m.sample_k(groups, s, 2)
                vals.append(balanced_accuracy_score(y[rows], P.argmax(1)[rows]))
            report[f"{label}_{sname}"] = float(np.mean(vals))
            print(f"{label:15s} {sname:10s} {np.mean(vals):.6f}", flush=True)
    p = OUT / "bias_deploy_cv_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
