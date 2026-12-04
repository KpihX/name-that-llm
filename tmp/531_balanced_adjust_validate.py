#!/usr/bin/env python3
"""Pre-declared validation of the lambda=2 balanced-prior logit adjustment.

exp530 found lambda=2 improves v48 fresh k1/k2/k3 by +0.0167/+0.0123/+0.0125.
This validates with: (1) paired-seed bootstrap CI, (2) per-fold held-out BA,
(3) a train-derived FIXED bias vector (deployable) vs cross-fitted, (4) outer0.
The bias is -log(pred_c)/(1+lambda) since train true_c is uniform.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/531_balanced_adjust_validate.py  # doctest: +SKIP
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
    """Validate the lambda=2 balanced-prior adjustment.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_531", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    z = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    V = z + 0.02671 * fam + 0.07963 * glm
    y, folds = ctx["y"], ctx["folds"]
    pred_all = V.argmax(1)
    pc = np.bincount(pred_all, minlength=cg.K).astype(float) / len(pred_all)
    bias_fixed = -np.log(np.clip(pc, 1e-4, 1)) / (1.0 + LAM)
    bias_fixed -= bias_fixed.mean()
    Zf = V + bias_fixed[None, :]
    Zc = np.zeros_like(V)
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        pctr = np.bincount(V[tr].argmax(1), minlength=cg.K).astype(float) / len(tr)
        b = -np.log(np.clip(pctr, 1e-4, 1)) / (1.0 + LAM)
        b -= b.mean()
        Zc[te] = V[te] + b[None, :]
    report: dict[str, Any] = {"lam": LAM, "bias_fixed": bias_fixed.tolist()}
    groups = [g for f in range(5) for g in m321.k_groups(np.where(folds == f)[0], ctx, 2)]
    deltas = []
    for s in range(8000, 8064):
        rows = m321.sample_k(groups, s, 2)
        deltas.append(balanced_accuracy_score(y[rows], Zf.argmax(1)[rows])
                      - balanced_accuracy_score(y[rows], V.argmax(1)[rows]))
    d = np.asarray(deltas)
    rng = np.random.default_rng(531)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)])
    report["paired_bootstrap"] = {
        "mean": float(d.mean()),
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "frac_positive": float((d > 0).mean()),
    }
    print("paired bootstrap:", report["paired_bootstrap"], flush=True)
    per_fold = {}
    for f in range(5):
        te = np.where(folds == f)[0]
        per_fold[f"f{f}"] = {
            "v48": float((V[te].argmax(1) == y[te]).mean()),
            "fixed": float((Zf[te].argmax(1) == y[te]).mean()),
            "crossfit": float((Zc[te].argmax(1) == y[te]).mean()),
        }
    report["per_fold"] = per_fold
    for k, v in per_fold.items():
        print(k, f"v48={v['v48']:.4f} fixed={v['fixed']:.4f} crossfit={v['crossfit']:.4f}", flush=True)
    m0 = ctx["m0"]
    report["outer0"] = {
        "v48": float((V[m0].argmax(1) == y[m0]).mean()),
        "fixed": float((Zf[m0].argmax(1) == y[m0]).mean()),
    }
    print("outer0:", report["outer0"], flush=True)
    p = OUT / "balanced_adjust_validate_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
