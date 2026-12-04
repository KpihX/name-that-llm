#!/usr/bin/env python3
"""Pre-declared balanced-prior logit adjustment on the deployed v48 mix.

exp501 applied an 18-class bias (log of true/predicted class frequency) to the
v47 mix and showed fresh k2 0.7567 (+0.009) at lam=1, but was rejected on F1/F2
guards — those guards are for a SINGLE candidate added to base, not a full mix
(the full mix itself has outer0 0.77 / corr 0.99 by construction, see exp519).
This re-tests the adjustment properly: bias = log(uniform/pred_c) shrunk, fitted
on 4 folds, applied to the 5th, with a pre-declared shrinkage grid and paired
fresh-seed evaluation. The train is a complete factorial (150 prompts x 18
models) so true class frequencies are uniform; this is a test-time marginal
correction aligned with the balanced-accuracy metric.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/530_balanced_logit_adjust.py  # doctest: +SKIP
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
LAMBDAS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)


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
    """Fit cross-fitted balanced-prior biases, evaluate fresh regimes.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_530", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    z = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    V = z + 0.02671 * fam + 0.07963 * glm
    y, folds = ctx["y"], ctx["folds"]
    report: dict[str, Any] = {}
    for lam in LAMBDAS:
        Z = np.zeros_like(V)
        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]
            pred = V[tr].argmax(1)
            pred_c = np.bincount(pred, minlength=cg.K).astype(float) / len(tr)
            true_c = np.bincount(y[tr], minlength=cg.K).astype(float) / len(tr)
            bias = np.log(np.clip(true_c, 1e-4, 1) / np.clip(pred_c, 1e-4, 1)) / (1.0 + lam)
            Z[te] = V[te] + bias[None, :]
        vals = {}
        for k in (1, 2, 3):
            groups = [g for f in range(5) for g in m321.k_groups(np.where(folds == f)[0], ctx, k)]
            vals[f"k{k}"] = float(np.mean([balanced_accuracy_score(y[m321.sample_k(groups, s, k)],
                                                                    Z.argmax(1)[m321.sample_k(groups, s, k)])
                                           for s in range(8000, 8064)]))
        report[f"l{lam}"] = vals
        print(f"lam={lam} " + " ".join(f"k{k}={vals[f'k{k}']:.6f}" for k in (1, 2, 3)), flush=True)
    bvals = {}
    for k in (1, 2, 3):
        groups = [g for f in range(5) for g in m321.k_groups(np.where(folds == f)[0], ctx, k)]
        bvals[f"k{k}"] = float(np.mean([balanced_accuracy_score(y[m321.sample_k(groups, s, k)],
                                                                 V.argmax(1)[m321.sample_k(groups, s, k)])
                                        for s in range(8000, 8064)]))
    report["v48"] = bvals
    print("v48 " + " ".join(f"k{k}={bvals[f'k{k}']:.6f}" for k in (1, 2, 3)), flush=True)
    p = OUT / "balanced_logit_adjust_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
