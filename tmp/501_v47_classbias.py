#!/usr/bin/env python3
"""Pre-declared L2-shrunk class-bias correction on the deployed v47 mix.

exp405 fitted a class-prior correction on famspec alone (fresh8k failed). This
tests the same mechanism on the FULL deployed v47 mix: fit an 18-vector bias
on 4 prompt-disjoint folds, apply to the 5th, with strong L2 shrinkage.
Pre-declared lambda grid; full blocking guard + fresh seeds.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/501_v47_classbias.py  # doctest: +SKIP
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
LAMBDAS = (1.0, 10.0, 100.0)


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
    """Fit cross-fitted class biases and gate them.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_501", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    zbase = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    Z = zbase + 0.02671 * fam + 0.07963 * glm
    y, folds = ctx["y"], ctx["folds"]
    report: dict[str, Any] = {}
    for lam in LAMBDAS:
        Zb = np.zeros_like(Z)
        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]
            # Class bias = log(true freq / predicted freq) shrunk by lambda.
            pred = Z[tr].argmax(1)
            true_c = np.bincount(y[tr], minlength=cg.K).astype(float) / len(tr)
            pred_c = np.bincount(pred, minlength=cg.K).astype(float) / len(tr)
            bias = np.log(np.clip(true_c, 1e-4, 1) / np.clip(pred_c, 1e-4, 1))
            bias = bias / (1.0 + lam)
            Zb[te] = Z[te] + bias[None, :]
        g = cg.guarded_accept(Zb, f"v47bias{lam}", ctx, base)
        groups = [g2 for f in range(5) for g2 in m321.k_groups(np.where(folds == f)[0], ctx, 2)]
        vals = [balanced_accuracy_score(y[m321.sample_k(groups, s, 2)],
                                        Zb.argmax(1)[m321.sample_k(groups, s, 2)]) for s in range(8000, 8064)]
        report[f"l{lam}"] = {"guard": g, "fresh": float(np.mean(vals))}
        print(f"lam={lam} gate={g['gate']:.6f} gain={g['gain']:+.6f} "
              f"outer0={g['outer0']:.4f} corr={g['corr']:.4f} F3={g['F3']} fresh={np.mean(vals):.6f}", flush=True)
    p = OUT / "v47_classbias_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
