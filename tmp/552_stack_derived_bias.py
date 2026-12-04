#!/usr/bin/env python3
"""Pre-declared: derive the class-prior bias from the STACK base's marginals.

exp551 found v49's bias (from z-sum marginals) HURTS on the kernel-style stack
base. This derives the bias from the stack base's OWN predicted marginals and
applies it to the stack base + FAM/GLM deltas — a deployment-consistent label-free
correction. Pre-declared λ grid; fresh k1/2/3.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/552_stack_derived_bias.py  # doctest: +SKIP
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
LAMS = (0.5, 1.0, 2.0, 4.0)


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
    """Test stack-derived bias on stack base.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_552", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    B = cg.normz(np.load(OUT / "oof_stack_logits.npy"))
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    V = B + 0.02671 * fam + 0.07963 * glm
    y = ctx["y"]
    pc = np.bincount(V.argmax(1), minlength=cg.K).astype(float) / ctx["N"]
    report: dict[str, Any] = {}
    for lam in LAMS:
        bias = -np.log(np.clip(pc, 1e-4, 1)) / (1.0 + lam)
        bias -= bias.mean()
        Z = V + bias[None, :]
        vals = {}
        for k in (1, 2, 3):
            gs = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, k)]
            p0, p1 = V.argmax(1), Z.argmax(1)
            vals[f"k{k}"] = {
                "base": float(np.mean([balanced_accuracy_score(y[m321.sample_k(gs, s, k)],
                                                                 p0[m321.sample_k(gs, s, k)]) for s in range(8000, 8064)])),
                "bias": float(np.mean([balanced_accuracy_score(y[m321.sample_k(gs, s, k)],
                                                                 p1[m321.sample_k(gs, s, k)]) for s in range(8000, 8064)])),
            }
        report[f"l{lam}"] = vals
        print(f"lam={lam} " + " ".join(f"k{k}:{vals[f'k{k}']['base']:.4f}->{vals[f'k{k}']['bias']:.4f}"
                                        f"({vals[f'k{k}']['bias'] - vals[f'k{k}']['base']:+.4f})" for k in (1, 2, 3)), flush=True)
    p = OUT / "stack_derived_bias_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
