#!/usr/bin/env python3
"""Pre-declared cross-fitted confusion-matrix correction on the v47 mix.

A classic calibration: fit the 18x18 confusion matrix C of the v47 argmax on
4 folds, then apply M = (C + lambda*I)^-1 as a linear correction to the
fold-held log-probs. Unlike a class bias (exp501) or a G9 decoder map (exp500),
this uses the full off-diagonal sibling-confusions. Pre-declared lambda grid;
full blocking guard + fresh seeds.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/512_confusion_correct.py  # doctest: +SKIP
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
LAMBDAS = (0.5, 2.0, 10.0)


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
    """Fit cross-fitted confusion corrections and gate them.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_512", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    zbase = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    Z = zbase + 0.02671 * fam + 0.07963 * glm
    y, folds = ctx["y"], ctx["folds"]
    groups = [g for f in range(5) for g in m321.k_groups(np.where(folds == f)[0], ctx, 2)]

    def fresh(p: np.ndarray) -> float:
        return float(np.mean([balanced_accuracy_score(y[m321.sample_k(groups, s, 2)],
                                                        p[m321.sample_k(groups, s, 2)]) for s in range(8000, 8064)]))

    report: dict[str, Any] = {"v47_fresh": fresh(Z.argmax(1))}
    print(f"v47 fresh={report['v47_fresh']:.6f}", flush=True)
    for lam in LAMBDAS:
        Zc = np.zeros_like(Z)
        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]
            pred = Z[tr].argmax(1)
            C = np.zeros((cg.K, cg.K), dtype=float)
            for t, p in zip(y[tr], pred, strict=True):
                C[t, p] += 1.0
            C /= np.maximum(C.sum(1, keepdims=True), 1.0)
            M = np.linalg.inv(C + lam * np.eye(cg.K))
            Zc[te] = Z[te] @ M
        g = cg.guarded_accept(Zc, f"conf{lam}", ctx, base)
        f = fresh(Zc.argmax(1))
        report[f"l{lam}"] = {"guard": g, "fresh": f}
        print(f"lam={lam} gate={g['gate']:.6f} gain={g['gain']:+.6f} "
              f"outer0={g['outer0']:.4f} corr={g['corr']:.4f} F3={g['F3']} fresh={f:.6f}", flush=True)
    p = OUT / "confusion_correct_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
