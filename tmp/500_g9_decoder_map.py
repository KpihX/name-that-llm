#!/usr/bin/env python3
"""Pre-declared deployable 18x18 decoder map approximating the G9 research gain.

The G9 signal (halley GLM-4-9B centered OOF) lifts the FAM+GLM gate from
0.768475 to 0.779252 but needs features the v47 kernel does not produce. This
tests a POST-PROCESSING 18x18 linear map on the deployed v47 logits: fit M on
4 prompt-disjoint folds so `Z_v47 @ M` approximates `Z_v47 + w*G9`, apply to
the 5th fold. If the mapped logits keep the gain, M is deployable as a tiny
matrix multiply on the final submission with no new model.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/500_g9_decoder_map.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np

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
    """Fit cross-fitted decoder maps and gate them.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_500", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    zbase = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    Z = zbase + 0.02671 * fam + 0.07963 * glm
    G9 = cg.normz(np.load(OUT / "glm9b_p4_centered_group_oof.npy"))
    y, folds = ctx["y"], ctx["folds"]
    report: dict[str, Any] = {}
    for lam in LAMBDAS:
        mapped = np.zeros_like(Z)
        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]
            target = Z[tr] + G9[tr]
            # Ridge map: (Z^T Z + lam I)^{-1} Z^T target
            A = Z[tr].T @ Z[tr] + lam * np.eye(cg.K)
            B = Z[tr].T @ target
            M = np.linalg.solve(A, B)
            mapped[te] = Z[te] @ M
        g = cg.guarded_accept(mapped, f"g9map{lam}", ctx, base)
        groups = [g2 for f in range(5) for g2 in m321.k_groups(np.where(folds == f)[0], ctx, 2)]
        vals = [__import__('sklearn.metrics', fromlist=['balanced_accuracy_score']).balanced_accuracy_score(
            y[m321.sample_k(groups, s, 2)], mapped.argmax(1)[m321.sample_k(groups, s, 2)]) for s in range(8000, 8064)]
        report[f"l{lam}"] = {"guard": g, "fresh": float(np.mean(vals)), "map_norm": float(np.linalg.norm(M))}
        print(f"lam={lam} gate={g['gate']:.6f} gain={g['gain']:+.6f} "
              f"F1={g['F1']} F2={g['F2']} F3={g['F3']} fresh={np.mean(vals):.6f}", flush=True)
    p = OUT / "g9_decoder_map_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
