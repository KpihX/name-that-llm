#!/usr/bin/env python3
"""Pre-declared FAM×GLM interaction term on the deployed v47 mix.

The v47 mix adds FAM and GLM linearly. This tests a second-order term: the
element-wise product of the two z-scored signals (a 18-way interaction), at
pre-declared small coefficients. Full blocking guard + fresh seeds.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/503_fam_glm_interaction.py  # doctest: +SKIP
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
COEFS = (0.01, 0.05, 0.10)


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
    """Score FAM×GLM interaction variants.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_503", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    zbase = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    Z0 = zbase + 0.02671 * fam + 0.07963 * glm
    inter = cg.normz(fam * glm)
    groups = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    y = ctx["y"]

    def fresh(p: np.ndarray) -> float:
        return float(np.mean([balanced_accuracy_score(y[m321.sample_k(groups, s, 2)],
                                                        p[m321.sample_k(groups, s, 2)]) for s in range(8000, 8064)]))

    report: dict[str, Any] = {"v47_fresh": fresh(Z0.argmax(1))}
    print(f"v47 fresh={report['v47_fresh']:.6f}", flush=True)
    for c in COEFS:
        Z = Z0 + c * inter
        g = cg.guarded_accept(Z, f"inter{c}", ctx, base)
        f = fresh(Z.argmax(1))
        report[f"c{c}"] = {"guard": g, "fresh": f}
        print(f"c={c} gate={g['gate']:.6f} gain={g['gain']:+.6f} F3={g['F3']} fresh={f:.6f}", flush=True)
    p = OUT / "fam_glm_interaction_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
