#!/usr/bin/env python3
"""Pre-declared weight-plateau check around the deployed v47 FAM/GLM weights.

The deployed weights (FAM 0.02671, GLM 0.07963) came from a full-fit NM refit.
This checks a small pre-declared multiplicative grid around them on FRESH
k=2 seeds, purely as a robustness diagnostic (not a retune): if the deployed
point sits on a plateau, the submission is safe from weight sensitivity.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/519_v47_weight_plateau.py  # doctest: +SKIP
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
SCALES = (0.5, 0.75, 1.0, 1.25, 1.5)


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
    """Score the weight grid on fresh seeds.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_519", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    zbase = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k] for k in keys)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    y = ctx["y"]
    groups = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    report: dict[str, Any] = {}
    for s in SCALES:
        Z = zbase + s * (0.02671 * fam + 0.07963 * glm)
        vals = [balanced_accuracy_score(y[m321.sample_k(groups, k, 2)],
                                        Z.argmax(1)[m321.sample_k(groups, k, 2)]) for k in range(8000, 8064)]
        report[f"s{s}"] = float(np.mean(vals))
        print(f"scale={s}: fresh_k2={np.mean(vals):.6f}", flush=True)
    p = OUT / "v47_weight_plateau_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
