#!/usr/bin/env python3
"""Pre-declared: fold the class-prior bias into ALL 14 candidate signals.

v49 folds the λ=1 class bias into GLM only (gate 0.770988). This folds the same
bias into every base signal plus FAM and GLM, so gate_nm's weighted sum carries
the correction through all components. Pre-declared λ grid; gate_nm combo.
Research only — must beat v49's 0.770988 materially to justify a v50.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/548_bias_all_signals.py  # doctest: +SKIP
"""

from __future__ import annotations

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
LAMS = (0.5, 1.0, 2.0)


def main() -> None:
    """Fold bias into all signals and gate.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ctx = cg.context()
    base = cg.baseline(ctx)
    z = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k]
            for k in sorted(base["signals"]))
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    delta = 0.02671 * fam + 0.07963 * glm
    pc = np.bincount((z + delta).argmax(1), minlength=cg.K).astype(float) / ctx["N"]
    logpc = np.log(np.clip(pc, 1e-4, 1))
    report: dict[str, Any] = {}
    for lam in LAMS:
        bias = -logpc / (1.0 + lam)
        bias -= bias.mean()
        trial = {}
        for k, v in base["signals"].items():
            trial[k] = cg.normz(v) + bias[None, :]
        trial["FAM"] = fam + bias[None, :]
        trial["GLM"] = glm + bias[None, :]
        gate, _ = cg.gate_nm(trial, ctx)
        key = f"l{lam}"
        report[key] = float(gate)
        print(f"{key}: gate={gate:.6f} vs_v49={gate - 0.770988:+.6f} "
              f"vs_v48={gate - 0.768475:+.6f}", flush=True)
    p = OUT / "bias_all_signals_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
