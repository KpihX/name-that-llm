#!/usr/bin/env python3
"""Pre-declared: fold the class-bias into FAM (vs GLM) as an arm comparison.

tmp/540 found folding the λ=1 class-bias into GLM gives gate 0.770988 > 0.768475
with guards PASS. This tests the symmetric arm — folding into FAM — plus a
half-and-half split, to check whether the gain is arm-specific. Research only;
no new submission from a marginal difference.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/544_bias_into_fam.py  # doctest: +SKIP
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


def main() -> None:
    """Gate bias-into-FAM and split arms.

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
    bias = -np.log(np.clip(pc, 1e-4, 1)) / 2.0
    bias -= bias.mean()
    report: dict[str, Any] = {}
    arms = {
        "into_glm": (fam, glm + bias[None, :]),
        "into_fam": (fam + bias[None, :], glm),
        "split": (fam + 0.5 * bias[None, :], glm + 0.5 * bias[None, :]),
    }
    for name, (a, b) in arms.items():
        trial = dict(base["signals"])
        trial["FAM"], trial["GLM"] = a, b
        gate, _ = cg.gate_nm(trial, ctx)
        report[name] = float(gate)
        print(f"{name}: gate={gate:.6f} delta={gate - 0.768475:+.6f}", flush=True)
    p = OUT / "bias_arm_comparison_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
