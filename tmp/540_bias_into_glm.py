#!/usr/bin/env python3
"""Pre-declared: fold the class-bias into GLM so gate_nm cannot zero it.

exp533 added the fixed bias as a THIRD re-fittable signal and gate_nm drove its
weight to 0 (0.7646 < 0.768475). Here the bias is added INTO the GLM z-signal
before gate_nm sees it, so GLM's fitted weight must carry the correction. FAM
stays a separate candidate — the exact two-candidate structure of 0.768475.
The bias is label-free at test (derived from predicted class marginals).

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/540_bias_into_glm.py  # doctest: +SKIP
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
LAMS = (1.0, 2.0, 4.0)


def main() -> None:
    """Gate FAM + (GLM+bias) against FAM+GLM control.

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
    report: dict[str, Any] = {}
    trial = dict(base["signals"])
    trial["FAM"], trial["GLM"] = fam, glm
    g0, _ = cg.gate_nm(trial, ctx)
    report["control"] = float(g0)
    print(f"control FAM+GLM {g0:.6f}", flush=True)
    for lam in LAMS:
        bias = -np.log(np.clip(pc, 1e-4, 1)) / (1.0 + lam)
        bias -= bias.mean()
        gb = glm + bias[None, :] / (np.std(glm) + 1e-6)
        trial = dict(base["signals"])
        trial["FAM"], trial["GLM"] = fam, gb
        gate, _ = cg.gate_nm(trial, ctx)
        report[f"l{lam}"] = float(gate)
        print(f"FAM+(GLM+bias) lam={lam}: {gate:.6f} delta={gate - g0:+.6f}", flush=True)
    p = OUT / "bias_into_glm_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
