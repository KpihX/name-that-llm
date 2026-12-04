#!/usr/bin/env python3
"""Canonical gate with fixed class-bias as a THIRD signal beside FAM and GLM.

The faithful comparison to FAM+GLM 0.768475 keeps FAM and GLM as separate
candidates and adds the deployable fixed 18-vector bias as a third signal
(broadcast to all rows). gate_nm refits weights for all three.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/533_bias_as_signal_gate.py  # doctest: +SKIP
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
LAMS = (1.0, 2.0, 3.0, 5.0)


def main() -> None:
    """Gate FAM+GLM+bias-signal combos.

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
    gref, _ = cg.gate_nm(trial, ctx)
    report["FAMGLM"] = float(gref)
    print(f"FAM+GLM: {gref:.6f} (REF must be 0.768475)", flush=True)
    for lam in LAMS:
        bias = -np.log(np.clip(pc, 1e-4, 1)) / (1.0 + lam)
        bias -= bias.mean()
        bsig = np.tile(cg.normz(bias[None, :]), (ctx["N"], 1))
        trial = dict(base["signals"])
        trial["FAM"], trial["GLM"], trial["BIAS"] = fam, glm, bsig
        gate, _ = cg.gate_nm(trial, ctx)
        report[f"l{lam}"] = float(gate)
        print(f"FAM+GLM+BIAS lam={lam}: {gate:.6f} delta={gate - gref:+.6f}", flush=True)
    p = OUT / "bias_as_signal_gate_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
