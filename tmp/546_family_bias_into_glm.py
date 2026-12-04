#!/usr/bin/env python3
"""Pre-declared: fold a 6-family bias into GLM (class-vector fold worked in v49).

exp534 tested the 6-family bias as a SEPARATE re-fittable signal (rejected).
tmp/540 showed folding the 18-vector class bias INTO GLM passes guards and lifts
the gate to 0.770988. This folds the coarser 6-family bias into GLM — fewer
parameters, possibly more robust to the hidden test's class distribution.
Pre-declared lambda grid; canonical guard + gate_nm combo vs 0.768475.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/546_family_bias_into_glm.py  # doctest: +SKIP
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
FAMS = (("claude", 5), ("gemini", 4), ("glm", 2), ("gpt", 5), ("kimi", 1), ("qwen", 1))
FID = np.concatenate([np.full(n, i) for i, (_f, n) in enumerate(FAMS)])
LAMS = (0.5, 1.0, 2.0, 4.0)


def main() -> None:
    """Fold family bias into GLM and gate.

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
    pred = (z + delta).argmax(1)
    pfam = np.bincount(FID[pred], minlength=6).astype(float) / ctx["N"]
    report: dict[str, Any] = {}
    for lam in LAMS:
        bfam = -np.log(np.clip(pfam, 1e-4, 1)) / (1.0 + lam)
        bfam -= bfam.mean()
        gb = glm + bfam[FID][None, :]
        g = cg.guarded_accept(gb, f"fambias_glm_l{lam}", ctx, base)
        trial = dict(base["signals"])
        trial["FAM"], trial["GLM"] = fam, gb
        gate, _ = cg.gate_nm(trial, ctx)
        key = f"l{lam}"
        report[key] = {"guard_pass": g["all_guards_pass"], "gate": float(gate)}
        print(f"{key}: pass={g['all_guards_pass']} gate={gate:.6f} "
              f"delta={gate - 0.768475:+.6f}", flush=True)
    p = OUT / "family_bias_into_glm_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
