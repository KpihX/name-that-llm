#!/usr/bin/env python3
"""Pre-declared lambda sweep for the bias-into-GLM gate.

v49 used λ=1 (gate 0.770988). This sweeps λ∈{0.5,1,1.5,2,3,5,10} on the
canonical gate with the bias folded into GLM. A pre-declared grid; any pick
> +0.005 over v48 would be a v50 candidate, else research only.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/545_bias_lambda_gate_sweep.py  # doctest: +SKIP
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
LAMS = (0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)


def main() -> None:
    """Sweep bias lambda on the canonical gate.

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
        gb = glm + bias[None, :]
        g = cg.guarded_accept(gb, f"glmbias_l{lam}", ctx, base)
        trial = dict(base["signals"])
        trial["FAM"], trial["GLM"] = fam, gb
        gate, _ = cg.gate_nm(trial, ctx)
        key = f"l{lam}"
        report[key] = {"guard_pass": g["all_guards_pass"], "gate": float(gate)}
        print(f"{key}: pass={g['all_guards_pass']} gate={gate:.6f} "
              f"delta={gate - 0.768475:+.6f}", flush=True)
    p = OUT / "bias_lambda_gate_sweep_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
