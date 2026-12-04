#!/usr/bin/env python3
"""Canonical gate for the bias-adjusted FAM/GLM delta as a candidate signal.

Rather than applying guards to the full mix (where outer0=0.77 is expected),
this defines the CANDIDATE = z-scored FAM/GLM delta + class-prior bias, and adds
it to the frozen 12-signal base via guarded_accept — exactly how v43-v48 gates
were computed. Reports F1/F2/F3 and gate.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/532_balanced_adjust_gate.py  # doctest: +SKIP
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
LAMS = (1.0, 2.0, 3.0)


def main() -> None:
    """Gate bias-adjusted delta candidates.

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
    report: dict[str, Any] = {}
    g0 = cg.guarded_accept(delta, "delta_plain", ctx, base)
    report["plain"] = g0
    print(f"plain: outer0={g0['outer0']:.4f} corr={g0['corr']:.4f} "
          f"gate={g0['gate']:.6f} gain={g0['gain']:+.6f} pass={g0['all_guards_pass']}", flush=True)
    pc = np.bincount((z + delta).argmax(1), minlength=cg.K).astype(float) / ctx["N"]
    for lam in LAMS:
        bias = -np.log(np.clip(pc, 1e-4, 1)) / (1.0 + lam)
        bias -= bias.mean()
        cand = delta + bias[None, :]
        g = cg.guarded_accept(cand, f"delta_bias_l{lam}", ctx, base)
        report[f"l{lam}"] = {"guard": g, "bias": bias.tolist()}
        print(f"lam={lam}: outer0={g['outer0']:.4f} corr={g['corr']:.4f} "
              f"gate={g['gate']:.6f} gain={g['gain']:+.6f} pass={g['all_guards_pass']}", flush=True)
    p = OUT / "balanced_adjust_gate_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
