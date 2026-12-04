#!/usr/bin/env python3
"""Pre-declared fold-wise bias derivation for v49 — leakage honesty check.

v49's fixed bias uses ALL 2699 OOF predicted marginals. This checks the gate
when the bias is derived per held fold using ONLY the other folds' predictions
— a stricter honesty test. Pre-declared λ=1; compare to v49 0.770988.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/549_v49_foldwise_bias.py  # doctest: +SKIP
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
    """Gate v49 with fold-wise-derived bias.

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
    V = z + 0.02671 * fam + 0.07963 * glm
    pc_all = np.bincount(V.argmax(1), minlength=cg.K).astype(float) / ctx["N"]
    bias_all = -np.log(np.clip(pc_all, 1e-4, 1)) / 2.0
    bias_all -= bias_all.mean()
    folds = ctx["folds"]
    gb_all = glm + bias_all[None, :]
    trial = dict(base["signals"])
    trial["FAM"], trial["GLM"] = fam, gb_all
    gate_all, _ = cg.gate_nm(trial, ctx)
    report: dict[str, Any] = {"v49_global_bias_gate": float(gate_all)}
    print(f"v49 global bias gate {gate_all:.6f}", flush=True)
    gb_fw = np.zeros_like(glm)
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        pc = np.bincount(V[tr].argmax(1), minlength=cg.K).astype(float) / len(tr)
        b = -np.log(np.clip(pc, 1e-4, 1)) / 2.0
        b -= b.mean()
        gb_fw[te] = glm[te] + b[None, :]
    g = cg.guarded_accept(gb_fw, "glm_foldwise_bias", ctx, base)
    trial = dict(base["signals"])
    trial["FAM"], trial["GLM"] = fam, gb_fw
    gate_fw, _ = cg.gate_nm(trial, ctx)
    report["foldwise"] = {"guard": g, "gate": float(gate_fw)}
    print(f"foldwise gate {gate_fw:.6f} guard_pass={g['all_guards_pass']} "
          f"outer0={g['outer0']:.4f} F3={g['gain']:+.6f}", flush=True)
    p = OUT / "v49_foldwise_bias_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
