#!/usr/bin/env python3
"""Pre-declared confidence-gated FAM weight inside the FAM+GLM mix.

The deployed v47 uses fixed full-fit weights (FAM 0.02671, GLM 0.07963). Test a
label-free per-row modulation: scale FAM by its own family-posterior confidence
(low entropy -> more weight). FAM's 5-family structure is known from its fitted
head; no eval labels are used. Pre-declared gamma grid {0.5, 1.0, 2.0}; the
resulting row-adaptive signal is fed to the canonical blocking guard.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/493_confidence_gate.py  # doctest: +SKIP
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
GAMMAS = (0.5, 1.0, 2.0)
FAM_COLS = [
    list(range(0, 5)),    # claude
    list(range(5, 9)),    # gemini
    list(range(9, 11)),   # glm
    list(range(11, 16)),  # gpt
    list(range(16, 18)),  # kimi + qwen (other)
]


def main() -> None:
    """Score confidence-gated FAM+GLM variants.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ctx = cg.context()
    base = cg.baseline(ctx)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    # FAM family posterior: sum softmax mass inside each family's columns.
    p = softmax(fam, axis=1)
    fam_p = np.stack([p[:, cols].sum(1) for cols in FAM_COLS], axis=1)
    H = -np.sum(fam_p * np.log(np.clip(fam_p, 1e-12, 1)), axis=1)
    conf = 1.0 - H / np.log(len(FAM_COLS))
    print(f"conf mean={conf.mean():.4f} min={conf.min():.4f} max={conf.max():.4f}", flush=True)
    ref_mix = 0.02671 * fam + 0.07963 * glm
    g0 = cg.guarded_accept(ref_mix, "fixed", ctx, base)
    print(f"fixed gate={g0['gate']:.6f} gain={g0['gain']:+.6f}", flush=True)
    for gamma in GAMMAS:
        w_fam = 0.02671 * (1.0 + gamma * conf)[:, None]
        mixed = w_fam * fam + 0.07963 * glm
        g = cg.guarded_accept(mixed, f"gate{gamma}", ctx, base)
        print(f"gamma={gamma} gate={g['gate']:.6f} gain={g['gain']:+.6f} "
              f"F1={g['F1']} F2={g['F2']} F3={g['F3']} outer0={g['outer0']:.4f}", flush=True)


if __name__ == "__main__":
    main()
