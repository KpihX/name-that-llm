#!/usr/bin/env python3
"""Pre-declared family-masked GLM marginal in the FAM+GLM combo.

The GLM marginal rule encodes the glm-5.3 vs glm-5.3-flash log-odds; applying it
to every row (as v44/v46 do) injects glm-family evidence into non-glm rows. This
tests a label-free mask: keep the GLM head's glm-class logits only where the
FROZEN BASE's predicted family is glm, and attenuate elsewhere. Pre-declared
attenuation grid {0.0, 0.25, 0.5}; full cross-fit gate with FAM.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/488_family_masked_glm.py  # doctest: +SKIP
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parents[1] / "assets" / "outputs"
ATTEN = (0.0, 0.25, 0.5)
GLM_IDX = [9, 10]  # glm-5.3, glm-5.3-flash in cg.CLASSES order


def main() -> None:
    """Run the pre-declared family-mask grid.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ctx = cg.context()
    base = cg.baseline(ctx)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    basefam = base["base_reference"].argmax(1)
    is_glm = np.isin(basefam, GLM_IDX)
    for att in ATTEN:
        masked = glm.copy()
        # On non-glm rows, attenuate the GLM head's glm-class evidence.
        # Use boolean row mask directly (fancy indexing would copy and no-op).
        rows = np.where(~is_glm)[0]
        masked[np.ix_(rows, GLM_IDX)] = att * masked[np.ix_(rows, GLM_IDX)]
        trial = dict(base["signals"])
        trial["FAM"], trial["GLMmask"] = fam, masked
        gate, _ = cg.gate_nm(trial, ctx)
        g = cg.guarded_accept(masked, f"glmmask{att}", ctx, base)
        print(f"att={att} gate={gate:.6f} gain={gate - cg.REF:+.6f} "
              f"F1={g['F1']} F2={g['F2']} F3={g['F3']} outer0={g['outer0']:.4f}", flush=True)


if __name__ == "__main__":
    main()
