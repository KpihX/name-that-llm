#!/usr/bin/env python3
"""Pre-declared nearest-class-prototype readout on the 12-signal stack logits.

exp515 tested prototypes on centered PB-115 features (weak). This tests the
same generative readout on the full stack's OOF logits (`oof_stack_logits.npy`,
closer to the kernel's base geometry). Per-class mean of z-scored stack logits,
negative squared distance as logits; fold-held with fit-fold prototypes only.
Pre-declared scale grid; canonical guard + FAM+GLM combo.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/538_stack_prototype.py  # doctest: +SKIP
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
SCALES = (0.5, 1.0, 2.0)


def main() -> None:
    """Fit stack-logit prototypes and gate.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ctx = cg.context()
    base = cg.baseline(ctx)
    X = cg.normz(np.load(OUT / "oof_stack_logits.npy"))
    y, folds = ctx["y"], ctx["folds"]
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    report: dict[str, Any] = {}
    for s in SCALES:
        logp = np.zeros((ctx["N"], cg.K), dtype=float)
        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]
            proto = np.stack([X[tr][y[tr] == c].mean(0) for c in range(cg.K)])
            d2 = ((X[te][:, None, :] - proto[None, :, :]) ** 2).sum(2)
            ll = -s * d2
            m = ll.max(1, keepdims=True)
            logp[te] = ll - m - np.log(np.exp(ll - m).sum(1, keepdims=True))
        g = cg.guarded_accept(logp, f"stackproto{s}", ctx, base)
        trial = dict(base["signals"])
        trial["FAM"], trial["GLM"], trial["P"] = fam, glm, cg.normz(logp)
        combo, _ = cg.gate_nm(trial, ctx)
        key = f"s{s}"
        report[key] = {"guard": g, "combo": float(combo)}
        print(f"{key}: outer0={g['outer0']:.4f} corr={g['corr']:.4f} gate={g['gate']:.6f} "
              f"gain={g['gain']:+.6f} F3={g['F3']} combo={combo:.6f}", flush=True)
    p = OUT / "stack_prototype_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
