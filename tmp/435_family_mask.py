#!/usr/bin/env python3
"""Pre-declared hard/soft family mask from the novel-pool 6-way family posterior.

The 419 family head reaches 0.74 family accuracy but as a mass-preserving PRIOR
it cannot change within-family ranking (F3-negative). A structurally different
use is to MASK non-predicted families: for each row, scale logits of models
outside the argmax family (hard) or all families by their posterior (soft).
This is label-free at inference (the family posterior OOF is fold-held) and was
never tested on the frozen 18-way base stack. Pre-declared strength grid.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/435_family_mask.py  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

STRENGTHS = (0.10, 0.25, 0.50, 1.00)
FAM_OF = {
    "claude": ("claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"),
    "gemini": ("gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"),
    "glm": ("glm-5.3", "glm-5.3-flash"),
    "gpt": ("gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"),
    "kimi": ("kimi-k3",),
    "qwen": ("qwen3.8-max",),
}
FAMS = ("claude", "gemini", "glm", "gpt", "kimi", "qwen")
MASK = np.array([[c in FAM_OF[f] for c in cg.CLASSES] for f in FAMS], dtype=bool)


def atomic(obj: dict[str, Any]) -> None:
    """Persist the report atomically.

    Args:
        obj: result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "family_mask_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Gate hard and soft family-mask variants of the base stack.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError("REF drift")
    q = np.load(OUT / "419_family_q_novel_only.npy")  # (2699,6) fold-held family log-probs
    assert q.shape == (ctx["N"], 6) and np.isfinite(q).all()
    z = base["base_reference"]
    report: dict[str, Any] = {"ref": cg.REF, "cells": {}}
    fam_pred = q.argmax(1)
    for s in STRENGTHS:
        # hard mask: subtract s from all logits of non-top families
        hard = z.copy()
        for i in range(ctx["N"]):
            hard[i, ~MASK[fam_pred[i]]] -= s
        gh = cg.guarded_accept(hard, f"hard_mask_{s}", ctx, base)
        report["cells"][f"hard_{s}"] = gh
        print(f"hard {s:.2f} outer0 {gh['outer0']:.4f} corr {gh['corr']:.4f} gain {gh['gain']:+.6f} pass {gh['all_guards_pass']}", flush=True)
        # soft mask: add s * log family posterior broadcast to each family's models
        soft = z.copy()
        for f in range(6):
            soft[:, MASK[f]] += s * q[:, f:f + 1]
        gs = cg.guarded_accept(soft, f"soft_mask_{s}", ctx, base)
        report["cells"][f"soft_{s}"] = gs
        print(f"soft {s:.2f} outer0 {gs['outer0']:.4f} corr {gs['corr']:.4f} gain {gs['gain']:+.6f} pass {gs['all_guards_pass']}", flush=True)
    report["passing"] = [k for k, v in report["cells"].items() if v["all_guards_pass"]]
    atomic(report)
    print("PASSING", report["passing"])


if __name__ == "__main__":
    main()
