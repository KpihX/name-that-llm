#!/usr/bin/env python3
"""Audit all OOF matrices for HALLEY vs CLASSES column-order mismatch.

The centered7 artifact was stored in HALLEY order but combined with CLASSES-
order base logits; permuting raised its argmax BA 0.181 -> 0.722. This screens
every (2699,18) artifact in assets/outputs by comparing argmax balanced
accuracy as-is vs after the HALLEY->CLASSES permutation, and flags any matrix
whose permuted score is materially higher. No fitting, no tuning.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/571_column_order_audit.py  # doctest: +SKIP
    FLAG foo_oof.npy as_is=0.181 permuted=0.722 delta=+0.541
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
PERM = [cg.HALLEY.index(c) for c in cg.CLASSES]


def main() -> None:
    """Screen every OOF artifact for a column-order mismatch.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ctx = cg.context()
    y = ctx["y"]
    flagged: list[dict[str, Any]] = []
    screened = 0
    for p in sorted(OUT.glob("*.npy")):
        try:
            a = np.load(p, mmap_mode="r")
            if a.shape != (ctx["N"], cg.K):
                continue
            v = np.asarray(a, dtype=np.float64)
            if not np.isfinite(v).all():
                continue
        except Exception:
            continue
        screened += 1
        as_is = float(balanced_accuracy_score(y, v.argmax(1)))
        perm = float(balanced_accuracy_score(y, v[:, PERM].argmax(1)))
        if perm - as_is > 0.02:
            flagged.append({"file": p.name, "as_is": as_is, "permuted": perm,
                            "delta": perm - as_is})
    flagged.sort(key=lambda r: r["delta"], reverse=True)
    report = {"screened": screened, "flagged": flagged}
    p = OUT / "column_order_audit_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)
    print(f"screened={screened} flagged={len(flagged)}", flush=True)
    for r in flagged[:20]:
        print(f"  {r['file']:52s} as_is={r['as_is']:.4f} perm={r['permuted']:.4f} "
              f"delta={r['delta']:+.4f}", flush=True)


if __name__ == "__main__":
    main()
