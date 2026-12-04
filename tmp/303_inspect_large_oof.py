#!/usr/bin/env python3
"""Inspect the two previously size-excluded OOF npz files (no decoding, no fitting)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = (
    ROOT / "assets/inputs/new_oof5/lightning_large/name-that-llm-artifacts/ntl-oof-validation-cache"
)

for name in ("diverse_oof.npz", "finetuned_oof.npz"):
    p = BASE / name
    print(f"\n=== {name} ({p.stat().st_size} bytes) ===")
    z = np.load(p, allow_pickle=True)
    for k in z.files:
        a = z[k]
        print(f"  {k}: shape={a.shape} dtype={a.dtype}", end="")
        if a.dtype == object and a.ndim <= 1 and a.size <= 30:
            print(f" value={a.tolist()}")
        elif np.issubdtype(a.dtype, np.number) and a.size <= 40:
            print(f" value={np.asarray(a).ravel().tolist()[:40]}")
        elif np.issubdtype(a.dtype, np.number):
            f = np.asarray(a, dtype=float)
            print(
                f" finite={np.isfinite(f).all()} "
                f"min={np.nanmin(f):.6g} max={np.nanmax(f):.6g} "
                f"mean={np.nanmean(f):.6g}"
            )
        else:
            print()
