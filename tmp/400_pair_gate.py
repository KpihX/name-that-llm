#!/usr/bin/env python3
"""Gate the untested pair q8native24_plain + pb115_mlp inside the 12-signal base.

Both individually fail F3 (q8native +0.004212, mlp +0.004658). This tests
whether their near-miss orthogonal deltas combine to a passing F3. Uses the
canonical gate's own normz/gate_nm, no new machinery, no eval tuning.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402


def main() -> None:
    ctx = cg.context()
    base = cg.baseline(ctx)
    bz = dict(base["signals"])
    ref = base["baseline_nm"]

    a = cg.normz(np.load(ROOT / "assets/outputs/q8native24_plain_oof.npy").astype(float))
    b = cg.normz(np.load(ROOT / "assets/outputs/pb115_mlp_oof.npy").astype(float))
    print("REF", ref)
    for label, extra in [
        ("q8n_only", {"C_Q": a}),
        ("mlp_only", {"C_M": b}),
        ("pair", {"C_Q": a, "C_M": b}),
    ]:
        trial = dict(bz)
        trial.update(extra)
        g, _ = cg.gate_nm(trial, ctx)
        print(label, "gate", round(g, 6), "gain", round(g - ref, 6),
              "F3_PASS" if g - ref > 0.005 else "F3_FAIL")


if __name__ == "__main__":
    main()
