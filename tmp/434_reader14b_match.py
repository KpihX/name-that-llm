#!/usr/bin/env python3
"""Match probed Qwen3-14B pooled layers against reader14b Zt blocks.

Usage (on xssh host or locally)::

    /tmp/ntl/venv_distil/bin/python 434_reader14b_match.py 64

Prints, for each of the 8 target blocks and each pooling variant, the best-matching
model layer by mean per-row cosine similarity, plus a global one-to-one assignment.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path("/tmp/ntl/reader14b")
VARIANTS = ["masked_mean", "raw_mean", "last", "norm_masked_mean", "norm_raw_mean"]


def row_cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine for each row of two equal-shaped float matrices."""
    an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return (an * bn).sum(1)


def main() -> None:
    """Compute layer-to-block cosine matches and write a JSON report."""
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    z = np.load(ROOT / "features.npz")
    target = z["Zt"][:n].astype(np.float32).reshape(n, 8, 5120)
    tag = os.environ.get("NTL_TAG", "")
    p = np.load(ROOT / f"probe_{tag}_{n}.npz" if tag else ROOT / f"probe_{n}.npz")
    report: dict[str, object] = {"n": n, "variants": {}}
    for v in VARIANTS:
        # score[layer, block] = mean per-row cosine
        score = np.zeros((41, 8), dtype=np.float64)
        for li in range(41):
            key = f"{v}_L{li:02d}"
            if key not in p.files:
                continue
            cand = p[key].astype(np.float32).reshape(-1, 5120)[:n]
            for b in range(8):
                score[li, b] = float(row_cos(cand, target[:, b, :]).mean())
        ri, ci = linear_sum_assignment(-score)
        assign = {int(b): int(l) for l, b in zip(ri, ci)}
        top = []
        for b in range(8):
            order = np.argsort(-score[:, b])[:3]
            top.append({
                "block": b,
                "top_layers": [(int(l), round(float(score[l, b]), 5)) for l in order],
            })
        report["variants"][v] = {
            "assignment_layer_by_block": assign,
            "assignment_mean_cos": round(float(score[ri, ci].mean()), 5),
            "assignment_min_cos": round(float(score[ri, ci].min()), 5),
            "top_per_block": top,
        }
        print(f"=== {v}: assignment {assign} mean={score[ri,ci].mean():.5f}", flush=True)
        for t in top:
            print("  ", t["block"], t["top_layers"], flush=True)
    out = ROOT / f"match_{tag}_{n}.json" if tag else ROOT / f"match_{n}.json"
    t = out.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2))
    t.replace(out)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
