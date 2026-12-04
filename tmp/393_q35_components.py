#!/usr/bin/env python3
"""Sweep all 37x3 q35 component OOF matrices through the canonical gate.

Reads the q35 npz directly (the old v4 loader was broken), aligns by id, and
gates each component. Writes an atomic JSON meta so a detached run always
leaves a result even if stdout is lost. Research-only; no promotion.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/393_q35_components.py  # doctest: +SKIP
    best F3=...
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
F = Path("/tmp/opencode/q35audit/name-that-llm-artifacts/ntl-oof-q35-heads/oof_predictions.npz")


def main() -> None:
    """Gate every q35 component and persist the best F3 candidates."""
    ctx = cg.context()
    base = cg.baseline(ctx)
    d = np.load(F, allow_pickle=False)
    ids, classes = d["ids"], list(d["classes"])
    names = [str(x) for x in d["component_names"]]
    rows = np.array([ctx["id2row"].get(str(i), -1) for i in ids])
    perm = [classes.index(c) for c in cg.CLASSES]
    results: list[dict[str, object]] = []
    for ci in range(d["components"].shape[0]):
        for v in range(3):
            mat = np.zeros((ctx["N"], cg.K))
            mat[rows] = d["components"][ci, v][:, perm]
            g = cg.guarded_accept(mat, f"q35c{ci}_{v}", ctx, base)
            results.append({
                "name": f"{names[ci]}_{v}", "gain": g["gain"],
                "outer0": g["outer0"], "corr": g["corr"],
                "pass": g["all_guards_pass"],
            })
    results.sort(key=lambda r: float(r["gain"]), reverse=True)
    meta = {"best": results[:10], "n": len(results),
            "any_pass": any(r["pass"] for r in results)}
    p = OUT / "q35_components_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(meta, indent=2) + "\n")
    t.replace(p)
    print(f"n={len(meta['n'])} any_pass={meta['any_pass']}")
    for r in meta["best"][:8]:
        print(f"{r['name'][:34]:34s} F3={r['gain']:+.5f} "
              f"outer0={r['outer0']:.4f} corr={r['corr']:.3f} pass={r['pass']}")


if __name__ == "__main__":
    main()
