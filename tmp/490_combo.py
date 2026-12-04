#!/usr/bin/env python3
"""exp490 pre-declared combo test: famtrip with famspec + GLM on the frozen base.

Mirrors tmp/486_combo_search.py exactly (cross-fitted gate_nm, weights fit on 4
folds and scored on the 5th), restricted to the three guard-passing heads named
in the brief.  No tuning on outer0 beyond the verbatim F1/F2 guard.

Examples::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/490_combo.py --out assets/outputs/famtrip_combo_meta.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
import sys  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

FILES = {
    "FAM": "famspec_center_k100_oof.npy",
    "GLM": "glm_marginal_0.50_oof.npy",
    "FTR": "famtrip_oof.npy",
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT / "famtrip_combo_meta.json")
    args = ap.parse_args(argv)
    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError("REF drift")
    available: dict[str, np.ndarray] = {}
    for name, fn in FILES.items():
        p = OUT / fn
        arr = np.load(p)
        if arr.shape != (ctx["N"], cg.K) or not np.isfinite(arr).all():
            raise RuntimeError(f"bad combo input {name}: {arr.shape}")
        available[name] = cg.normz(arr)

    combos: list[tuple[str, ...]] = [(k,) for k in sorted(available)]
    combos += list(itertools.combinations(sorted(available), 2))
    combos += [tuple(sorted(available))]
    results: list[dict[str, Any]] = []
    for combo in combos:
        trial = dict(base["signals"])
        trial.update({k: available[k] for k in combo})
        gate, _ = cg.gate_nm(trial, ctx)
        delta = gate - cg.REF
        cand = np.mean([available[k] for k in combo], axis=0)
        outer0 = float((cand[ctx["m0"]].argmax(1) == ctx["y"][ctx["m0"]]).mean())
        corr = float(np.corrcoef(cand.ravel(), base["base_reference"].ravel())[0, 1])
        row = {"combo": list(combo), "gate": float(gate), "gain": float(delta),
               "outer0": outer0, "corr": corr,
               "F1": bool(outer0 < 0.75), "F2": bool(corr < 0.88), "F3": bool(delta > 0.005)}
        results.append(row)
        print("+".join(combo), f"gate={gate:.6f}", f"gain={delta:+.6f}",
              f"outer0={outer0:.4f}", f"corr={corr:.4f}",
              "PASS" if (row["F1"] and row["F2"] and row["F3"]) else "fail", flush=True)

    results.sort(key=lambda r: r["gate"], reverse=True)
    passing = [r for r in results if r["F1"] and r["F2"] and r["F3"]]
    report = {"ref": cg.REF, "elapsed_s": round(time.time() - t0, 1),
              "best_passing": passing[0] if passing else None, "all": results}
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, args.out)
    print("BEST_PASSING:", json.dumps(report["best_passing"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
