#!/usr/bin/env python3
"""exp523 pre-declared combo test: retrieval signals + FAM + GLM on frozen base.

Mirrors tmp/486_combo_search.py / tmp/517_combo.py exactly (cross-fitted gate_nm,
weights fit on 4 folds, scored on the 5th).  The MANDATORY control is
FAM+GLM = 0.768474711; a candidate is only useful if it beats that control, not
merely the frozen REF 0.743654553.  No tuning on outer0.

Examples::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/523_combo.py \
        --out assets/outputs/knnretr_combo_meta.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

CONTROL = 0.768474711  # FAM+GLM, reproduced every session (tmp/486/517/518)
CANDIDATES = [
    "knnretr_raw_k5",
    "knnretr_raw_k20",
    "knnretr_fam_k5",
    "knnretr_fam_k20",
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT / "knnretr_combo_meta.json")
    args = ap.parse_args(argv)
    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError("REF drift")
    available: dict[str, np.ndarray] = {}
    for name, fn in (("FAM", "famspec_center_k100_oof.npy"),
                     ("GLM", "glm_marginal_0.50_oof.npy"),
                     *[(n, f"{n}_oof.npy") for n in CANDIDATES]):
        p = OUT / fn
        if not p.exists():
            print(f"MISSING {name}: {fn}", flush=True)
            continue
        arr = np.load(p)
        if arr.shape != (ctx["N"], cg.K) or not np.isfinite(arr).all():
            raise RuntimeError(f"bad combo input {name}: {arr.shape}")
        available[name] = cg.normz(arr)
    if "FAM" not in available or "GLM" not in available:
        raise RuntimeError("mandatory FAM/GLM controls missing")

    def score(combo: tuple[str, ...]) -> dict[str, Any]:
        trial = dict(base["signals"])
        trial.update({k: available[k] for k in combo})
        gate, _ = cg.gate_nm(trial, ctx)
        cand = np.mean([available[k] for k in combo], axis=0)
        outer0 = float((cand[ctx["m0"]].argmax(1) == ctx["y"][ctx["m0"]]).mean())
        corr = float(np.corrcoef(cand.ravel(), base["base_reference"].ravel())[0, 1])
        return {
            "combo": list(combo),
            "gate": float(gate),
            "gain_vs_ref": float(gate - cg.REF),
            "outer0": outer0,
            "corr": corr,
            "F1": bool(outer0 < 0.75),
            "F2": bool(corr < 0.88),
            "F3": bool(gate - cg.REF > 0.005),
        }

    results: list[dict[str, Any]] = []
    control = score(("FAM", "GLM"))
    if abs(control["gate"] - CONTROL) > 1e-6:
        raise RuntimeError(f"FAM+GLM control drift: {control['gate']} != {CONTROL}")
    print("CONTROL FAM+GLM", f"gate={control['gate']:.9f}", flush=True)
    for name in CANDIDATES:
        if name not in available:
            continue
        for combo in ((name,), ("FAM", name), ("GLM", name), ("FAM", "GLM", name)):
            row = score(combo)
            row["delta_vs_control"] = float(row["gate"] - control["gate"])
            results.append(row)
            print("+".join(combo), f"gate={row['gate']:.9f}",
                  f"gain_vs_ref={row['gain_vs_ref']:+.6f}",
                  f"delta_vs_control={row['delta_vs_control']:+.6f}",
                  f"outer0={row['outer0']:.4f}", f"corr={row['corr']:.4f}",
                  "REF_PASS" if (row["F1"] and row["F2"] and row["F3"]) else "REF_fail",
                  flush=True)
    report = {
        "ref": cg.REF,
        "control": control,
        "control_expected": CONTROL,
        "elapsed_s": round(time.time() - t0, 1),
        "results": results,
        "beats_control": [r["combo"] for r in results if r["delta_vs_control"] > 0.005],
    }
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, args.out)
    print("BEATS_CONTROL:", report["beats_control"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
