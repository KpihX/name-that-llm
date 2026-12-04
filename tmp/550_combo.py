#!/usr/bin/env python3
"""Pre-declared combo check: does LISTWISE add decision mass to FAM+GLM / v49?

Reproduces two frozen controls exactly (FAM+GLM 0.768474710891301,
v49 global-bias 0.7709877925128384) with the canonical cross-fitted gate_nm,
then adds the new LISTWISE signal (z-scored) to each and reports the delta.
No tuning: the three new weights come from the same Nelder-Mead cross-fit.

Examples::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/550_combo.py \\
        --signal assets/outputs/listwise_oof.npy --out assets/outputs/listwise_combo_meta.json
"""

from __future__ import annotations

import argparse
import json
import os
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
FAM_GLM_REF = 0.768474710891301
V49_REF = 0.7709877925128384


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--signal", type=Path, default=OUT / "listwise_oof.npy")
    ap.add_argument("--out", type=Path, default=OUT / "listwise_combo_meta.json")
    args = ap.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError("REF drift")

    arr = np.asarray(np.load(args.signal), dtype=float)
    if arr.shape != (ctx["N"], cg.K) or not np.isfinite(arr).all():
        raise RuntimeError(f"bad signal {args.signal}: {arr.shape}")
    lis = cg.normz(arr)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))

    # frozen v49 construction (global predicted-marginal bias on GLM)
    z_ref = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * base["signals"][k]
                for k in sorted(base["signals"]))
    V = z_ref + 0.02671 * fam + 0.07963 * glm
    pc = np.bincount(V.argmax(1), minlength=cg.K).astype(float) / ctx["N"]
    bias = -np.log(np.clip(pc, 1e-4, 1)) / 2.0
    bias -= bias.mean()
    glm_b = glm + bias[None, :]

    results: dict[str, Any] = {}

    def score(names_signals: dict[str, np.ndarray], label: str) -> float:
        trial = dict(base["signals"])
        trial.update(names_signals)
        gate, _ = cg.gate_nm(trial, ctx)
        results[label] = float(gate)
        return gate

    famglm = score({"FAM": fam, "GLM": glm}, "FAM_GLM")
    v49 = score({"FAM": fam, "GLM": glm_b}, "v49")
    fg_lis = score({"FAM": fam, "GLM": glm, "LIS": lis}, "FAM_GLM_LIS")
    v49_lis = score({"FAM": fam, "GLM": glm_b, "LIS": lis}, "v49_LIS")
    lis_only = score({"LIS": lis}, "LISTWISE_only")

    report: dict[str, Any] = {
        "signal": str(args.signal),
        "controls": {"FAM_GLM": FAM_GLM_REF, "v49": V49_REF,
                     "FAM_GLM_repro": famglm, "v49_repro": v49,
                     "FAM_GLM_repro_ok": bool(abs(famglm - FAM_GLM_REF) < 1e-6),
                     "v49_repro_ok": bool(abs(v49 - V49_REF) < 1e-6)},
        "gates": results,
        "deltas": {
            "FAM_GLM_LIS_minus_FAM_GLM": float(fg_lis - famglm),
            "v49_LIS_minus_v49": float(v49_lis - v49),
            "LISTWISE_only_gain": float(lis_only - cg.REF),
        },
        "listwise_full_argmax_ba": float((arr.argmax(1) == ctx["y"]).mean()),
    }
    text = json.dumps(report, indent=2) + "\n"
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(text)
    os.replace(tmp, args.out)
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
