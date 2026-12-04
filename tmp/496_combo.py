#!/usr/bin/env python3
"""exp496 post-gate combo check: INST x FAM x GLM via canonical gate_nm.

Pre-declared combos only (no search over weights).  Uses the exact gate_nm
logic of tmp/486_combo_search.py: cross-fitted Nelder-Mead weights fit on 4
folds and scored on the 5th; F1/F2 computed on the candidate alone on outer0
(equal-weight z-sum for combos), exactly mirroring guarded_accept.  Any signal
with outer0 >= 0.75 is a contamination reject (exp143 pattern).

Examples::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/496_combo.py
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

FILES = {
    "INST": "insttrip_oof.npy",
    "FAM": "famspec_center_k100_oof.npy",
    "GLM": "glm_marginal_0.50_oof.npy",
}
COMBOS = [
    ("INST",),
    ("INST", "FAM"),
    ("INST", "GLM"),
    ("INST", "FAM", "GLM"),
    ("FAM", "GLM"),
    ("INST", "FAM", "GLM", "QEM"),
]


def atomic(obj: dict[str, Any], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, dest)


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError("REF drift")
    available: dict[str, np.ndarray] = {}
    for name, fn in FILES.items():
        p = OUT / fn
        if not p.exists():
            print(f"MISSING {name}: {fn}", flush=True)
            continue
        arr = np.load(p)
        if arr.shape == (ctx["N"], cg.K) and np.isfinite(arr).all():
            available[name] = cg.normz(arr)
    # Optional QEM arm (guard-passing centered embedding head) if present.
    qem = OUT / "qwen3emb_center_k100_oof.npy"
    if qem.exists():
        a = np.load(qem)
        if a.shape == (ctx["N"], cg.K) and np.isfinite(a).all():
            available["QEM"] = cg.normz(a)
    print("available:", sorted(available), flush=True)

    results: list[dict[str, Any]] = []
    for combo in COMBOS:
        if any(k not in available for k in combo):
            continue
        trial = dict(base["signals"])
        trial.update({k: available[k] for k in combo})
        gate, folds = cg.gate_nm(trial, ctx)
        cand = np.mean([available[k] for k in combo], axis=0)
        outer0 = float((cand[ctx["m0"]].argmax(1) == ctx["y"][ctx["m0"]]).mean())
        corr = float(np.corrcoef(cand.ravel(), base["base_reference"].ravel())[0, 1])
        delta = gate - cg.REF
        contaminated = bool(outer0 >= 0.75)
        row = {
            "combo": list(combo), "gate": float(gate), "gain": float(delta),
            "outer0": outer0, "corr": corr,
            "F1": bool(outer0 < 0.75), "F2": bool(corr < 0.88),
            "F3": bool(delta > 0.005),
            "contamination_reject": contaminated,
            "all_guards_pass": bool(outer0 < 0.75 and corr < 0.88 and delta > 0.005),
            "per_fold": folds,
        }
        results.append(row)
        print("+".join(combo), f"gate={gate:.6f}", f"gain={delta:+.6f}",
              f"outer0={outer0:.4f}", f"corr={corr:.4f}",
              "REJECT_CONTAM" if contaminated else
              ("PASS" if row["all_guards_pass"] else "fail"), flush=True)
    results.sort(key=lambda r: r["gate"], reverse=True)
    passing = [r for r in results if r["all_guards_pass"]]
    atomic({
        "ref": cg.REF, "combos": results,
        "best_passing": passing[0] if passing else None,
        "n_tested": len(results),
        "contamination_rejects": [r["combo"] for r in results if r["contamination_reject"]],
    }, OUT / "496_combo_meta.json")


if __name__ == "__main__":
    main()
