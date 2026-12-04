#!/usr/bin/env python3
"""exp516 pre-declared combo test: prompt-adversarial signal with FAM + GLM.

Uses the verbatim cross-fitted ``canonical_gate.gate_nm`` protocol from
tmp/486_combo_search.py: weights fit on 4 folds, scored on the 5th, TS pinned
at 0.45. Only the pre-declared combos below are evaluated; no selection on
outer0. Reports F1/F2/F3 exactly as ``guarded_accept`` does.

Examples::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/516_promptadv_combo.py
"""

from __future__ import annotations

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

FILES = {
    "FAM": "famspec_center_k100_oof.npy",
    "GLM": "glm_marginal_0.50_oof.npy",
    "PA": "promptadv_oof.npy",
}
# Controls WITHOUT PA are mandatory: a gain vs REF is not evidence that PA adds
# anything over the already-deployable FAM+GLM combination (STATE: 0.768475).
COMBOS = [
    ("PA",), ("FAM",), ("GLM",), ("FAM", "GLM"),
    ("PA", "FAM"), ("PA", "GLM"), ("PA", "FAM", "GLM"),
]


def main() -> None:
    """Run the four pre-declared combinations and persist the report."""
    t0 = time.time()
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
    print("available:", sorted(available), flush=True)
    results: list[dict[str, Any]] = []
    for combo in COMBOS:
        if not all(k in available for k in combo):
            print("SKIP", combo, flush=True)
            continue
        trial = dict(base["signals"])
        trial.update({k: available[k] for k in combo})
        gate, _ = cg.gate_nm(trial, ctx)
        delta = gate - cg.REF
        cand = np.mean([available[k] for k in combo], axis=0)
        outer0 = float((cand[ctx["m0"]].argmax(1) == ctx["y"][ctx["m0"]]).mean())
        corr = float(np.corrcoef(cand.ravel(), base["base_reference"].ravel())[0, 1])
        row = {
            "combo": list(combo), "gate": float(gate), "gain": float(delta),
            "outer0": outer0, "corr": corr,
            "F1": bool(outer0 < 0.75), "F2": bool(corr < 0.88),
            "F3": bool(delta > 0.005),
            "all_guards_pass": bool(outer0 < 0.75 and corr < 0.88 and delta > 0.005),
        }
        results.append(row)
        print("+".join(combo), f"gate={gate:.6f}", f"gain={delta:+.6f}",
              f"outer0={outer0:.4f}", f"corr={corr:.4f}",
              "PASS" if row["all_guards_pass"] else "fail", flush=True)
    by_combo = {tuple(r["combo"]): r["gate"] for r in results}
    trio = by_combo.get(("PA", "FAM", "GLM"))
    control = by_combo.get(("FAM", "GLM"))
    report = {
        "experiment": "exp516 prompt-adversarial GRL", "ref": cg.REF,
        "elapsed_s": round(time.time() - t0, 1), "results": results,
        "fam_glm_control": control,
        "pair_with_pa": trio,
        "pa_increment_over_fam_glm": (trio - control) if (trio is not None and control is not None) else None,
        "best_passing": max((r for r in results if r["all_guards_pass"]),
                            key=lambda r: r["gate"], default=None),
    }
    path = OUT / "promptadv_combo_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(path)
    print(f"DONE -> {path}", flush=True)


if __name__ == "__main__":
    main()
