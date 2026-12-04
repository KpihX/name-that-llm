#!/usr/bin/env python3
"""Pre-declared deployable combination search over guard-passing OOF heads.

v46 submitted famspec_center_k100 (gate 0.757899). Several other heads pass the
F1/F2/F3 guards individually (centered LDA, centered HGB, MLP64, glm marginal,
q14b). This script tests every singleton and a pre-declared set of pairs/triples
on top of the frozen 12-signal base, using the canonical cross-fitted gate_nm
(weights fit on 4 folds, scored on the 5th — no eval-fold touch). Reports the
highest gate plus F1 outer0/corr so the blocking guard is applied verbatim.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/486_combo_search.py  # doctest: +SKIP
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
FILES = {
    "FAM": "famspec_center_k100_oof.npy",
    "LDA": "482_cent_lda_oof.npy",
    "HGB": "432_hgb_l31_ck150_oof.npy",
    "MLP": "433_mlp64_oof.npy",
    "GLM": "glm_marginal_0.50_oof.npy",
    "Q14": "q14b_final_e2_classes_oof.npy",
    "QEM": "qwen3emb_center_k100_oof.npy",
}


def atomic(obj: dict[str, Any]) -> None:
    """Persist the report atomically.

    Args:
        obj: result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "combo_search_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Run the pre-declared combination search.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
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
    combos: list[tuple[str, ...]] = [(k,) for k in available]
    combos += list(itertools.combinations(sorted(available), 2))
    combos += list(itertools.combinations([k for k in ("FAM", "GLM", "HGB", "LDA", "MLP") if k in available], 3))
    for combo in combos:
        trial = dict(base["signals"])
        trial.update({k: available[k] for k in combo})
        try:
            gate, _ = cg.gate_nm(trial, ctx)
        except Exception as exc:  # noqa: BLE001 - log and continue on any optimizer failure
            print(f"{combo}: ERROR {type(exc).__name__}", flush=True)
            continue
        delta = gate - cg.REF
        # F1/F2 exactly mirror guarded_accept: the CANDIDATE alone on outer0,
        # where a multi-head combo is the equal-weight z-sum of its heads.
        cand = np.mean([available[k] for k in combo], axis=0)
        outer0 = float((cand[ctx["m0"]].argmax(1) == ctx["y"][ctx["m0"]]).mean())
        corr = float(np.corrcoef(cand.ravel(), base["base_reference"].ravel())[0, 1])
        row = {
            "combo": list(combo),
            "gate": float(gate),
            "gain": float(delta),
            "outer0": outer0,
            "corr": corr,
            "F1": bool(outer0 < 0.75),
            "F2": bool(corr < 0.88),
            "F3": bool(delta > 0.005),
        }
        results.append(row)
        print("+".join(combo), f"gate={gate:.6f}", f"gain={delta:+.6f}",
              f"outer0={outer0:.4f}", f"corr={corr:.4f}",
              "PASS" if (row["F1"] and row["F2"] and row["F3"]) else "fail", flush=True)

    results.sort(key=lambda r: r["gate"], reverse=True)
    passing = [r for r in results if r["F1"] and r["F2"] and r["F3"]]
    report = {
        "ref": cg.REF,
        "elapsed_s": round(time.time() - t0, 1),
        "top": results[:15],
        "best_passing": passing[0] if passing else None,
        "n_tested": len(results),
        "all": results,
    }
    atomic(report)


if __name__ == "__main__":
    main()
