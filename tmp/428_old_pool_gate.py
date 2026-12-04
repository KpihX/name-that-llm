#!/usr/bin/env python3
"""Canonical gate + stability report for the post-hoc old-pool control arm.

PURPOSE
-------
Score the ``old_pool_control`` OOF produced by tmp/427 under the SAME exact
protocol as tmp/411 (REF reproduction, F1/F2/F3 guarded_accept, five seed
blocks, prompt-disjoint outer1-4, five pre-declared combinations, winners).
Reporting is prioritized for this arm because it needs no new Kaggle dataset.

ARGS
----
  --oof-dir  directory holding old_pool_control_oof.npy / _train_meta.json
  --out      atomic JSON report destination

RETURN
------
Atomic JSON meta with guard, per-block/outer means, winners, honest verdict.

EXAMPLES
--------
    OMP_NUM_THREADS=1 .venv/bin/python tmp/428_old_pool_gate.py \\
      --oof-dir assets/outputs --out assets/outputs/427_old_pool_control_gate_meta.json

    .venv/bin/python tmp/428_old_pool_gate.py --help
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tmp"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
REF = 0.7436545527933395
LEDGER_BASELINE_CV = 0.751648
ARM = "old_pool_control"


def main(argv: list[str] | None = None) -> int:
    """Score the old-pool control and persist an atomic report.

    Args:
        argv: optional CLI args.

    Returns:
        0 on success, 2 on REF drift or bad artifact.

    Examples::

        >>> main(['--oof-dir', 'assets/outputs'])  # doctest: +SKIP
        0
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--oof-dir", type=Path, default=OUT)
    ap.add_argument("--out", type=Path, default=OUT / "427_old_pool_control_gate_meta.json")
    args = ap.parse_args(argv)
    t0 = time.time()

    m411 = sys.modules.get("m411_428")
    if m411 is None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("m411_428", ROOT / "tmp" / "411_novel_pool_gate.py")
        if spec is None or spec.loader is None:
            raise RuntimeError("cannot import tmp/411_novel_pool_gate.py")
        m411 = importlib.util.module_from_spec(spec)
        sys.modules["m411_428"] = m411
        spec.loader.exec_module(m411)
    r323 = m411.load_mod("r323_428", "323_fresh_stable_gate.py")
    r257 = m411.load_mod("r257_428", "257_pb115_inferred_groups.py")
    r246 = m411.load_mod("r246_428", "246_candidate_multisplit.py")
    sc = m411.load_mod("sc_428", "250_signal_combo.py")

    ctx = cg.context()
    base_result = cg.baseline(ctx)
    if abs(float(base_result["baseline_nm"]) - REF) >= 1e-9:
        print("ERROR: REF drift", file=sys.stderr)
        return 2
    print(f"REF reproduced exactly: {base_result['baseline_nm']:.16f}", flush=True)
    base = cg.base_z(ctx)
    path = args.oof_dir / f"{ARM}_oof.npy"
    arr = np.load(path)
    if arr.shape != (ctx["N"], cg.K) or not np.isfinite(arr).all():
        print(f"ERROR: bad OOF {path} {arr.shape}", file=sys.stderr)
        return 2
    meta_path = args.oof_dir / f"{ARM}_train_meta.json"
    train_meta: dict[str, Any] = (
        __import__("json").loads(meta_path.read_text()) if meta_path.exists() else {}
    )
    entry = m411.evaluate_arm(ARM, arr, ctx, base_result, base, r323, r257, r246, sc)
    entry["train_meta"] = train_meta
    g = entry["guard"]
    print(
        f"GUARD {ARM}: outer0={g['outer0']:.6f} corr={g['corr']:.6f} gate={g['gate']:.9f} "
        f"gain={g['gain']:+.9f} F1/F2/F3={g['F1']}/{g['F2']}/{g['F3']} winners={entry['winners']}",
        flush=True,
    )
    verdict: dict[str, Any] = {
        "ref": REF,
        "ledger_baseline_cv": LEDGER_BASELINE_CV,
        "all_guards_pass": bool(g["all_guards_pass"]),
        "beats_ledger_baseline_cv": bool(g["gate"] > LEDGER_BASELINE_CV),
        "stable_winners_at_0_765": entry["winners"],
        "honest_pass": bool(g["all_guards_pass"] and entry["winners"] and g["gate"] > LEDGER_BASELINE_CV),
    }
    report: dict[str, Any] = {
        "arm": ARM,
        "definition": (
            "official fit rows + 100,000 deterministic seed-42 old-open_pool rows; "
            "ZERO stage1-union/newauth novel rows; deployable with already-attached Kaggle pool"
        ),
        "protocol": "identical_to_tmp411_pre_declared_protocol",
        "oof_path": str(path),
        "entry": entry,
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 1),
    }
    m411.atomic_json(args.out, report)
    print(f"VERDICT={verdict} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    raise SystemExit(main())
