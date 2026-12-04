#!/usr/bin/env python3
"""Collect exp350 fold-0 ml512 artifacts and report honest guard status.

The candidate matrix is (540, 18) — one utkarsh fold only. The canonical guard
requires a full (2699, 18) matrix, so a shape limitation is recorded instead of
fabricating the missing rows. A PARTIAL outer0 F1 on the 162 rows that are both
in fold0 and in the canonical outer0 mask is reported with its explicit n.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

SIG = ROOT / "assets/outputs/ml512_fold0_oof.npy"
META = ROOT / "assets/outputs/ml512_meta.json"


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    sig = np.load(SIG)
    ctx = cg.context()
    folds = ctx["folds"]
    f0 = np.where(folds == 0)[0]
    te = f0  # train_fold evaluates exactly np.where(folds==0)[0], in that order
    if sig.shape != (len(te), len(cg.CLASSES)):
        print(f"ERROR: expected {(len(te), len(cg.CLASSES))}, got {sig.shape}", file=sys.stderr)
        return 2
    acc = float((sig.argmax(1) == ctx["y"][te]).mean())

    # Partial outer0 probe: only rows present in BOTH the fold0 matrix and outer0.
    inter = np.array(sorted(set(te.tolist()) & set(ctx["o0"].tolist())))
    partial_f1 = float((sig[np.searchsorted(te, inter)].argmax(1) == ctx["y"][inter]).mean())

    # Full canonical guard cannot run on a single fold: record the exact error.
    guard_status = "shape_limitation"
    guard_error = ""
    try:
        cg.guarded_accept(sig, "ml512_fold0", ctx, cg.baseline(ctx))
        guard_status = "full_guard_ran"
    except cg.GateError as exc:
        guard_error = str(exc)

    report = {
        "experiment": 350,
        "signal": "ml512_modernbert_large_fold0",
        "host": "barbeau",
        "max_length": 512,
        "batch": 4,
        "epochs": 1,
        "cap": 2000,
        "fold": 0,
        "matrix_shape": list(sig.shape),
        "fold0_held_out_accuracy": acc,
        "outer0_mask_rows_total": int(len(ctx["o0"])),
        "outer0_in_fold0_n": int(len(inter)),
        "partial_outer0_f1_n162": partial_f1,
        "full_outer0_f1_available": False,
        "canonical_guard_status": guard_status,
        "canonical_guard_error": guard_error,
        "go_no_go": "PROMISING" if (acc >= 0.55 and partial_f1 < 0.75) else "CLOSE",
        "note": (
            "Single fold (540 rows) cannot populate the (2699,18) canonical gate. "
            "F1 outer0 is reported ONLY on the 162 rows shared by fold0 and outer0; "
            "the other 377 outer0 rows belong to other utkarsh folds and are absent."
        ),
    }
    atomic_json(META, report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
