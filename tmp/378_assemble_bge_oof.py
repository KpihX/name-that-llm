#!/usr/bin/env python3
"""Assemble the five fold-held BGE-base OOFs and run the canonical guard.

Same atomic, no-imputation contract as ``tmp/376_assemble_qwen3emb_oof.py``:
each fold comes from a different xssh host running the proven tmp/346 recipe
with full-finetuned BAAI/bge-base-en-v1.5. Missing folds abort loudly.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('b', 'tmp/378_assemble_bge_oof.py')  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
FOLD_SOURCES = {
    0: OUT / "bge_base_oof_f0.npy",
    1: OUT / "bge_base_oof_f1.npy",
    2: OUT / "bge_base_oof_f2.npy",
    3: OUT / "bge_base_oof_f3.npy",
    4: OUT / "bge_base_oof_f4.npy",
}


def build_matrix() -> tuple[np.ndarray, dict[str, Any]]:
    """Validate and stitch the five BGE fold matrices into train row order.

    Returns:
        Tuple of ``(matrix, per_fold_stats)``; matrix is ``(2699, 18)`` finite
        log-probs in CLASSES order.

    Examples::

        >>> m, s = build_matrix()  # doctest: +SKIP
        >>> m.shape  # doctest: +SKIP
        (2699, 18)
    """
    ctx = cg.context()
    folds, y = ctx["folds"], ctx["y"]
    full = np.full((ctx["N"], cg.K), np.nan)
    stats: dict[str, Any] = {}
    missing = [f for f, p in FOLD_SOURCES.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing BGE folds: {missing}")
    for f, p in FOLD_SOURCES.items():
        a = np.asarray(np.load(p), dtype=float)
        rows = np.where(folds == f)[0]
        if a.shape != (len(rows), cg.K) or not np.isfinite(a).all():
            raise ValueError(f"fold{f}: bad shape {a.shape} or non-finite")
        acc = float((a.argmax(1) == y[rows]).mean())
        stats[f"fold{f}"] = {
            "source": str(p),
            "rows": len(rows),
            "unique_argmax_classes": int(np.unique(a.argmax(1)).size),
            "argmax_accuracy": acc,
        }
        full[rows] = a
    if not np.isfinite(full).all():
        raise ValueError("assembled matrix has gaps")
    return full, stats


def main() -> None:
    """Write the atomic OOF and its canonical-guard report.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    oof, stats = build_matrix()
    dest = OUT / "bge_base_oof.npy"
    t = dest.with_suffix(".npy.tmp")
    with t.open("wb") as fh:
        np.save(fh, oof)
    t.replace(dest)
    guard = cg.guarded_accept(oof, "bge_base")
    meta = {
        "architecture": "BAAI/bge-base-en-v1.5 full-finetune + masked-mean pool + LayerNorm + 18-way head",
        "recipe": "tmp/346 recipe, 2 epochs, cap 2000, batch 8, lr 2e-5, max_length 256, bf16, USE_HUB_KERNELS=NO",
        "folds": stats,
        "guard": guard,
        "output": str(dest),
    }
    mp = OUT / "bge_base_oof_meta.json"
    mt = mp.with_suffix(".json.tmp")
    mt.write_text(json.dumps(meta, indent=2) + "\n")
    mt.replace(mp)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
