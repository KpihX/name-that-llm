#!/usr/bin/env python3
"""Assemble the five fold-held Qwen3Emb-0.6B OOFs and run the canonical guard.

Each per-fold file comes from a DIFFERENT xssh host (saumon f0/f1, sole f2,
mulet f3, hibou f4) running the one recipe of tmp/346. The script never
imputes a missing fold: it reports exactly which files are absent and exits
non-zero, so no partial matrix can be mistaken for a complete OOF.

The output is a (2699, 18) log-probability matrix in canonical CLASSES order,
the exact input type expected by ``scripts/canonical_gate.py --signal``.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('a', 'tmp/376_assemble_qwen3emb_oof.py')  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
# Explicit, audited provenance. f0 uses the VALID run, not the stale diag file.
FOLD_SOURCES = {
    0: OUT / "qwen3emb06b_fold0_check.npy",
    1: OUT / "qwen3emb06b_oof_f1.npy",
    2: OUT / "qwen3emb06b_oof_f2.npy",
    3: OUT / "qwen3emb06b_oof_f3.npy",
    4: OUT / "qwen3emb06b_oof_f4.npy",
}
EXPECTED_ROWS = {0: 540, 1: 540, 2: 540, 3: 539, 4: 540}


def build_matrix() -> tuple[np.ndarray, dict[str, Any]]:
    """Validate and stitch the five fold matrices into official train row order.

    Returns:
        Tuple of ``(matrix, per_fold_stats)`` where matrix is ``(2699, 18)``
        finite log-probs in CLASSES order and stats records each fold's source,
        shape and held-out argmax accuracy.

    Examples::

        >>> m, s = build_matrix()  # doctest: +SKIP
        >>> m.shape  # doctest: +SKIP
        (2699, 18)
    """
    ctx = cg.context()
    folds = ctx["folds"]
    y = ctx["y"]
    full = np.full((ctx["N"], cg.K), np.nan)
    stats: dict[str, Any] = {}
    missing = [f for f, p in FOLD_SOURCES.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing Qwen3Emb folds: {missing}")
    for f, p in FOLD_SOURCES.items():
        a = np.asarray(np.load(p), dtype=float)
        rows = np.where(folds == f)[0]
        if a.shape != (len(rows), cg.K):
            raise ValueError(f"fold{f}: expected {(len(rows), cg.K)}, got {a.shape}")
        if not np.isfinite(a).all():
            raise ValueError(f"fold{f}: non-finite values")
        uniq = int(np.unique(a.argmax(1)).size)
        acc = float((a.argmax(1) == y[rows]).mean())
        stats[f"fold{f}"] = {
            "source": str(p),
            "rows": len(rows),
            "unique_argmax_classes": uniq,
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
    dest = OUT / "qwen3emb06b_oof.npy"
    t = dest.with_suffix(".npy.tmp")
    with t.open("wb") as fh:
        np.save(fh, oof)
    t.replace(dest)
    guard = cg.guarded_accept(oof, "qwen3emb06b")
    meta = {
        "architecture": "Qwen3-Embedding-0.6B full-finetune + masked-mean pool + LayerNorm + 18-way head",
        "recipe": "tmp/346_qwen3emb06b_fold_oof.py, 2 epochs, cap 2000, batch 8, lr 2e-5, max_length 256, bf16, eager",
        "folds": stats,
        "guard": guard,
        "output": str(dest),
    }
    mp = OUT / "qwen3emb06b_oof_meta.json"
    mt = mp.with_suffix(".json.tmp")
    mt.write_text(json.dumps(meta, indent=2) + "\n")
    mt.replace(mp)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
