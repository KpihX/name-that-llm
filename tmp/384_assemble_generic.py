#!/usr/bin/env python3
"""Generic atomic 5-fold OOF assembler + canonical guard for a new signal family.

Usage::

    .venv/bin/python tmp/384_assemble_generic.py --prefix minilm --name minilm

Reads ``assets/outputs/<prefix>_oof_f{0..4}.npy`` (each from a different
fold-held xssh run), verifies row counts/shape/finiteness against the canonical
context, writes ``assets/outputs/<prefix>_oof.npy`` atomically, and reports
``cg.guarded_accept`` (F1/F2/F3). Missing folds abort loudly — no imputation.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('g', 'tmp/384_assemble_generic.py')  # doctest: +SKIP
"""

from __future__ import annotations

import argparse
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


def main(argv: list[str] | None = None) -> int:
    """Assemble the five folds and persist the atomic guard report.

    Args:
        argv: CLI args with ``--prefix`` and ``--name``.

    Returns:
        Process exit code.

    Examples::

        >>> main(['--prefix', 'minilm', '--name', 'minilm'])  # doctest: +SKIP
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args(argv)
    ctx = cg.context()
    full = np.full((ctx["N"], cg.K), np.nan)
    stats: dict[str, Any] = {}
    missing: list[int] = []
    for f in range(5):
        p = OUT / f"{args.prefix}_oof_f{f}.npy"
        if not p.exists():
            missing.append(f)
            continue
        a = np.asarray(np.load(p), dtype=float)
        rows = np.where(ctx["folds"] == f)[0]
        if a.shape != (len(rows), cg.K) or not np.isfinite(a).all():
            raise RuntimeError(f"fold{f}: bad shape {a.shape} or non-finite")
        stats[f"fold{f}"] = {
            "rows": len(rows),
            "acc": float((a.argmax(1) == ctx["y"][rows]).mean()),
            "uniq_argmax": int(np.unique(a.argmax(1)).size),
        }
        full[rows] = a
    if missing:
        raise FileNotFoundError(f"{args.prefix}: missing folds {missing}")
    if not np.isfinite(full).all():
        raise RuntimeError("assembled matrix has gaps")
    dest = OUT / f"{args.prefix}_oof.npy"
    t = dest.with_suffix(".npy.tmp")
    with t.open("wb") as fh:
        np.save(fh, full)
    t.replace(dest)
    guard = cg.guarded_accept(full, args.name)
    meta = OUT / f"{args.prefix}_assembly_meta.json"
    mt = meta.with_suffix(".json.tmp")
    mt.write_text(json.dumps({"prefix": args.prefix, "folds": stats, "guard": guard}, indent=2) + "\n")
    mt.replace(meta)
    print(json.dumps({"folds": stats, "guard": guard}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    raise SystemExit(main())
