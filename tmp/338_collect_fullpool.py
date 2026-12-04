#!/usr/bin/env python3
"""Collect UNCAPPED full-pool ModernBERT-large fold logits, honestly (no imputation).

Each campus host writes ``fullpool_oof_f{fold}.npy`` containing logits for the
rows of that utkarsh fold in ``np.where(folds == fold)[0]`` order. This script
*never* fills missing folds: with a subset present it reports a partial F1 on
the outer0 intersection of fold 0 (the pre-declared go/no-go screen); only when
all five folds exist does it assemble a full (2699, 18) CLASSES-order matrix,
save it atomically and run the canonical F1/F2/F3 guard. Local CPU only.

Usage::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/334_collect_fullpool.py \
        --folds-dir assets/inputs/fullpool_folds \
        --out assets/outputs/fullpool_oof.npy \
        --meta assets/outputs/fullpool_meta.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"


def atomic_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.npy")
    with tmp.open("wb") as fh:
        np.save(fh, arr)
    tmp.replace(path)


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.json")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--folds-dir", type=Path, default=ROOT / "assets" / "inputs" / "fullpool_folds")
    p.add_argument("--out", type=Path, default=OUT / "fullpool_oof.npy")
    p.add_argument("--meta", type=Path, default=OUT / "fullpool_meta.json")
    p.add_argument("--name", default="fullpool_mbert_large")
    args = p.parse_args(argv)

    ctx = cg.context()
    folds = ctx["folds"]
    y = ctx["y"]
    loaded: dict[int, np.ndarray] = {}
    for f in range(5):
        path = args.folds_dir / f"fullpool_oof_f{f}.npy"
        if not path.exists():
            continue
        part = np.asarray(np.load(path), dtype=float)
        rows = np.where(folds == f)[0]
        if part.shape != (len(rows), cg.K):
            raise ValueError(f"{path}: {part.shape} != {(len(rows), cg.K)}")
        if not np.isfinite(part).all():
            raise ValueError(f"{path}: non-finite logits")
        loaded[f] = part

    report: dict = {
        "signal": args.name,
        "cap": None,
        "folds_present": sorted(loaded),
        "folds_expected": list(range(5)),
        "complete": len(loaded) == 5,
        "imputation": False,
    }

    # Pre-declared fold-0 go/no-go screen: honest held-out accuracy plus the
    # outer0-guard restricted to the (small) fold0 ∩ outer0 intersection.
    if 0 in loaded:
        rows0 = np.where(folds == 0)[0]
        acc0 = float((loaded[0].argmax(1) == y[rows0]).mean())
        inter = np.intersect1d(rows0, ctx["o0"])
        f1o0 = float((loaded[0][np.searchsorted(rows0, inter)].argmax(1) == y[inter]).mean())
        report["fold0"] = {
            "held_out_accuracy": acc0,
            "rows": int(len(rows0)),
            "outer0_intersection_rows": int(len(inter)),
            "F1_outer0_intersection": f1o0,
            "go_no_go": bool(acc0 >= 0.55 and f1o0 < 0.75),
            "declared_screen": "acc>=0.55 AND F1_outer0(intersection)<0.75",
        }
        print(
            f"fold0 held-out acc={acc0:.6f}  F1_outer0∩fold0={f1o0:.6f} "
            f"(n={len(inter)})  go={report['fold0']['go_no_go']}",
            flush=True,
        )

    if len(loaded) == 5:
        full = np.full((ctx["N"], cg.K), np.nan)
        for f in range(5):
            full[np.where(folds == f)[0]] = loaded[f]
        if not np.isfinite(full).all():
            raise ValueError("full OOF matrix has non-finite rows")
        atomic_npy(args.out, full)
        base = cg.baseline(ctx)
        guard = cg.guarded_accept(full, args.name, ctx, base)
        report["guard"] = guard
        report["path"] = str(args.out)
        report["baseline_reproduced"] = base["baseline_nm"]
        print(json.dumps(guard, indent=2), flush=True)
    else:
        print(
            f"Partial OOF: {sorted(loaded)} of 5 folds present; full gate NOT run "
            "(no imputation).",
            flush=True,
        )

    atomic_json(args.meta, report)
    print(f"meta -> {args.meta}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
