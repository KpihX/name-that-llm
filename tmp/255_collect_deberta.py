#!/usr/bin/env python3
"""Assemble fold-wise DeBERTa OOF logits and validate them on the canonical gate.

Each campus host writes ``deberta_pool_oof_f{fold}.npy`` containing logits for
the rows of that utkarsh fold in ``np.where(folds == fold)[0]`` order. This
script scatters them into a full (2699, 18) CLASSES-order matrix, runs the
F1/F2/F3 guard, and tests pre-declared PB115 combinations in-fold plus the
prompt-disjoint outer1-4 check. Run with OMP_NUM_THREADS=1 on the local box.

Usage::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/255_collect_deberta.py \
        --folds-dir assets/inputs/deberta_pool \
        --out assets/outputs/deberta_pool_oof_logits.npy

Examples (API)::

    >>> assemble(Path('assets/inputs/deberta_pool')).shape
    (2699, 18)
    >>> np.isfinite(assemble(Path('assets/inputs/deberta_pool'))).all()
    True
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"


def _load(name: str, filename: str):
    """Import a numbered tmp script by filename.

    Args:
        name: alias for the loaded module.
        filename: script name inside ``tmp/``.

    Returns:
        Imported module object.

    Examples::

        >>> _load('sc', '250_signal_combo.py').__name__
        'sc'
        >>> hasattr(_load('ms', '246_candidate_multisplit.py'), 'score_outer')
        True
    """
    spec = importlib.util.spec_from_file_location(name, ROOT / "tmp" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def assemble(folds_dir: Path) -> np.ndarray:
    """Scatter five fold logit files into one aligned (2699, 18) matrix.

    Args:
        folds_dir: directory holding ``deberta_pool_oof_f0.npy`` .. ``f4.npy``.

    Returns:
        Finite logit matrix in train row order, CLASSES column order.

    Examples::

        >>> assemble(Path('assets/inputs/deberta_pool')).shape
        (2699, 18)
        >>> bool(np.isfinite(assemble(Path('assets/inputs/deberta_pool'))).all())
        True
    """
    ctx = cg.context()
    folds = ctx["folds"]
    full = np.full((ctx["N"], cg.K), np.nan)
    for f in range(5):
        path = folds_dir / f"deberta_pool_oof_f{f}.npy"
        part = np.asarray(np.load(path), dtype=float)
        rows = np.where(folds == f)[0]
        if part.shape != (len(rows), cg.K):
            raise ValueError(f"{path}: {part.shape} != {(len(rows), cg.K)}")
        full[rows] = part
    if not np.isfinite(full).all():
        raise ValueError("DeBERTa OOF coverage incomplete or non-finite")
    return full


def main(argv: list[str] | None = None) -> int:
    """CLI: assemble, guard-check and validate DeBERTa with PB115.

    Args:
        argv: optional args with ``--folds-dir``, ``--out`` and ``--meta``.

    Returns:
        0 on success, 2 on data error.

    Examples::

        >>> main(['--folds-dir', 'assets/inputs/deberta_pool'])
        0
        >>> main(['--help'])
        0
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--folds-dir", type=Path, default=ROOT / "assets" / "inputs" / "deberta_pool")
    p.add_argument("--out", type=Path, default=OUT / "deberta_pool_oof_logits.npy")
    p.add_argument("--meta", type=Path, default=OUT / "deberta_pool_guard_meta.json")
    args = p.parse_args(argv)

    try:
        mat = assemble(args.folds_dir)
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    tmp = args.out.with_name(f"{args.out.stem}.atomic.npy")
    with tmp.open("wb") as fh:
        np.save(fh, mat)
    tmp.replace(args.out)

    ctx = cg.context()
    base = cg.base_z(ctx)
    guard = cg.guarded_accept(mat, "deberta_pool", ctx)
    sc = _load("sc", "250_signal_combo.py")
    cands = sc.load_candidates()
    cands["deberta"] = cg.normz(mat)
    combos = {
        "deberta_only": ["deberta"],
        "pb115+deberta": ["pb115", "deberta"],
        "pb115+e2+p2x_g1+deberta": ["pb115", "e2", "p2x_g1", "deberta"],
        "pb115+lo+lg+e2+p2x_g1+deberta": ["pb115", "lo", "lg", "e2", "p2x_g1", "deberta"],
    }
    gates = {}
    for label, names in combos.items():
        Z = dict(base)
        for n in names:
            Z[n] = cands[n]
        score, folds = cg.gate_nm(Z, ctx)
        gates[label] = {"signals": names, "gate": score, "gain": score - cg.REF, "per_fold": folds}
        print(f"{label:36s} gate={score:.6f} gain={score - cg.REF:+.6f}", flush=True)

    ms = _load("ms", "246_candidate_multisplit.py")
    outer = {}
    for label in ("pb115+deberta", "pb115+e2+p2x_g1+deberta"):
        names = gates[label]["signals"]
        per = {}
        for name in ("outer1", "outer2", "outer3", "outer4"):
            per[name] = ms.score_outer(
                base, ctx, ms.outer_rows(ctx, name), [cands[n] for n in names]
            )
        scores = [v["candidate"] for v in per.values()]
        outer[label] = {
            "mean": float(np.mean(scores)),
            "min": float(np.min(scores)),
            "npass": int(sum(v["npass"] for v in per.values())),
            "per_fold": per,
        }
        print(
            f"{label:36s} outer_mean={outer[label]['mean']:.6f} npass={outer[label]['npass']}/4",
            flush=True,
        )

    report = {"guard": guard, "gates": gates, "prompt_disjoint": outer, "path": str(args.out)}
    tmpj = args.meta.with_name(f"{args.meta.stem}.atomic.json")
    tmpj.write_text(json.dumps(report, indent=2) + "\n")
    tmpj.replace(args.meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
