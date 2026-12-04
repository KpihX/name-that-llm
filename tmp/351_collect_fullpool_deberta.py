#!/usr/bin/env python3
"""Assemble uncapped full-pool DeBERTa OOF logits and run the canonical guard.

Local orchestration only (light CPU). Each campus host writes
``fullpool_deberta_oof_f<F>.npy`` with logits for the rows of its utkarsh fold
in ``np.where(folds == F)[0]`` order. This script:

1. verifies each available fold file (shape + finiteness); NO value is imputed;
2. scatters available folds into an aligned (2699, 18) CLASSES-order matrix;
3. atomically copies it to ``assets/outputs/fullpool_deberta_oof.npy``;
4. runs ``scripts/canonical_gate.py`` plus ``guarded_accept`` and reports exact
   F1/F2/F3/gate numbers when the OOF is complete;
5. on a PARTIAL result, still reports the fold-0 held-out accuracy and the
   F1 slice on outer0 rows covered by fold 0 (no fabrication of missing rows);
6. evaluates the four PRE-DECLARED PB115 combinations used in §43/§71;
7. writes ``assets/outputs/fullpool_deberta_meta.json`` atomically.

Usage::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/351_collect_fullpool_deberta.py \
        --folds-dir assets/inputs/fullpool_deberta

Examples (API)::

    >>> assemble(Path('assets/inputs/fullpool_deberta'))[1]['complete'] in (True, False)
    True
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
PY = ROOT / ".venv" / "bin" / "python"


def _load(name: str, filename: str) -> Any:
    """Import a numbered ``tmp/`` script by filename under a module alias.

    Args:
        name: alias under ``sys.modules``.
        filename: script filename inside ``tmp/``.

    Returns:
        Imported module.

    Examples::

        >>> _load('sc_fp', '250_signal_combo.py').__name__
        'sc_fp'
    """
    spec = importlib.util.spec_from_file_location(name, ROOT / "tmp" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def assemble(folds_dir: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Scatter available fold logit files into one aligned matrix (no imputation).

    Args:
        folds_dir: directory with ``fullpool_deberta_oof_f<F>.npy`` files.

    Returns:
        ``(matrix, status)``. ``matrix`` is (2699, 18) with NaN in every row
        whose fold file is missing/malformed; ``status['complete']`` is True
        only when all five folds are finite and available.

    Examples::

        >>> mat, st = assemble(Path('assets/inputs/fullpool_deberta'))
        >>> mat.shape
        (2699, 18)
    """
    ctx = cg.context()
    folds = ctx["folds"]
    status: dict[str, Any] = {
        "complete": False,
        "expected_folds": 5,
        "available": [],
        "missing": [],
        "errors": {},
    }
    full = np.full((ctx["N"], cg.K), np.nan)
    for f in range(5):
        path = folds_dir / f"fullpool_deberta_oof_f{f}.npy"
        rows = np.where(folds == f)[0]
        if not path.exists():
            status["missing"].append(f)
            continue
        try:
            part = np.asarray(np.load(path), dtype=float)
            if part.shape != (len(rows), cg.K):
                raise ValueError(f"{path}: shape {part.shape} != {(len(rows), cg.K)}")
            if not np.isfinite(part).all():
                raise ValueError(f"{path}: non-finite logits")
        except (OSError, ValueError) as exc:
            status["errors"][str(f)] = str(exc)
            continue
        full[rows] = part
        status["available"].append(f)
    status["complete"] = len(status["available"]) == 5 and bool(np.isfinite(full).all())
    return full, status


def fold0_slice_f1(mat: np.ndarray, ctx: dict[str, Any]) -> dict[str, Any] | None:
    """Compute accuracy on the outer0 rows actually covered by fold 0.

    Args:
        mat: assembled matrix (may contain NaNs outside fold 0).
        ctx: canonical gate context.

    Returns:
        Dict with n, accuracy and coverage, or None when fold-0 logits are
        missing. This is a slice statistic, NOT the full canonical F1.

    Examples::

        >>> fold0_slice_f1(np.full((2699, 18), np.nan), cg.context()) is None
        True
    """
    folds = ctx["folds"]
    f0 = np.where(folds == 0)[0]
    sub = np.intersect1d(f0, ctx["o0"])
    if not len(sub) or not np.isfinite(mat[sub]).all():
        return None
    return {
        "n": int(len(sub)),
        "coverage_of_outer0": round(len(sub) / len(ctx["o0"]), 6),
        "accuracy": float((mat[sub].argmax(1) == ctx["y"][sub]).mean()),
        "note": "outer0 rows covered by fold 0 only; not the canonical F1",
    }


def run_cli_gate(path: Path) -> dict[str, Any] | None:
    """Run ``scripts/canonical_gate.py`` as an independent CLI subprocess.

    Args:
        path: assembled candidate ``.npy``.

    Returns:
        Parsed JSON report or None on CLI failure (never a fabricated number).

    Examples::

        >>> run_cli_gate(Path('assets/outputs/__nope__.npy')) is None
        True
    """
    out = OUT / "canonical_gate_fullpool_deberta.json"
    cmd = [
        str(PY if PY.exists() else Path(sys.executable)),
        str(ROOT / "scripts" / "canonical_gate.py"),
        "--signal", str(path),
        "--name", "fullpool_deberta",
        "--out", str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=900)
    if proc.returncode != 0:
        print(f"canonical_gate CLI failed ({proc.returncode}): {proc.stderr[:500]}", file=sys.stderr)
        return None
    return json.loads(out.read_text())


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    """Atomically write a JSON report.

    Args:
        path: destination path.
        obj: JSON-serializable object.

    Examples::

        >>> atomic_json(Path('/tmp/t351.json'), {'a': 1})
        >>> json.loads(Path('/tmp/t351.json').read_text())['a']
        1
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.json")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    """CLI: assemble, guard-check and record the full-pool DeBERTa candidate.

    Args:
        argv: optional args ``--folds-dir``, ``--out``, ``--meta``.

    Returns:
        0 on a complete candidate (regardless of guard verdict),
        3 on PARTIAL (no imputation), 2 on I/O error.

    Examples::

        >>> main(['--folds-dir', '/tmp/__no_such_dir__'])  # doctest: +SKIP
        3
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--folds-dir", type=Path, default=ROOT / "assets" / "inputs" / "fullpool_deberta")
    p.add_argument("--out", type=Path, default=OUT / "fullpool_deberta_oof.npy")
    p.add_argument("--meta", type=Path, default=OUT / "fullpool_deberta_meta.json")
    args = p.parse_args(argv)

    mat, status = assemble(args.folds_dir)
    ctx = cg.context()
    report: dict[str, Any] = {
        "signal": "fullpool_deberta",
        "model": "microsoft/deberta-v3-large",
        "config": {
            "pool": "full 226191 open-pool rows, cap=None",
            "epochs": 1,
            "batch": 8,
            "max_length": 256,
            "dtype": "fp32",
            "vram_cap_fraction": 0.80,
            "held_out": "utkarsh fold 0 pilot (30 prompts, 540 rows)",
            "strict_prompt_disjoint": True,
        },
        "folds": status,
        "reference": cg.REF,
    }

    # Always persist the honest (possibly NaN-padded) matrix; no imputation.
    tmp = args.out.with_name(f"{args.out.stem}.atomic.npy")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("wb") as fh:
        np.save(fh, mat)
    tmp.replace(args.out)
    report["path"] = str(args.out)

    fold_metas: dict[str, Any] = {}
    for f in status["available"]:
        mp = args.folds_dir / f"fullpool_deberta_f{f}_meta.json"
        if mp.exists():
            fold_metas[str(f)] = json.loads(mp.read_text())
    report["fold_metas"] = fold_metas
    report["fold0_slice_f1"] = fold0_slice_f1(mat, ctx)

    if not status["complete"]:
        report["verdict"] = "PARTIAL_NO_IMPUTATION"
        report["guard"] = None
        report["cli_gate_report"] = None
        report["predeclared_combos"] = {}
        atomic_json(args.meta, report)
        print(json.dumps(report, indent=2))
        return 3

    guard = cg.guarded_accept(mat, "fullpool_deberta", ctx)
    report["guard"] = guard
    print(json.dumps(guard, indent=2), flush=True)
    report["cli_gate_report"] = run_cli_gate(args.out)

    base = cg.base_z(ctx)
    sc = _load("sc_fp", "250_signal_combo.py")
    cands = sc.load_candidates()
    cands["fullpool_deberta"] = cg.normz(mat)
    combos = {
        "fullpool_deberta_only": ["fullpool_deberta"],
        "pb115+fullpool_deberta": ["pb115", "fullpool_deberta"],
        "pb115+e2+p2x_g1+fullpool_deberta": ["pb115", "e2", "p2x_g1", "fullpool_deberta"],
        "pb115+lo+lg+e2+p2x_g1+fullpool_deberta": [
            "pb115", "lo", "lg", "e2", "p2x_g1", "fullpool_deberta",
        ],
    }
    gates: dict[str, Any] = {}
    for label, names in combos.items():
        Z = dict(base)
        for n in names:
            Z[n] = cands[n]
        score, per_fold = cg.gate_nm(Z, ctx)
        gates[label] = {
            "signals": names,
            "gate": score,
            "gain": score - cg.REF,
            "per_fold": per_fold,
        }
        print(f"{label:42s} gate={score:.6f} gain={score - cg.REF:+.6f}", flush=True)
    report["predeclared_combos"] = gates
    report["verdict"] = "GUARD_PASS" if guard["all_guards_pass"] else "GUARD_FAIL"
    atomic_json(args.meta, report)
    print(f"meta -> {args.meta}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
