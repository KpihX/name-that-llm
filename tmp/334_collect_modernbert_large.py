#!/usr/bin/env python3
"""Assemble fold-wise ModernBERT-large OOF logits and run the canonical guard.

Each campus host writes ``mbert_large_oof_f{fold}.npy`` with logits for the rows
of its utkarsh fold in ``np.where(folds == fold)[0]`` order. This local-only
(orchestration box, light CPU) script:

1. verifies every one of the five fold files exists (a missing fold is reported
   as a PARTIAL result and no values are imputed);
2. scatters them into one aligned (2699, 18) CLASSES-order matrix;
3. atomically copies it to ``assets/outputs/modernbert_large_oof.npy``;
4. runs ``scripts/canonical_gate.py`` (CLI) plus the F1/F2/F3 ``guarded_accept``
   helper and reports the exact numbers;
5. evaluates the same four PRE-DECLARED PB115 combinations used for DeBERTa in
   exp255 (no tuning on outer0), for direct comparability;
6. writes ``assets/outputs/modernbert_large_meta.json`` atomically.

Usage::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/334_collect_modernbert_large.py \
        --folds-dir assets/inputs/modernbert_large

Examples (API)::

    >>> assemble(Path('assets/inputs/modernbert_large')).shape
    (2699, 18)
    >>> bool(np.isfinite(assemble(Path('assets/inputs/modernbert_large'))).all())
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
    """Import a numbered ``tmp/`` script by filename without importing the package.

    Args:
        name: module alias under ``sys.modules``.
        filename: script filename inside ``tmp/``.

    Returns:
        Imported module object.

    Examples::

        >>> _load('sc', '250_signal_combo.py').__name__
        'sc'
    """
    spec = importlib.util.spec_from_file_location(name, ROOT / "tmp" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def assemble(folds_dir: Path) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Scatter five fold logit files into one aligned (2699, 18) matrix.

    Args:
        folds_dir: directory holding ``mbert_large_oof_f0.npy`` .. ``f4.npy``.

    Returns:
        ``(matrix, status)``. ``matrix`` is None when any fold file is missing,
        malformed, or non-finite; ``status`` then records exactly which folds
        are available and why the others failed. No value is ever imputed.

    Examples::

        >>> mat, st = assemble(Path('assets/inputs/modernbert_large'))
        >>> st['complete']
        True
        >>> mat.shape
        (2699, 18)
    """
    ctx = cg.context()
    folds = ctx["folds"]
    status: dict[str, Any] = {"complete": False, "expected_folds": 5, "available": [], "missing": [], "errors": {}}
    full = np.full((ctx["N"], cg.K), np.nan)
    for f in range(5):
        path = folds_dir / f"mbert_large_oof_f{f}.npy"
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
    if len(status["available"]) == 5 and np.isfinite(full).all():
        status["complete"] = True
        return full, status
    return None, status


def run_cli_gate(path: Path) -> dict[str, Any] | None:
    """Run ``scripts/canonical_gate.py`` as a subprocess for an independent report.

    Args:
        path: assembled candidate ``.npy`` in CLASSES order.

    Returns:
        Parsed JSON report, or None when the CLI failed (failure is recorded by
        the caller, never silently replaced with a fabricated number).

    Examples::

        >>> run_cli_gate(Path('assets/outputs/does_not_exist.npy')) is None
        True
    """
    out = OUT / "canonical_gate_modernbert_large.json"
    cmd = [
        str(PY if PY.exists() else Path(sys.executable)),
        str(ROOT / "scripts" / "canonical_gate.py"),
        "--signal", str(path),
        "--name", "modernbert_large",
        "--out", str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=900)
    if proc.returncode != 0:
        print(f"canonical_gate CLI failed ({proc.returncode}): {proc.stderr[:500]}", file=sys.stderr)
        return None
    return json.loads(out.read_text())


def main(argv: list[str] | None = None) -> int:
    """CLI: assemble, guard-check and record the ModernBERT-large candidate.

    Args:
        argv: optional args with ``--folds-dir``, ``--out`` and ``--meta``.

    Returns:
        0 on a complete assembled candidate (regardless of guard verdict),
        3 on a PARTIAL result (no imputation), 2 on an I/O error.

    Examples::

        >>> main(['--folds-dir', 'assets/inputs/modernbert_large'])
        0
        >>> main(['--folds-dir', '/tmp/no_such_dir'])
        3
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--folds-dir", type=Path, default=ROOT / "assets" / "inputs" / "modernbert_large")
    p.add_argument("--out", type=Path, default=OUT / "modernbert_large_oof.npy")
    p.add_argument("--meta", type=Path, default=OUT / "modernbert_large_meta.json")
    args = p.parse_args(argv)

    mat, status = assemble(args.folds_dir)
    report: dict[str, Any] = {"signal": "modernbert_large", "folds": status}
    if mat is None:
        report["verdict"] = "PARTIAL_NO_IMPUTATION"
        report["guard"] = None
        print(json.dumps(report, indent=2))
        tmpj = args.meta.with_name(f"{args.meta.stem}.atomic.json")
        tmpj.write_text(json.dumps(report, indent=2) + "\n")
        tmpj.replace(args.meta)
        return 3

    tmp = args.out.with_name(f"{args.out.stem}.atomic.npy")
    with tmp.open("wb") as fh:
        np.save(fh, mat)
    tmp.replace(args.out)
    report["path"] = str(args.out)

    ctx = cg.context()
    base = cg.base_z(ctx)  # z-scored signals for the pre-declared combos
    # guarded_accept builds its own full baseline() dict (it needs
    # 'base_reference' / 'baseline_nm' / 'signals'), as in exp255.
    guard = cg.guarded_accept(mat, "modernbert_large", ctx)
    report["guard"] = guard
    print(json.dumps(guard, indent=2), flush=True)

    cli = run_cli_gate(args.out)
    report["cli_gate_report"] = cli

    # Pre-declared combinations, identical templates to exp255 (no outer0 tuning).
    sc = _load("sc_mbert", "250_signal_combo.py")
    cands = sc.load_candidates()
    cands["mbert_large"] = cg.normz(mat)
    combos = {
        "mbert_large_only": ["mbert_large"],
        "pb115+mbert_large": ["pb115", "mbert_large"],
        "pb115+e2+p2x_g1+mbert_large": ["pb115", "e2", "p2x_g1", "mbert_large"],
        "pb115+lo+lg+e2+p2x_g1+mbert_large": [
            "pb115", "lo", "lg", "e2", "p2x_g1", "mbert_large",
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
        print(f"{label:40s} gate={score:.6f} gain={score - cg.REF:+.6f}", flush=True)
    report["predeclared_combos"] = gates
    report["reference"] = cg.REF
    report["verdict"] = "GUARD_PASS" if guard["all_guards_pass"] else "GUARD_FAIL"

    tmpj = args.meta.with_name(f"{args.meta.stem}.atomic.json")
    tmpj.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmpj.replace(args.meta)
    print(f"meta -> {args.meta}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
