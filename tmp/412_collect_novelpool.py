#!/usr/bin/env python3
"""Assemble fold-held ModernBERT OOF logits and run the canonical k=2 gate.

Purpose
-------
Local orchestration only (light CPU).  Reads the five per-fold logit files
written on the GPU host by ``tmp/412_novelpool_modernbert_oof.py``, verifies
each fold's row count/order against the canonical utkarsh folds, scatters them
into one (2699, 18) CLASSES-order matrix, writes it atomically, then calls
``scripts/canonical_gate.py --signal`` (subprocess, independent JSON report)
and the in-process F1/F2/F3 ``guarded_accept`` helper.  No fold is imputed.

Args
----
--folds-dir: directory holding ``<tag>_oof_f0.npy`` .. ``f4.npy``.
--tag: output prefix (``novelmbert`` or ``ctrlmbert``).
--name: canonical gate candidate name (default = tag).
--out: full OOF matrix destination under assets/outputs.
--meta: atomic meta destination.

Return
------
0 on success (including a REJECTED guard — rejection is a result), 2 when a
fold file is missing/malformed or the gate drifts from REF.

Examples::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/412_collect_novelpool.py \\
        --folds-dir assets/outputs/novelmbert_folds --tag novelmbert \\
        --out assets/outputs/novelpool_modernbert_oof.npy

    >>> assemble(Path('assets/outputs/novelmbert_folds'), 'novelmbert')[1]['complete']  # doctest: +SKIP
    True
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
PY = ROOT / ".venv" / "bin" / "python"
REF = cg.REF


def atomic_npy(path: Path, array: np.ndarray) -> None:
    """Atomic ``*.atomic.npy`` -> ``os.replace`` write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.npy")
    with tmp.open("wb") as fh:
        np.save(fh, array)
    os.replace(tmp, path)


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    """Atomic ``*.atomic.json`` -> ``os.replace`` write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.json")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    """Streaming SHA256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assemble(folds_dir: Path, tag: str) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Scatter five fold files into an aligned (2699, 18) matrix.

    Args:
        folds_dir: folder holding ``<tag>_oof_f{f}.npy``.
        tag: output prefix used on the GPU host.

    Returns:
        ``(matrix, status)``; matrix is None if any fold is missing, wrong
        shape or non-finite.  No imputation.

    Examples::

        >>> m, s = assemble(Path('/tmp/nonexistent'), 'x')
        >>> m is None, s['complete']
        (False, False)
    """
    ctx = cg.context()
    folds = ctx["folds"]
    status: dict[str, Any] = {
        "complete": False, "tag": tag, "available": [], "missing": [],
        "errors": {}, "fold_accuracy": {}, "fold_rows": {},
    }
    full = np.full((ctx["N"], cg.K), np.nan)
    ref = np.asarray(cg.base_z(ctx)["C24"], dtype=float)
    y = ctx["y"]
    for f in range(5):
        path = folds_dir / f"{tag}_oof_f{f}.npy"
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
        status["fold_rows"][str(f)] = int(len(rows))
        status["fold_accuracy"][str(f)] = float((part.argmax(1) == y[rows]).mean())
        z = cg.normz(part)
        status.setdefault("fold_corr_to_c24", {})[str(f)] = float(
            np.corrcoef(z.ravel(), cg.normz(ref[rows]).ravel())[0, 1]
        )
    if len(status["available"]) == 5 and np.isfinite(full).all():
        status["complete"] = True
        return full, status
    return None, status


def run_cli_gate(path: Path, name: str, gate_out: Path) -> dict[str, Any]:
    """Run ``scripts/canonical_gate.py --signal`` as an independent subprocess."""
    cmd = [str(PY), str(ROOT / "scripts" / "canonical_gate.py"),
           "--signal", str(path), "--name", name, "--out", str(gate_out)]
    with np.errstate(all="ignore"):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, cwd=ROOT)
    if proc.returncode != 0:
        raise RuntimeError(f"canonical_gate CLI failed rc={proc.returncode}: {proc.stderr[-800:]}")
    payload = json.loads(gate_out.read_text(encoding="utf-8"))
    return payload["guard"]


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; writes matrix, atomic meta and gate JSON."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--folds-dir", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--meta", type=Path, default=None)
    args = ap.parse_args(argv)
    name = args.name or args.tag
    meta_path = args.meta or OUT / f"{name}_collect_meta.json"
    gate_out = OUT / f"canonical_gate_{name}.json"
    t0 = time.time()

    matrix, status = assemble(args.folds_dir, args.tag)
    report: dict[str, Any] = {"signal": name, "ref": REF, "status": status}
    if matrix is None:
        report["verdict"] = "INCOMPLETE -- no gate, no imputation"
        atomic_json(meta_path, report)
        print(json.dumps(report, indent=2))
        return 2

    atomic_npy(args.out, matrix)
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(base["baseline_nm"] - REF) >= 1e-9:
        raise RuntimeError(f"REF drift: {base['baseline_nm']}")
    guard = run_cli_gate(args.out, name, gate_out)
    inproc = cg.guarded_accept(matrix, name, ctx, base)
    if guard != inproc:
        raise RuntimeError(f"CLI/in-process guard mismatch: {guard} != {inproc}")
    report.update({
        "matrix_path": str(args.out),
        "matrix_sha256": sha256_file(args.out),
        "matrix_shape": list(matrix.shape),
        "plain_argmax_ba": float((matrix.argmax(1) == ctx["y"]).mean()),
        "gate": guard,
        "gate_cli_report": str(gate_out),
        "ge_target_0_765": bool(guard["gate"] >= 0.765),
        "verdict": "GUARD_PASS" if guard["all_guards_pass"] else "GUARD_REJECT",
        "elapsed_s": round(time.time() - t0, 1),
    })
    atomic_json(meta_path, report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
