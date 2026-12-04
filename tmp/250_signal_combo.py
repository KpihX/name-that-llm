#!/usr/bin/env python3
"""Combine the new PB115 OOF signal with provenance-confirmed orthogonal signals.

PB115 passes F1/F2/F3 on the 12-signal base with gain +0.00651, but the gate
0.75017 is still below the ledger BASELINE cv 0.751648. This script tests
pre-declared, F2-compliant combinations under the exact canonical ``gate_nm``
protocol (TS pinned 0.45, four Nelder-Mead restarts, 16 k=2 draws per fold).
No combination is tuned on the outer0 guard set.

Usage::

    .venv/bin/python tmp/250_signal_combo.py --out assets/outputs/signal_combo_meta.json

Examples (API)::

    >>> load_candidates().keys()
    dict_keys(['pb115', 'q8n_plain', 'e2', 'lo', 'lg', 'p2x_g1'])
    >>> run_combo(cg.base_z(), load_candidates(), ['pb115', 'e2'])[0] > cg.REF
    True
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
MIRROR = ROOT / "assets" / "inputs" / "oof_mirror"


def _as_z(path: Path, halley_order: bool = False, log_probs: bool = False) -> np.ndarray:
    """Load one OOF matrix and convert it to a z-scored CLASSES-order signal.

    Args:
        path: path to a ``(2699, 18)`` OOF matrix aligned to train rows.
        halley_order: permute HALLEY columns to CLASSES order when the asset was
            exported in the publisher's label order.
        log_probs: take ``log(clip(x, 1e-12, 1))`` when x holds probabilities.

    Returns:
        Row-wise z-scored ``(2699, 18)`` float array.

    Examples::

        >>> _as_z(OUT / 'pb115_oof_logits.npy').shape
        (2699, 18)
        >>> bool(np.isfinite(_as_z(OUT / 'pb115_oof_logits.npy')).all())
        True
    """
    a = np.asarray(np.load(path), dtype=float)
    if log_probs:
        a = np.log(np.clip(a, 1e-12, 1))
    if halley_order:
        a = a[:, [cg.HALLEY.index(c) for c in cg.CLASSES]]
    return cg.normz(a)


def load_candidates() -> dict[str, np.ndarray]:
    """Load the F2-compliant candidate signals used in the pre-declared combos.

    Returns:
        Dict mapping short signal names to z-scored ``(2699, 18)`` matrices:
        ``pb115`` (new), ``q8n_plain`` (orthogonal native), and four previously
        provenance-confirmed centered readouts ``e2``, ``lo``, ``lg``, ``p2x_g1``.

    Examples::

        >>> c = load_candidates()
        >>> sorted(c)
        ['e2', 'lo', 'lg', 'p2x_g1', 'pb115', 'q8n_plain']
        >>> all(v.shape == (2699, 18) for v in c.values())
        True
    """
    return {
        "pb115": _as_z(OUT / "pb115_oof_logits.npy"),
        "q8n_plain": _as_z(OUT / "q8n_plain_oof.npy"),
        "e2": _as_z(OUT / "lora14b_e2_centered_group_oof.npy", halley_order=True, log_probs=True),
        "lo": _as_z(
            MIRROR / "assets__inputs__llama8b_centered_loo_oof.npy",
            halley_order=True,
            log_probs=True,
        ),
        "lg": _as_z(
            MIRROR / "assets__inputs__llama8b_centered_group_oof.npy",
            halley_order=True,
            log_probs=True,
        ),
        "p2x_g1": _as_z(
            OUT / "lora14b_p2x_g1_centered_group_oof.npy", halley_order=True, log_probs=True
        ),
    }


def run_combo(
    base: dict[str, np.ndarray], cands: dict[str, np.ndarray], names: list[str]
) -> tuple[float, dict[int, float]]:
    """Score one pre-declared combination on the canonical k=2 gate.

    Args:
        base: the 12 z-scored base signals from ``canonical_gate.base_z()``.
        cands: candidate signal dict from ``load_candidates()``.
        names: short names of candidates to append to the base.

    Returns:
        Tuple of (mean k=2 BA over folds, per-fold BA dict) exactly as returned
        by ``canonical_gate.gate_nm``.

    Examples::

        >>> score, folds = run_combo(cg.base_z(), load_candidates(), ['pb115'])
        >>> abs(score - 0.7501685093597624) < 1e-6
        True
        >>> len(folds)
        5
    """
    Z = dict(base)
    for name in names:
        Z[name] = cands[name]
    return cg.gate_nm(Z, cg.context())


def main(argv: list[str] | None = None) -> int:
    """CLI: run pre-declared combos and persist an atomic JSON report.

    Args:
        argv: optional args with ``--out`` for the meta JSON path.

    Returns:
        0 on success, 2 on a data/alignment error.

    Examples::

        >>> main(['--out', '/tmp/combo.json'])
        0
        >>> main(['--help'])
        0
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT / "signal_combo_meta.json")
    args = parser.parse_args(argv)
    ctx = cg.context()
    base = cg.base_z(ctx)
    cands = load_candidates()
    combos = {
        "base12": [],
        "pb115": ["pb115"],
        "pb115+q8n": ["pb115", "q8n_plain"],
        "pb115+e2": ["pb115", "e2"],
        "pb115+lo+lg+e2": ["pb115", "lo", "lg", "e2"],
        "pb115+e2+p2x_g1": ["pb115", "e2", "p2x_g1"],
        "pb115+lo+lg+e2+p2x_g1": ["pb115", "lo", "lg", "e2", "p2x_g1"],
        "pb115+q8n+e2": ["pb115", "q8n_plain", "e2"],
    }
    report = {"baseline_ref": cg.REF, "ledger_baseline_cv": 0.751648, "combos": {}}
    for label, names in combos.items():
        score, folds = run_combo(base, cands, names)
        report["combos"][label] = {
            "signals": names,
            "gate": score,
            "gain_vs_ref": score - cg.REF,
            "beats_ledger_baseline": bool(score > 0.751648),
            "per_fold": folds,
        }
        print(
            f"{label:26s} gate={score:.6f} gain={score - cg.REF:+.6f} "
            f"beats_ledger={score > 0.751648}",
            flush=True,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(f"{args.out.stem}.atomic.json")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
