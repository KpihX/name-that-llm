#!/usr/bin/env python3
"""Prompt-disjoint validation of the new PB115 combinations on outer1-4.

Reuses ``tmp/246_candidate_multisplit.py`` weight fitting and k=2 scoring and
``tmp/250_signal_combo.py`` signal loading; it does not duplicate either. Each
combination is fit on the union of the other four prompt-disjoint folds and
scored with fresh RNG seeds 8000+ on the held-out fold.

Usage::

    .venv/bin/python tmp/251_combo_multisplit.py \
        --out assets/outputs/pb115_combo_multisplit_meta.json

Examples (API)::

    >>> combos()['confirmed']['signals']
    ['pb115', 'e2', 'p2x_g1']
    >>> evaluate({'pb115': z}, []).keys()
    dict_keys(['base', 'candidate', 'npass'])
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


def _load_local(name: str, filename: str):
    """Import a numbered tmp/ script that is not a valid Python module name.

    Args:
        name: alias under which the loaded module is registered.
        filename: script filename inside ``tmp/``.

    Returns:
        The imported module object.

    Examples::

        >>> _load_local('ms', '246_candidate_multisplit.py').__name__
        'ms'
        >>> hasattr(_load_local('sc', '250_signal_combo.py'), 'load_candidates')
        True
    """
    spec = importlib.util.spec_from_file_location(name, ROOT / "tmp" / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ms = _load_local("ms", "246_candidate_multisplit.py")
sc = _load_local("sc", "250_signal_combo.py")


def combos() -> dict[str, dict[str, list[str]]]:
    """Return the pre-declared combination labels and their signal names.

    Returns:
        Dict mapping a readable combo label to a dict with a ``signals`` list;
        ``confirmed`` uses only provenance-confirmed readouts, ``full`` adds
        the two unverified-but-clean llama8b signals.

    Examples::

        >>> combos()['confirmed']['signals']
        ['pb115', 'e2', 'p2x_g1']
        >>> len(combos()['full']['signals'])
        5
    """
    return {
        "pb115_only": {"signals": ["pb115"]},
        "confirmed": {"signals": ["pb115", "e2", "p2x_g1"]},
        "full": {"signals": ["pb115", "lo", "lg", "e2", "p2x_g1"]},
    }


def evaluate(
    cands: dict[str, np.ndarray], names: list[str], ctx: dict, base: dict[str, np.ndarray]
) -> dict[str, float | bool | None]:
    """Evaluate one combo across all four unseen outer folds.

    Args:
        cands: candidate signal dict from ``tmp_250_signal_combo.load_candidates``.
        names: short names of candidates to include.
        ctx: canonical context from ``cg.context()``.
        base: base z-scored signals from ``cg.base_z()``.

    Returns:
        Dict with ``mean``, ``min``, ``npass`` (folds >= 0.765) and ``per_fold``.

    Examples::

        >>> r = evaluate(cands, ['pb115'], ctx, base)
        >>> 0.0 <= r['mean'] <= 1.0
        True
        >>> 0 <= r['npass'] <= 4
        True
    """
    selected = [cands[n] for n in names]
    folds: dict[str, dict] = {}
    for name in ("outer1", "outer2", "outer3", "outer4"):
        folds[name] = ms.score_outer(base, ctx, ms.outer_rows(ctx, name), selected)
    scores = [v["candidate"] for v in folds.values()]
    return {
        "mean": float(np.mean(scores)),
        "min": float(np.min(scores)),
        "npass": int(sum(v["npass"] for v in folds.values())),
        "per_fold": folds,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI: run all pre-declared combos and atomically persist their outer results.

    Args:
        argv: optional args with ``--out`` for the meta JSON path.

    Returns:
        0 on success, 2 on a load error.

    Examples::

        >>> main(['--out', '/tmp/combo_outer.json'])
        0
        >>> main(['--help'])
        0
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--out", type=Path, default=ROOT / "assets" / "outputs" / "pb115_combo_multisplit_meta.json"
    )
    args = p.parse_args(argv)
    ctx = cg.context()
    base = cg.base_z(ctx)
    cands = sc.load_candidates()
    report = {
        "protocol": "prompt_disjoint_outer1to4_k2_plain_argmax_fresh_seeds_8000",
        "baseline_ref": cg.REF,
        "combos": {},
    }
    for label, cfg in combos().items():
        report["combos"][label] = evaluate(cands, cfg["signals"], ctx, base)
        r = report["combos"][label]
        print(
            f"{label:12s} mean={r['mean']:.6f} min={r['min']:.6f} npass={r['npass']}/4", flush=True
        )
    tmp = args.out.with_name(f"{args.out.stem}.atomic.json")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
