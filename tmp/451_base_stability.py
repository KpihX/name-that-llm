#!/usr/bin/env python3
"""Measure the frozen base stack itself under the exact strict stability protocol.

Every candidate is judged against the strict bar (5 seed blocks >= 0.765 AND
>= 3/4 prompt-disjoint outer folds >= 0.765), but the BASE stack's own score
under that identical protocol has never been recorded. If the base itself is
far below the bar, no incremental signal of realistic magnitude can clear it.
This is a diagnostic, not a candidate.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/451_base_stability.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

BAR = 0.765
BLOCKS = {
    "canonical": list(range(16)),
    "fresh8000": list(range(8000, 8016)),
    "fresh16000": list(range(16000, 16016)),
    "fresh24000": list(range(24000, 24016)),
    "fresh32000": list(range(32000, 32016)),
}
OUTER = (1, 2, 3, 4)


def load_mod(alias: str, filename: str) -> Any:
    """Import a numbered tmp experiment module.

    Args:
        alias: stable alias.
        filename: file name under ``tmp/``.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('m321', '321_k3_decoder_sweep.py')  # doctest: +SKIP
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def atomic(obj: dict[str, Any]) -> None:
    """Persist the report atomically.

    Args:
        obj: result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "base_stability_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def score(preds: np.ndarray, ctx: dict[str, Any], m: Any, groups: list[np.ndarray], seeds: list[int]) -> float:
    """Mean k=2 balanced accuracy.

    Args:
        preds: (N,) predictions.
        ctx: canonical context.
        m: helper module with ``sample_k``.
        groups: prompt-group row indices.
        seeds: RNG seeds.

    Returns:
        Mean balanced accuracy.

    Examples::

        >>> score(np.zeros(4), {'y': np.array([0, 1, 0, 1])}, None, [], [])  # doctest: +SKIP
    """
    accs = [balanced_accuracy_score(ctx["y"][m.sample_k(groups, s, 2)], preds[m.sample_k(groups, s, 2)]) for s in seeds]
    return float(np.mean(accs)) if accs else float("nan")


def main() -> None:
    """Score the frozen base under the strict protocol.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    m321 = load_mod("m321_451", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError("REF drift")
    zbase = base["base_reference"]
    groups_all = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    outer_groups = {f: m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2) for f in OUTER}
    report: dict[str, Any] = {"ref": cg.REF, "bar": BAR, "blocks": {}, "outer": {}}
    for b, seeds in BLOCKS.items():
        report["blocks"][b] = score(zbase.argmax(1), ctx, m321, groups_all, seeds)
        print(f"base {b:12s} {report['blocks'][b]:.6f}", flush=True)
    for f in OUTER:
        report["outer"][str(f)] = score(zbase.argmax(1), ctx, m321, outer_groups[f], list(range(8000, 8016)))
        print(f"base outer{f} {report['outer'][str(f)]:.6f}", flush=True)
    n_in = sum(v >= BAR for v in report["blocks"].values())
    n_out = sum(v >= BAR for v in report["outer"].values())
    report["blocks_ge"] = n_in
    report["outer_ge"] = n_out
    report["stable"] = bool(n_in >= 4 and n_out >= 3)
    report["gap_easiest_block"] = BAR - max(report["blocks"].values())
    report["gap_best_outer"] = BAR - max(report["outer"].values())
    report["elapsed_s"] = round(time.time() - t0, 1)
    atomic(report)
    print(f"BASE stable={report['stable']} ({n_in}/5 blocks, {n_out}/4 outer) "
          f"block gap {report['gap_easiest_block']:.4f}, outer gap {report['gap_best_outer']:.4f}")


if __name__ == "__main__":
    main()
