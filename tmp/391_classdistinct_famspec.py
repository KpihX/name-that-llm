#!/usr/bin/env python3
"""Exact class-distinct k=2 decoder on the guard-passing centered-famspec stack.

STATE §53 showed the 2x18 exact class-distinct decoder adds ~+0.005 in-fold but
was only tested on base12/pb115/sect45_full/glm_combo. This is the first test
on the strongest new guard-passing signal (famspec_center_k100, gate 0.754111),
with five seed blocks and prompt-disjoint outer1-4. Label-free; no tuning.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('c', 'tmp/391_classdistinct_famspec.py')  # doctest: +SKIP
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
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
BAR = 0.765
BLOCKS = {
    "canonical": list(range(16)),
    "fresh8000": list(range(8000, 8016)),
    "fresh16000": list(range(16000, 16016)),
    "fresh24000": list(range(24000, 24016)),
    "fresh32000": list(range(32000, 32016)),
}
OUTERS = ("outer1", "outer2", "outer3", "outer4")


def load_mod(alias: str, filename: str):
    """Import a numbered tmp experiment module.

    Args:
        alias: stable alias.
        filename: file name under tmp/.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('m321', '321_k3_decoder_sweep.py')  # doctest: +SKIP
        >>> callable(m.sample_k)  # doctest: +SKIP
        True
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    if spec is None or spec.loader is None:
        raise ImportError(filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ba(rows: np.ndarray, preds: np.ndarray, y: np.ndarray, seeds: list[int], m321) -> dict[str, float]:
    """k=2 argmax vs exact class-distinct BA on one row set.

    Args:
        rows: global row indices.
        preds: (N,18) logits.
        y: labels.
        seeds: RNG seeds.
        m321: module with k_groups/sample_k.

    Returns:
        Dict with argmax/distinct means.

    Examples::

        >>> ba(np.arange(4), np.eye(18)[:4], np.arange(4), [1], m321)['argmax']  # doctest: +SKIP
        1.0
    """
    groups = m321.k_groups(rows, cg.context(), 2)
    am, dm = [], []
    for sd in seeds:
        s = m321.sample_k(groups, sd, 2)
        am.append(balanced_accuracy_score(y[s], preds[s].argmax(1)))
        pp = np.zeros(preds.shape[0], dtype=int)
        for a in range(0, len(s), 2):
            d = preds[s[a : a + 2]]
            ri, ci = linear_sum_assignment(-d)
            pp[s[a + ri]] = ci
        dm.append(balanced_accuracy_score(y[s], pp[s]))
    return {"argmax": float(np.mean(am)), "distinct": float(np.mean(dm))}


def main() -> None:
    """Score argmax vs class-distinct for the famspec stack and persist.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    m321 = load_mod("m321_391", "321_k3_decoder_sweep.py")
    m257 = load_mod("m257_391", "257_pb115_inferred_groups.py")
    ctx = cg.context()
    ref = float(cg.baseline(ctx)["baseline_nm"])
    if abs(ref - cg.REF) >= 1e-9:
        raise RuntimeError(f"REF drift {ref}")
    Z = dict(cg.base_z(ctx))
    Z["famspec_center_k100"] = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    W = m257.crossfit_weights(Z, ctx, fit_rows=None)
    logits = W.sum(0)
    report: dict[str, Any] = {"ref": cg.REF, "ref_reproduced": ref, "in_fold": {}, "outer": {}}
    for b, seeds in BLOCKS.items():
        res = ba(np.arange(ctx["N"]), logits, ctx["y"], seeds, m321)
        report["in_fold"][b] = res
        print(f"in {b:12s} arg {res['argmax']:.6f} -> distinct {res['distinct']:.6f} ({res['distinct']-res['argmax']:+.6f})", flush=True)
    for name in OUTERS:
        rows = m257.outer_rows(ctx, name)
        fit_rows = np.setdiff1d(np.arange(ctx["N"]), rows)
        lo = m257.crossfit_weights(Z, ctx, fit_rows).sum(0)[rows]
        full = np.full((ctx["N"], cg.K), -1e9, dtype=float)
        full[rows] = lo
        report["outer"][name] = {b: ba(rows, full, ctx["y"], seeds, m321) for b, seeds in BLOCKS.items()}
    for b in BLOCKS:
        vals = [report["outer"][f][b]["distinct"] for f in OUTERS]
        report[f"outer_{b}_distinct"] = {
            "mean": float(np.mean(vals)),
            "npass_4": int(sum(v >= BAR for v in vals)),
        }
    n_in = sum(v["distinct"] >= BAR for v in report["in_fold"].values())
    n_out = sum(report[f"outer_{b}_distinct"]["npass_4"] >= 3 for b in BLOCKS)
    report.update({"in_blocks_ge_bar": n_in, "outer_blocks_ge3of4": n_out, "stable": bool(n_in >= 4 and n_out >= 2)})
    report["elapsed_s"] = round(time.time() - t0, 1)
    dest = OUT / "classdistinct_famspec_meta.json"
    t = dest.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(dest)
    print(f"STABLE={report['stable']} -> {dest}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
