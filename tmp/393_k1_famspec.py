#!/usr/bin/env python3
"""Pre-declared k=1 deployment-regime test on the centered-famspec stack.

The hidden test holds 1-3 passages per unseen prompt. STATE §59/§62 found k=1
argmax on sect45_full reached outer mean 0.768922 (3/4) but failed in-fold
stability. Centered famspec is the cleanest guard-passing new signal; this is
its first k=1 test with five seed blocks and prompt-disjoint outer1-4.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('k', 'tmp/393_k1_famspec.py')  # doctest: +SKIP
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
sys.path.insert(0, str(ROOT / "scripts"))

import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
REF = 0.7436545527933395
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
        >>> callable(m.k_groups)  # doctest: +SKIP
        True
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    if spec is None or spec.loader is None:
        raise ImportError(filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ba1(rows: np.ndarray, preds: np.ndarray, y: np.ndarray, seeds: list[int], m321) -> float:
    """k=1 argmax BA over one row set.

    Args:
        rows: global row indices.
        preds: global logits.
        y: labels.
        seeds: RNG seeds.
        m321: decoder module.

    Returns:
        Mean BA.

    Examples::

        >>> ba1(np.arange(4), np.eye(18)[:4], np.arange(4), [1], m321)  # doctest: +SKIP
        1.0
    """
    gs = m321.k_groups(rows, cg.context(), 1)
    return float(np.mean([
        balanced_accuracy_score(y[s], preds[s].argmax(1))
        for s in (m321.sample_k(gs, sd, 1) for sd in seeds)
    ]))


def main() -> None:
    """Score k=1 for the famspec stack and persist an atomic report.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    m321 = load_mod("m321_393", "321_k3_decoder_sweep.py")
    m257 = load_mod("m257_393", "257_pb115_inferred_groups.py")
    ctx = cg.context()
    ref = float(cg.baseline(ctx)["baseline_nm"])
    if abs(ref - REF) >= 1e-9:
        raise RuntimeError(f"REF drift {ref}")
    Z = dict(cg.base_z(ctx))
    Z["famspec_center_k100"] = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    W = m257.crossfit_weights(Z, ctx, fit_rows=None)
    logits = W.sum(0)
    report: dict[str, Any] = {"ref": REF, "ref_reproduced": ref, "k": 1, "blocks": {}, "outer": {}}
    for b, seeds in BLOCKS.items():
        report["blocks"][b] = ba1(np.arange(ctx["N"]), logits, ctx["y"], seeds, m321)
        print(f"block {b:12s} k1={report['blocks'][b]:.6f}", flush=True)
    for name in OUTERS:
        rows = m257.outer_rows(ctx, name)
        fit_rows = np.setdiff1d(np.arange(ctx["N"]), rows)
        lo = m257.crossfit_weights(Z, ctx, fit_rows).sum(0)[rows]
        full = np.full((ctx["N"], cg.K), -1e9, dtype=float)
        full[rows] = lo
        report["outer"][name] = {b: ba1(rows, full, ctx["y"], seeds, m321) for b, seeds in BLOCKS.items()}
    for b in BLOCKS:
        vals = [report["outer"][f][b] for f in OUTERS]
        report[f"outer_{b}"] = {"mean": float(np.mean(vals)), "npass_4": int(sum(v >= BAR for v in vals))}
    n_in = int(sum(v >= BAR for v in report["blocks"].values()))
    n_out = int(sum(report[f"outer_{b}"]["npass_4"] >= 3 for b in BLOCKS))
    report.update({
        "blocks_ge_bar": n_in,
        "outer_blocks_ge3of4": n_out,
        "stable": bool(n_in >= 4 and n_out >= 2),
        "elapsed_s": round(time.time() - t0, 1),
    })
    dest = OUT / "k1_famspec_meta.json"
    t = dest.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(dest)
    print(f"STABLE={report['stable']} -> {dest}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
