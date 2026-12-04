#!/usr/bin/env python3
"""Fit-fold-only per-class logit bias on the famspec_center_k100 stack.

§58 tested class-conditional bias on older best combos and found a delta but
no stability. This applies the same L2-shrunk 18-class bias to the strongest
NEW guard-passing signal (famspec_center_k100) under the exact cross-fitted
k=2 gate, with strict 5-block + prompt-disjoint outer1-4 checks. The bias is
fitted only on the other four folds' labels (never the evaluated fold).

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('b', 'tmp/405_classbias_famspec.py')  # doctest: +SKIP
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
OUTER_FOLDS = ("outer1", "outer2", "outer3", "outer4")
LAMBDAS = (0.0, 0.1, 1.0)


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


def main() -> None:
    """Fit L2-shrunk class bias per fold and check strict stability.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    m321 = load_mod("m321_405", "321_k3_decoder_sweep.py")
    m257 = load_mod("m257_405", "257_pb115_inferred_groups.py")
    m246 = load_mod("r246_405", "246_candidate_multisplit.py")
    ctx = cg.context()
    ref = float(cg.baseline(ctx)["baseline_nm"])
    if abs(ref - REF) >= 1e-9:
        raise RuntimeError(f"REF drift {ref}")
    Z = dict(cg.base_z(ctx))
    Z["famspec_center_k100"] = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    W = m257.crossfit_weights(Z, ctx, fit_rows=None)
    raw = W.sum(0)
    report: dict[str, Any] = {"ref": REF, "ref_reproduced": ref, "bar": BAR, "lambdas": list(LAMBDAS), "variants": {}}
    for lam in LAMBDAS:
        biased = raw.copy()
        for f in range(5):
            tr = np.where(ctx["folds"] != f)[0]
            te = np.where(ctx["folds"] == f)[0]
            p = np.exp(raw[tr] - raw[tr].max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            grad = p.mean(0) - np.bincount(ctx["y"][tr], minlength=cg.K) / len(tr)
            b = -grad / (1.0 + lam)
            b -= b.mean()
            biased[te] += b
        entry: dict[str, Any] = {"blocks": {}, "outer": {}}
        for name, seeds in BLOCKS.items():
            gs = [m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2) for f in range(5)]
            sm = [m321.sample_k(g, sd, 2) for g in gs for sd in seeds]
            entry["blocks"][name] = float(np.mean([
                balanced_accuracy_score(ctx["y"][s], biased[s].argmax(1)) for s in sm
            ]))
        for name in OUTER_FOLDS:
            rows = m246.outer_rows(ctx, name)
            gs = m321.k_groups(rows, ctx, 2)
            sm = [m321.sample_k(gs, sd, 2) for sd in range(8000, 8016)]
            entry["outer"][name] = float(np.mean([
                balanced_accuracy_score(ctx["y"][s], biased[s].argmax(1)) for s in sm
            ]))
        n_in = int(sum(v >= BAR for v in entry["blocks"].values()))
        n_out = int(sum(v >= BAR for v in entry["outer"].values()))
        entry.update({"blocks_ge": n_in, "folds_ge": n_out, "stable": bool(n_in >= 4 and n_out >= 3)})
        report["variants"][f"lam{lam}"] = entry
        print(
            f"lam={lam:<4} canon={entry['blocks']['canonical']:.6f} "
            f"fresh8k={entry['blocks']['fresh8000']:.6f} "
            f"outer_mean={np.mean(list(entry['outer'].values())):.6f} ({n_out}/4) stable={entry['stable']}",
            flush=True,
        )
    report["winners"] = [k for k, v in report["variants"].items() if v["stable"]]
    report["elapsed_s"] = round(time.time() - t0, 1)
    dest = OUT / "classbias_famspec_meta.json"
    t = dest.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(dest)
    print(f"WINNERS={report['winners']} -> {dest}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
