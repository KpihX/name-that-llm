#!/usr/bin/env python3
"""128-draw stability of the famspec_center_k100 stack vs the canonical 16 draws.

§73 showed draw-count noise dominates the 16-draw canonical/fresh gap for older
combos. This is the first 128-draw check on the strongest NEW guard-passing
signal, testing whether the gate gap is sampling noise rather than a real ceiling.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('d', 'tmp/408_draw128_famspec.py')  # doctest: +SKIP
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
    "canonical": list(range(0, 128)),
    "fresh8000": list(range(8000, 8128)),
    "fresh16000": list(range(16000, 16128)),
}
OUTER_FOLDS = ("outer1", "outer2", "outer3", "outer4")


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
    """Score 128-draw blocks for the famspec stack and persist.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    m321 = load_mod("m321_408", "321_k3_decoder_sweep.py")
    m257 = load_mod("m257_408", "257_pb115_inferred_groups.py")
    ctx = cg.context()
    ref = float(cg.baseline(ctx)["baseline_nm"])
    if abs(ref - REF) >= 1e-9:
        raise RuntimeError(f"REF drift {ref}")
    Z = dict(cg.base_z(ctx))
    Z["famspec_center_k100"] = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    W = m257.crossfit_weights(Z, ctx, fit_rows=None)
    preds = W.sum(0).argmax(1)
    y = ctx["y"]
    report: dict[str, Any] = {
        "ref": REF,
        "ref_reproduced": ref,
        "bar": BAR,
        "n_draws_per_block": 128,
        "blocks": {},
        "outer": {},
    }
    for name, seeds in BLOCKS.items():
        gs = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
        accs = []
        for sd in seeds:
            s = m321.sample_k(gs, sd, 2)
            accs.append(balanced_accuracy_score(y[s], preds[s]))
        report["blocks"][name] = float(np.mean(accs))
    for name in OUTER_FOLDS:
        rows = np.where(ctx["folds"] == int(name[-1]))[0]
        gs = m321.k_groups(rows, ctx, 2)
        accs = []
        for sd in BLOCKS["fresh8000"]:
            s = m321.sample_k(gs, sd, 2)
            accs.append(balanced_accuracy_score(y[s], preds[s]))
        report["outer"][name] = float(np.mean(accs))
    n_in = int(sum(v >= BAR for v in report["blocks"].values()))
    n_out = int(sum(v >= BAR for v in report["outer"].values()))
    report.update({
        "blocks_ge": n_in,
        "folds_ge": n_out,
        "stable": bool(n_in >= 3 and n_out >= 3),
        "elapsed_s": round(time.time() - t0, 1),
    })
    dest = OUT / "draw128_famspec_meta.json"
    t = dest.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(dest)
    print(json.dumps({k: report[k] for k in ("blocks", "outer", "blocks_ge", "folds_ge", "stable")}, indent=2), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
