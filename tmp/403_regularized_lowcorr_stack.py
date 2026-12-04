#!/usr/bin/env python3
"""Cross-fitted L2 logistic stack on only the low-correlation guard-passing signals.

Prior stacks used Nelder-Mead weights on all signals (base12 included, outer0
~0.75 -> F1 contamination) or HistGradientBoosting (F1 0.82). This tests a
STRONGLY regularized multinomial LogisticRegression (C=0.01..1) fitted on 4
folds and scored on the 5th, using only low-corr new signals plus pb115,
checking outer0 accuracy of the assembled stack as the F1 statistic and the
strict 5-block + outer1-4 stability. No tuning on outer0.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('r', 'tmp/403_regularized_lowcorr_stack.py')  # doctest: +SKIP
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
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
REF = 0.7436545527933395
BAR = 0.765
CS = (0.01, 0.1, 1.0)
SIGNALS = {
    "pb115": "pb115_oof_logits.npy",
    "famspec_center_k100": "famspec_center_k100_oof.npy",
    "hgb_l15": "hgb_l15_oof.npy",
    "fullpool_train": "fullpool_train_oof.npy",
    "familyspec_pool": "familyspec_pool_oof.npy",
}


def load_mod(alias: str, filename: str):
    """Import a numbered tmp experiment module.

    Args:
        alias: stable alias.
        filename: file name under tmp/.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('r323', '323_fresh_stable_gate.py')  # doctest: +SKIP
        >>> m.PASS_BAR  # doctest: +SKIP
        0.765
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    if spec is None or spec.loader is None:
        raise ImportError(filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    """Fit cross-fitted logistic stacks and persist an atomic report.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    m321 = load_mod("m321_403", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    ref = float(cg.baseline(ctx)["baseline_nm"])
    if abs(ref - REF) >= 1e-9:
        raise RuntimeError(f"REF drift {ref}")
    Z = {k: cg.normz(np.load(OUT / fn)) for k, fn in SIGNALS.items()}
    X = np.concatenate([Z[k] for k in SIGNALS], axis=1)
    y = ctx["y"]
    report: dict[str, Any] = {"ref": REF, "ref_reproduced": ref, "bar": BAR, "cs": list(CS), "variants": {}}
    for C in CS:
        oof = np.full((ctx["N"], cg.K), np.nan)
        for f in range(5):
            tr = np.where(ctx["folds"] != f)[0]
            te = np.where(ctx["folds"] == f)[0]
            clf = LogisticRegression(C=C, max_iter=2000, random_state=42).fit(X[tr], y[tr])
            oof[te] = log_softmax(clf.decision_function(X[te]), axis=1)
        if not np.isfinite(oof).all():
            raise RuntimeError("non-finite stack")
        o0 = ctx["m0"]
        outer0 = float((oof[o0].argmax(1) == y[o0]).mean())
        entry: dict[str, Any] = {"outer0": outer0, "f1": bool(outer0 < 0.75), "blocks": {}, "outer": {}}
        blocks = {
            "canonical": list(range(16)),
            "fresh8000": list(range(8000, 8016)),
            "fresh16000": list(range(16000, 16016)),
            "fresh24000": list(range(24000, 24016)),
            "fresh32000": list(range(32000, 32016)),
        }
        for b, seeds in blocks.items():
            gs = [m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2) for f in range(5)]
            sm = [m321.sample_k(g, sd, 2) for g in gs for sd in seeds]
            entry["blocks"][b] = float(np.mean([balanced_accuracy_score(y[s], oof[s].argmax(1)) for s in sm]))
        for name in ("outer1", "outer2", "outer3", "outer4"):
            rows = np.where(ctx["folds"] == int(name[-1]))[0]
            gs = m321.k_groups(rows, ctx, 2)
            sm = [m321.sample_k(gs, sd, 2) for sd in range(8000, 8016)]
            entry["outer"][name] = float(np.mean([balanced_accuracy_score(y[s], oof[s].argmax(1)) for s in sm]))
        n_in = int(sum(v >= BAR for v in entry["blocks"].values()))
        n_out = int(sum(v >= BAR for v in entry["outer"].values()))
        entry.update({"blocks_ge": n_in, "folds_ge": n_out, "stable": bool(n_in >= 4 and n_out >= 3)})
        report["variants"][f"C{C}"] = entry
        print(
            f"C={C:<5} outer0={outer0:.4f} F1={entry['f1']} canon={entry['blocks']['canonical']:.6f} "
            f"fresh8k={entry['blocks']['fresh8000']:.6f} outer_mean={np.mean(list(entry['outer'].values())):.6f} "
            f"({n_out}/4) stable={entry['stable']}",
            flush=True,
        )
    report["winners"] = [k for k, v in report["variants"].items() if v["stable"] and v["f1"]]
    report["elapsed_s"] = round(time.time() - t0, 1)
    dest = OUT / "regularized_lowcorr_stack_meta.json"
    t = dest.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(dest)
    print(f"WINNERS={report['winners']} -> {dest}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
