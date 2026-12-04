#!/usr/bin/env python3
"""Deployment-matched k=2 gate for famspec_center_k100 with inferred prompt groups.

The hidden test has only id/text (1-3 passages per unseen prompt, no prompt_id).
§47 showed inferred TF-IDF groups can *exceed* oracle groups for PB115. This is
the first test of the strongest new guard-passing signal under that exact
deployment-matched regime, with seed blocks + prompt-disjoint outer1-4.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('i', 'tmp/406_inferred_groups_famspec.py')  # doctest: +SKIP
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
KS = (100, 150, 180)
BLOCKS = {
    "canonical": list(range(16)),
    "fresh8000": list(range(8000, 8016)),
    "fresh16000": list(range(16000, 16016)),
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

        >>> m = load_mod('m257', '257_pb115_inferred_groups.py')  # doctest: +SKIP
        >>> callable(m.infer_groups)  # doctest: +SKIP
        True
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    if spec is None or spec.loader is None:
        raise ImportError(filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    """Score deployment-matched inferred-group k=2 gates and persist.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    m321 = load_mod("m321_406", "321_k3_decoder_sweep.py")
    m257 = load_mod("m257_406", "257_pb115_inferred_groups.py")
    ctx = cg.context()
    ref = float(cg.baseline(ctx)["baseline_nm"])
    if abs(ref - REF) >= 1e-9:
        raise RuntimeError(f"REF drift {ref}")
    Z = dict(cg.base_z(ctx))
    Z["famspec_center_k100"] = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    W = m257.crossfit_weights(Z, ctx, fit_rows=None)
    preds = W.sum(0).argmax(1)
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    y = ctx["y"]
    report: dict[str, Any] = {"ref": REF, "ref_reproduced": ref, "bar": BAR, "ks": list(KS), "variants": {}}
    for k in KS:
        groups = m257.infer_groups(texts, k)
        entry: dict[str, Any] = {"blocks": {}, "outer": {}}
        for name, seeds in BLOCKS.items():
            accs = []
            eligible = [g for g in groups if len(g) >= 2]
            for sd in seeds:
                s = m321.sample_k(eligible, sd, 2)
                accs.append(balanced_accuracy_score(y[s], preds[s]))
            entry["blocks"][name] = float(np.mean(accs))
        for name in OUTER_FOLDS:
            rows = m257.outer_rows(ctx, name)
            gi = m257.groups_on_rows(groups, rows)
            gs = [g for g in gi if len(g) >= 2]
            accs = []
            for sd in range(8000, 8016):
                s = m321.sample_k(gs, sd, 2)
                accs.append(balanced_accuracy_score(y[s], preds[s]))
            entry["outer"][name] = float(np.mean(accs)) if accs else float("nan")
        n_in = int(sum(v >= BAR for v in entry["blocks"].values()))
        n_out = int(sum(v >= BAR for v in entry["outer"].values()))
        entry.update({"blocks_ge": n_in, "folds_ge": n_out, "stable": bool(n_in >= 3 and n_out >= 3)})
        report["variants"][f"k{k}"] = entry
        print(
            f"k={k} canon={entry['blocks']['canonical']:.6f} fresh8k={entry['blocks']['fresh8000']:.6f} "
            f"outer_mean={np.nanmean(list(entry['outer'].values())):.6f} ({n_out}/4) stable={entry['stable']}",
            flush=True,
        )
    report["winners"] = [k for k, v in report["variants"].items() if v["stable"]]
    report["elapsed_s"] = round(time.time() - t0, 1)
    dest = OUT / "inferred_groups_famspec_meta.json"
    t = dest.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(dest)
    print(f"WINNERS={report['winners']} -> {dest}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
