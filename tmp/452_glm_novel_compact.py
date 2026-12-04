#!/usr/bin/env python3
"""Pre-declared fixed-weight gate: v44 GLM rule + compact novel-pool centered head.

The unseen-prompt proxy (446) shows novel-pool training lifts k=2 group accuracy
0.405 -> 0.539 on held-out novel prompts, but the novel-pool 18-way head alone
fails F3 on the canonical (seen-prompt) gate. Combining it at a small fixed
weight with the v44 GLM rule might preserve the gate while adding unseen-prompt
generalization. Both heads are compact (~50 KB each) and embeddable. Pre-declared
weights, full strict stability.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/452_glm_novel_compact.py  # doctest: +SKIP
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

REF = 0.7436545527933395
BAR = 0.765
W = (0.02, 0.05, 0.10, 0.20)
BLOCKS = {
    "canonical": list(range(16)),
    "fresh8000": list(range(8000, 8016)),
    "fresh16000": list(range(16000, 16016)),
    "fresh24000": list(range(24000, 24016)),
}
OUTER = (1, 2, 3, 4)
NOVEL = {"centered": "421_centered_oof.npy", "uncentered": "421_uncentered_oof.npy"}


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
    path = OUT / "glm_novel_compact_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def score(preds: np.ndarray, ctx: dict[str, Any], m: Any, groups: list[np.ndarray], seeds: list[int]) -> float:
    """Mean k=2 balanced accuracy over seeds.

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
    """Run the pre-declared GLM+novel fixed-weight grid.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    m321 = load_mod("m321_452", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - REF) >= 1e-9:
        raise RuntimeError("REF drift")
    glm = cg.normz(np.load(OUT / "lr_glm_060_oof.npy"))
    zbase = base["base_reference"]
    groups_all = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    outer_groups = {f: m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2) for f in OUTER}
    report: dict[str, Any] = {"ref": REF, "bar": BAR, "grid": list(W), "cells": {}}
    for arm, fn in NOVEL.items():
        path = OUT / fn
        if not path.exists():
            continue
        novel = cg.normz(np.load(path))
        for w in W:
            name = f"glm_novel_{arm}_w{w}"
            preds = (zbase + glm * 0.35 + w * novel).argmax(1)
            cell: dict[str, Any] = {"blocks": {}, "outer": {}}
            for b, seeds in BLOCKS.items():
                cell["blocks"][b] = score(preds, ctx, m321, groups_all, seeds)
            for f in OUTER:
                cell["outer"][str(f)] = score(preds, ctx, m321, outer_groups[f], list(range(8000, 8016)))
            n_in = sum(v >= BAR for v in cell["blocks"].values())
            n_out = sum(v >= BAR for v in cell["outer"].values())
            cell["stable"] = bool(n_in >= 4 and n_out >= 3)
            report["cells"][name] = cell
            print(f"{name:24s} canon={cell['blocks']['canonical']:.4f} fresh8k={cell['blocks']['fresh8000']:.4f} "
                  f"outer={np.mean(list(cell['outer'].values())):.4f} ({n_out}/4) stable={cell['stable']}", flush=True)
    report["winners"] = [k for k, v in report["cells"].items() if v["stable"]]
    report["elapsed_s"] = round(time.time() - t0, 1)
    atomic(report)
    print("WINNERS", report["winners"])


if __name__ == "__main__":
    main()
