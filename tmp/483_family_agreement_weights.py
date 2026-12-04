#!/usr/bin/env python3
"""Pre-declared per-row signal weights from 6-way FAMILY consensus agreement.

exp439 weighted the 12 base signals by agreement with the 18-way consensus and
failed (corr 0.999, F3 ~0). A coarser 6-family consensus may be more robust to
sibling confusion: for each row, a signal's weight is a deterministic function
of whether its argmax family matches the family-consensus. Pre-declared beta
grid; full guards + strict stability.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/483_family_agreement_weights.py  # doctest: +SKIP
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

BETAS = (0.5, 1.0, 2.0)
FAMS = ("claude", "gemini", "glm", "gpt", "kimi", "qwen")
FAM_ID = np.array([next(i for i, f in enumerate(FAMS) if c.startswith(f)) for c in cg.CLASSES])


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
    path = OUT / "family_agreement_weights_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Run the pre-declared family-agreement grid.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    m321 = load_mod("m321_483", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError("REF drift")
    keys = sorted(base["signals"])
    sig = np.stack([base["signals"][k] for k in keys], axis=0)
    fam_arg = FAM_ID[sig.argmax(2)]
    consensus = np.array([np.bincount(fam_arg[:, i], minlength=6).argmax() for i in range(ctx["N"])])
    groups = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
    report: dict[str, Any] = {"ref": cg.REF, "cells": {}}
    for beta in BETAS:
        w = np.exp(beta * (fam_arg == consensus[None, :]).astype(float))
        w /= w.sum(0, keepdims=True)
        mixed = np.einsum("sn,sne->ne", w, sig)
        pred = mixed.argmax(1)
        g = cg.guarded_accept(mixed, f"famagree_{beta}", ctx, base)
        ba = float(np.mean([balanced_accuracy_score(ctx["y"][m321.sample_k(groups, s, 2)],
                                                     pred[m321.sample_k(groups, s, 2)]) for s in range(16)]))
        report["cells"][f"b{beta}"] = {"guard": g, "k2_ba": ba}
        print(f"beta={beta} k2={ba:.6f} corr={g['corr']:.4f} F3={g['gain']:+.6f} pass={g['all_guards_pass']}", flush=True)
    report["elapsed_s"] = round(time.time() - t0, 1)
    atomic(report)


if __name__ == "__main__":
    main()
