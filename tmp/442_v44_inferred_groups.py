#!/usr/bin/env python3
"""v44 LR+GLM signal under label-free INFERRED prompt groups (deployment match).

The hidden test has no prompt_id; groups must be inferred from passage text.
v44's fold-held gate uses oracle utkarsh groups. This test re-scores the SAME
(2699,18) OOF with k=2 sampling from TF-IDF/cosine/average-linkage inferred
groups at k in {100,150,180} (the recipe that recovered the true 150 prompts in
earlier work), across canonical + 4 fresh seed blocks and prompt-disjoint
outer1-4. Pre-declared, no tuning.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/442_v44_inferred_groups.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

KS = (100, 150, 180)
BLOCKS = {
    "canonical": list(range(16)),
    "fresh8000": list(range(8000, 8016)),
    "fresh16000": list(range(16000, 16016)),
    "fresh24000": list(range(24000, 24016)),
}
BAR = 0.765


def load_mod(name: str, alias: str) -> Any:
    """Load a numbered tmp/ helper module.

    Args:
        name: file name inside ``tmp/``.
        alias: import alias.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('321_k3_decoder_sweep.py', 'm321')  # doctest: +SKIP
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / name)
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
    path = OUT / "v44_inferred_groups_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Score the v44 OOF under inferred groups at three k values.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ctx = cg.context()
    m321 = load_mod("321_k3_decoder_sweep.py", "m321")
    m257 = load_mod("257_pb115_inferred_groups.py", "m257")
    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    signal = np.load(OUT / "lr_glm_060_oof.npy")
    base = cg.baseline(ctx)["base_reference"]
    combined = base + 0.35 * cg.normz(signal)
    preds = combined.argmax(1)
    report: dict[str, Any] = {"bar": BAR, "cells": {}}
    for k in KS:
        groups = m257.infer_groups(list(train["text"].astype(str)), k)
        cell: dict[str, Any] = {"groups": len(groups), "blocks": {}, "outer": {}}
        for bname, seeds in BLOCKS.items():
            accs = []
            for sd in seeds:
                rows = m321.sample_k(groups, sd, 2)
                accs.append(balanced_accuracy_score(ctx["y"][rows], preds[rows]))
            cell["blocks"][bname] = float(np.mean(accs))
        for fold in range(1, 5):
            rows = set(np.where(ctx["folds"] == fold)[0].tolist())
            sub = [g for g in groups if set(g).issubset(rows)]
            accs = []
            for sd in range(8000, 8016):
                pick = m321.sample_k(sub, sd, 2) if sub else np.array([], dtype=int)
                if len(pick):
                    accs.append(balanced_accuracy_score(ctx["y"][pick], preds[pick]))
            cell["outer"][str(fold)] = float(np.mean(accs)) if accs else float("nan")
        cell["stable"] = bool(sum(v >= BAR for v in cell["blocks"].values()) >= 4
                              and sum(v >= BAR for v in cell["outer"].values()) >= 3)
        report["cells"][f"k{k}"] = cell
        print(f"k={k} canon={cell['blocks']['canonical']:.4f} fresh8k={cell['blocks']['fresh8000']:.4f} "
              f"outer={np.mean(list(cell['outer'].values())):.4f} stable={cell['stable']}", flush=True)
    report["winners"] = [k for k, v in report["cells"].items() if v["stable"]]
    atomic(report)
    print("WINNERS", report["winners"])


if __name__ == "__main__":
    main()
