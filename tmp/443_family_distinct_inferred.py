#!/usr/bin/env python3
"""Pre-declared family-distinct decoding on label-free inferred prompt groups.

The hidden test has 1-3 passages per prompt with no prompt_id; exact 2x18
Hungarian distinct decoding was tested (§53) and gives only marginal gain, but
a WEAKER constraint -- no two passages in an inferred group may share the same
MODEL FAMILY -- has never been tested at k=2/k=3 on inferred groups. It is
label-free (uses only base logits + text-inferred groups) and more robust to
noisy groups than exact distinctness. Pre-declared, no tuning.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/443_family_distinct_inferred.py  # doctest: +SKIP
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

KS = (2, 3)
GROUPS_K = 150
BLOCKS = {
    "canonical": list(range(16)),
    "fresh8000": list(range(8000, 8016)),
    "fresh16000": list(range(16000, 16016)),
}
FAM_OF: dict[str, tuple[int, ...]] = {
    "claude": tuple(i for i, c in enumerate(cg.CLASSES) if c.startswith("claude")),
    "gemini": tuple(i for i, c in enumerate(cg.CLASSES) if c.startswith("gemini")),
    "glm": tuple(i for i, c in enumerate(cg.CLASSES) if c.startswith("glm")),
    "gpt": tuple(i for i, c in enumerate(cg.CLASSES) if c.startswith("gpt")),
    "kimi": tuple(i for i, c in enumerate(cg.CLASSES) if c.startswith("kimi")),
    "qwen": tuple(i for i, c in enumerate(cg.CLASSES) if c.startswith("qwen")),
}
FAM_ID = np.zeros(cg.K, dtype=int)
for fi, inds in enumerate(FAM_OF.values()):
    FAM_ID[list(inds)] = fi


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
    path = OUT / "family_distinct_inferred_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Score family-distinct decoding on inferred groups at k=2/3.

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
    base = cg.baseline(ctx)["base_reference"]
    groups = m257.infer_groups(list(train["text"].astype(str)), GROUPS_K)
    report: dict[str, Any] = {"groups_k": GROUPS_K, "cells": {}}
    for k in KS:
        for bname, seeds in BLOCKS.items():
            plain, distinct = [], []
            for sd in seeds:
                gs = m321.k_groups(np.arange(ctx["N"]), ctx, k) if False else groups
                rows = m321.sample_k(gs, sd, k)
                pred = base[rows].argmax(1)
                plain.append(balanced_accuracy_score(ctx["y"][rows], pred))
                # greedy family-distinct: if a family repeats, take the next-best
                # model of a different family with the highest score
                used: set[int] = set()
                adj = pred.copy()
                order = np.argsort(-base[rows], axis=1)
                for j in range(len(rows)):
                    if FAM_ID[pred[j]] in used:
                        for c in order[j]:
                            if FAM_ID[c] not in used:
                                adj[j] = c
                                break
                    used.add(FAM_ID[adj[j]])
                distinct.append(balanced_accuracy_score(ctx["y"][rows], adj))
            name = f"k{k}_{bname}"
            report["cells"][name] = {"plain": float(np.mean(plain)), "family_distinct": float(np.mean(distinct))}
            print(name, "plain", round(np.mean(plain), 4), "fam", round(np.mean(distinct), 4), flush=True)
    atomic(report)


if __name__ == "__main__":
    main()
