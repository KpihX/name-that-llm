#!/usr/bin/env python3
"""Old-open-pool control arm (official fit + 100k OLD pool, zero novel rows).

PURPOSE
-------
Post-hoc control requested after the three pre-declared novel-pool arms were
FIXED and scored in tmp/410 + tmp/411. It does NOT alter those arms or their
protocol. It answers the deployability question: does a fold-held TF-IDF word
(1,2)+char_wb(3,5) + LinearSVC(C=0.5, balanced) trained on official fit rows
plus 100,000 rows of the ALREADY-ATTACHED old open pool (no stage1-union, no
newauth_cg) add decision mass to the canonical gate? Deterministic seed-42
sample, no evaluation-fold tuning, no test data, no Kaggle writes.

Reuses the exact fit/scoring/atomic-checkpoint implementation of
``tmp/410_novel_pool_oof.py:run_arm`` rather than duplicating it.

ARGS
----
  --data-dir   staged data dir (train.csv, folds.npy, old_pool_100k.csv)
  --out-dir    destination for old_pool_control_oof.npy + train meta
  --max-features  per-view TF-IDF cap (default 100000)

RETURN
------
Atomic (2699,18) OOF npy + train meta JSON; per-fold accuracy on stdout.

EXAMPLES
--------
    OMP_NUM_THREADS=4 /tmp/ntl/venv/bin/python tmp/427_old_pool_control_oof.py \\
      --data-dir /tmp/ntl/ntl410_novelpool/data \\
      --out-dir /tmp/ntl/ntl410_novelpool/out_oldpool

    /tmp/ntl/venv/bin/python tmp/427_old_pool_control_oof.py --max-features 100000
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_mod(alias: str, filename: str) -> Any:
    """Import a numbered tmp/ module under a stable alias.

    Args:
        alias: module alias.
        filename: file name under tmp/.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('m410_427', '410_novel_pool_oof.py')  # doctest: +SKIP
        >>> sorted(m.ARMS)  # doctest: +SKIP
        ['no_new_pool', 'plus_newauth', 'stage1_only']
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    if spec is None or spec.loader is None:
        raise ImportError(filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_data(data_dir: Path, m410: Any) -> dict[str, Any]:
    """Assemble the 410-compatible data dict from official train + old pool.

    Args:
        data_dir: staged data directory.
        m410: imported 410 module (for CLASSES and norm_key).

    Returns:
        Data dict accepted by ``m410.run_arm``.

    Examples::

        >>> d = build_data(Path('/tmp/ntl/ntl410_novelpool/data'), m)  # doctest: +SKIP
        >>> len(d['stage1_text'])  # doctest: +SKIP
        100000
    """
    train = pd.read_csv(data_dir / "train.csv")
    folds = np.load(data_dir / "folds.npy")
    y = np.array([m410.CLASSES.index(v) for v in train["model"]], dtype=int)
    off_text = train["text"].astype(str).tolist()
    seen = {m410.norm_key(t) for t in off_text}
    old = pd.read_csv(data_dir / "old_pool_100k.csv")
    texts: list[str] = []
    labels: list[int] = []
    for text, model in zip(old["text"].astype(str), old["model"], strict=True):
        if model not in m410.CLASSES:
            raise RuntimeError(f"old pool unknown label {model}")
        k = m410.norm_key(text)
        if not k or k in seen:
            continue
        seen.add(k)
        texts.append(text)
        labels.append(m410.CLASSES.index(model))
    return {
        "off_text": off_text,
        "y": y,
        "folds": folds,
        "N": len(train),
        "stage1_text": texts,
        "stage1_y": np.array(labels, dtype=int),
        "newauth_text": [],
        "newauth_y": np.array([], dtype=int),
        "origin_counts": {"old_open_pool_seed42_sample": len(texts)},
        "raw_stage1_rows": len(old),
        "raw_newauth_rows": 0,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI: fit the old-pool control arm with the unchanged 410 recipe.

    Args:
        argv: optional CLI args.

    Returns:
        0 on success, 2 on a data error.

    Examples::

        >>> main([])  # doctest: +SKIP
        0
        >>> main(['--max-features', '100000'])  # doctest: +SKIP
        0
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=Path("/tmp/ntl/ntl410_novelpool/data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/ntl/ntl410_novelpool/out_oldpool"))
    ap.add_argument("--max-features", type=int, default=100000)
    args = ap.parse_args(argv)
    m410 = load_mod("m410_427", "410_novel_pool_oof.py")
    m410.ARM_SOURCES["old_pool_control"] = ("stage1",)
    try:
        d = build_data(args.data_dir, m410)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"old-pool control rows={len(d['stage1_text'])} official={d['N']}", flush=True)
    meta = m410.run_arm("old_pool_control", d, args.out_dir, args.max_features)
    meta["control_definition"] = (
        "official fit rows + 100,000 deterministic seed-42 rows from the old open_pool "
        "(already attached to the Kaggle kernel); ZERO stage1-union / newauth rows"
    )
    m410.atomic_json(args.out_dir / "old_pool_control_train_meta.json", meta)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    raise SystemExit(main())
