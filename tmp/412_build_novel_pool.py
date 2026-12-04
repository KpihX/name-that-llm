#!/usr/bin/env python3
"""Build the genuinely novel labeled pool and its pre-declared old-pool control.

Purpose
-------
The exp333/§71 ModernBERT-large experiment used a decontaminated subset of the
*old* ``ntl_open_pool``.  This script prepares the two corpora needed to test
the same architecture on the first genuinely novel labeled pool:

* ``novel``  = stage-1 union rows whose ``pool_origin`` is one of
  ``openai_codex_gen`` / ``claude_code_gen`` / ``nlm_pool_v5`` (82,821 rows),
  UNION the 20,548 rows of ``ntl_newauth_cg.csv``;
* ``control`` = the same number of rows randomly drawn (seed 42) from the old
  open pool, with the identical official-train decontamination.

Both corpora are filtered by normalized-text MD5 against every official train
passage AND every old open-pool passage (so a "novel" row can never be an old
row in disguise), deduplicated internally (first occurrence wins), and restricted
to the 18 canonical ``CLASSES`` labels.  The control is **pre-declared**: one
uniform seed-42 subsample of the old open pool at exactly the novel row count;
it is not tuned after seeing any result.

The local workstation performs only this light orchestration (a few hundred MB
of pandas columns).  No model training, no GPU, no network.

Args
----
--union : path to ``ntl_stage1_pool_union.parquet``.
--newauth : path to ``ntl_newauth_cg.csv``.
--open-pool : path to the old open-pool parquet (exclusion set + control).
--train : path to official ``train.csv`` (exclusion set).
--out-dir : directory receiving the two compact parquet corpora.
--meta : atomic JSON statistics artifact (default assets/outputs/novelpool_build_meta.json).
--control-seed : RNG seed for the old-pool control (default 42, pre-declared).

Return
------
0 on success.  Writes ``novel_pool.parquet``, ``control_old_pool.parquet`` and
an atomic meta JSON with per-source/per-class counts and overlap statistics.

Examples::

    .venv/bin/python tmp/412_build_novel_pool.py \\
        --union /tmp/opencode/newdata/ntl_stage1_pool_union.parquet \\
        --newauth /tmp/opencode/newdata/ntl_newauth_cg.csv \\
        --out-dir /tmp/opencode/newdata/412

    >>> normalize_text('Hello,  WORLD!')
    'hello world'
    >>> md5_key('Hello,  WORLD!') == md5_key('hello world')
    True
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASSES = [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
]
NOVEL_ORIGINS = ("openai_codex_gen", "claude_code_gen", "nlm_pool_v5")


def normalize_text(text: str) -> str:
    """Normalize a passage exactly as exp248/exp333 did for decontamination.

    Args:
        text: raw passage string.

    Returns:
        Lowercase, non-alphanumeric runs collapsed to one space, edges stripped.

    Examples::

        >>> normalize_text('Hello,  WORLD!')
        'hello world'
        >>> normalize_text('  A—B  ')
        'a b'
    """
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def md5_key(text: str) -> str:
    """Normalized-text MD5 used as the exact-duplicate identity key.

    Args:
        text: raw passage string.

    Returns:
        32-character hex MD5 of ``normalize_text(text)``.

    Examples::

        >>> md5_key('Hello,  WORLD!') == md5_key('hello world')
        True
        >>> len(md5_key('x'))
        32
    """
    return hashlib.md5(normalize_text(text).encode("utf-8")).hexdigest()


def keys_for(texts: Any) -> list[str]:
    """Vector-of-texts -> normalized MD5 list (kept as a list for memory)."""
    return [md5_key(t) for t in texts]


def atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    """Write a parquet atomically via ``*.tmp`` then ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    """Write JSON atomically via ``*.tmp`` then ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def class_counts(frame: pd.DataFrame, column: str = "model") -> dict[str, int]:
    """Deterministic per-class row counts in canonical ``CLASSES`` order."""
    vc = frame[column].value_counts()
    return {c: int(vc.get(c, 0)) for c in CLASSES}


def build(args: argparse.Namespace) -> dict[str, Any]:
    """Build and persist both corpora; return the statistics dictionary.

    Args:
        args: parsed CLI namespace (see module docstring).

    Returns:
        Dictionary with candidate/kept counts, overlap counts, per-class
        counts and output paths.

    Examples::

        >>> build(argparse.Namespace(union=Path('u.parquet'), newauth=Path('n.csv'),
        ...     open_pool=Path('o.parquet'), train=Path('t.csv'),
        ...     out_dir=Path('/tmp/x'), meta=Path('/tmp/x/meta.json'),
        ...     control_seed=42))  # doctest: +SKIP
    """
    union = pd.read_parquet(
        args.union, columns=["id", "text", "model", "pool_origin"]
    )
    candidate = union[union["pool_origin"].isin(NOVEL_ORIGINS)][["text", "model"]].copy()
    candidate["source"] = "stage1_novel"
    n_stage1 = int(len(candidate))

    newauth = pd.read_csv(args.newauth, usecols=["model", "text"])
    n_newauth = int(len(newauth))
    newauth = newauth.copy()
    newauth["source"] = "newauth_cg"
    pool = pd.concat([candidate, newauth], ignore_index=True)
    pool = pool[pool["model"].isin(CLASSES)]

    old = pd.read_parquet(args.open_pool, columns=["text", "model"])
    train = pd.read_csv(args.train, usecols=["text", "model"])

    keys = keys_for(pool["text"].tolist())
    kept_idx: list[int] = []
    seen: set[str] = set()
    n_excluded_old, n_excluded_train, n_internal_dup, n_empty = 0, 0, 0, 0
    old_keys = set(keys_for(old["text"].tolist()))
    train_keys = set(keys_for(train["text"].tolist()))
    for i, key in enumerate(keys):
        if not key:
            n_empty += 1
        elif key in train_keys:
            n_excluded_train += 1
        elif key in old_keys:
            n_excluded_old += 1
        elif key in seen:
            n_internal_dup += 1
        else:
            seen.add(key)
            kept_idx.append(i)
    novel = pool.iloc[kept_idx][["text", "model", "source"]].reset_index(drop=True)

    # Pre-declared control: uniform seed-42 subsample of old open pool, with the
    # SAME official-train decontamination and internal dedup as the novel pool.
    old = old[old["model"].isin(CLASSES)]
    old_keys_list = keys_for(old["text"].tolist())
    old_idx: list[int] = []
    old_seen: set[str] = set()
    train_keys = set(keys_for(train["text"].tolist()))
    for i, key in enumerate(old_keys_list):
        if key and key not in train_keys and key not in old_seen:
            old_seen.add(key)
            old_idx.append(i)
    old_clean = old.iloc[old_idx].reset_index(drop=True)
    rng = np.random.default_rng(args.control_seed)
    n_ctrl = min(len(novel), len(old_clean))
    ctrl_idx = rng.choice(len(old_clean), size=n_ctrl, replace=False)
    control = old_clean.iloc[ctrl_idx][["text", "model"]].copy()
    control["source"] = "old_open_pool_control"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    atomic_parquet(args.out_dir / "novel_pool.parquet", novel)
    atomic_parquet(args.out_dir / "control_old_pool.parquet", control)
    stats = {
        "union_novel_candidates": n_stage1 + n_newauth,
        "stage1_novel_candidates": n_stage1,
        "newauth_candidates": n_newauth,
        "empty_normalized": n_empty,
        "excluded_official_train_md5": n_excluded_train,
        "excluded_old_pool_md5": n_excluded_old,
        "internal_duplicate_md5": n_internal_dup,
        "novel_rows": int(len(novel)),
        "novel_by_source": {
            s: int((novel["source"] == s).sum()) for s in ("stage1_novel", "newauth_cg")
        },
        "novel_by_class": class_counts(novel),
        "control_seed": int(args.control_seed),
        "control_rows": int(len(control)),
        "control_by_class": class_counts(control),
        "old_pool_decontaminated_rows": int(len(old_clean)),
        "outputs": {
            "novel": str(args.out_dir / "novel_pool.parquet"),
            "control": str(args.out_dir / "control_old_pool.parquet"),
        },
    }
    atomic_json(args.meta, stats)
    return stats


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; prints the atomic meta JSON on success."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--union", type=Path, default=Path("/tmp/opencode/newdata/ntl_stage1_pool_union.parquet"))
    p.add_argument("--newauth", type=Path, default=Path("/tmp/opencode/newdata/ntl_newauth_cg.csv"))
    p.add_argument("--open-pool", type=Path, default=ROOT / "assets/inputs/open_pool/ntl_open_pool.parquet")
    p.add_argument("--train", type=Path, default=ROOT / "assets/inputs/name-that-llm/train.csv")
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/opencode/newdata/412"))
    p.add_argument("--meta", type=Path, default=ROOT / "assets/outputs/novelpool_build_meta.json")
    p.add_argument("--control-seed", type=int, default=42)
    args = p.parse_args(argv)
    try:
        stats = build(args)
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
