#!/usr/bin/env python3
"""Post-caveat secondary arm: class-stratified old-pool control (seed 42).

Purpose
-------
The pre-declared ``ctrlmbert`` arm matched the novel pool's ROW COUNT (103,369)
but not its CLASS MIX (e.g. qwen3.8-max 2,099 old vs 346 novel).  After the
parent session flagged this confound, this script derives a second control from
the already decontaminated compact old pool: for every canonical class c it
draws exactly ``min(novel_count[c], available_old_count[c])`` rows with one
fixed seed (42), so the class histogram matches the novel pool wherever the old
pool has enough rows.  This arm is **secondary and post hoc**; it never alters
the primary novel-vs-ctrlmbert comparison.

Note for interpretation: exp248/exp333 training applies a 2000-row-per-class
cap, so all large classes reduce to exactly 2000 rows in every arm and the
class-mix confound is largely neutralised at fit time; the strat arm still
controls for it explicitly and for within-class sampling.

Args
----
--novel: compact novel pool parquet (text/model/source).
--old-control: compact row-count-matched old-pool parquet (already decontaminated).
--out: atomic stratified control parquet path.
--meta: atomic JSON artifact with per-class target/drawn counts.
--seed: sampling seed (default 42, fixed before any result).

Return
------
0 on success.

Examples::

    .venv/bin/python tmp/412_build_stratified_control.py \\
        --novel /tmp/opencode/newdata/412/novel_pool.parquet \\
        --old-control /tmp/opencode/newdata/412/control_old_pool.parquet \\
        --out /tmp/opencode/newdata/412/strat_control_old_pool.parquet

    >>> min_counts({'a': 3}, {'a': 5})
    {'a': 3}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASSES = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra",
    "gpt-6-astra", "kimi-k3", "qwen3.8-max",
]


def min_counts(novel: dict[str, int], old: dict[str, int]) -> dict[str, int]:
    """Per-class draw counts capped by availability.

    Args:
        novel: novel per-class counts.
        old: available old-pool per-class counts.

    Returns:
        ``{class: min(novel[c], old[c])}``.

    Examples::

        >>> min_counts({'a': 3}, {'a': 5})
        {'a': 3}
        >>> min_counts({'a': 7}, {'a': 2})
        {'a': 2}
    """
    return {c: min(int(novel.get(c, 0)), int(old.get(c, 0))) for c in CLASSES}


def atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    """Atomic parquet write via ``*.tmp`` then ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    """Atomic JSON write via ``*.tmp`` then ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def build(args: argparse.Namespace) -> dict[str, Any]:
    """Sample and persist the class-stratified control; return its meta."""
    novel = pd.read_parquet(args.novel, columns=["text", "model"])
    old = pd.read_parquet(args.old_control, columns=["text", "model"])
    nc = novel["model"].value_counts()
    oc = old["model"].value_counts()
    targets = min_counts(nc.to_dict(), oc.to_dict())
    rng = np.random.default_rng(args.seed)
    parts = []
    for c in CLASSES:
        rows = np.where(old["model"].values == c)[0]
        n = targets[c]
        if n == 0:
            continue
        chosen = rng.choice(rows, size=n, replace=False)
        parts.append(old.iloc[chosen])
    strat = pd.concat(parts, ignore_index=True)[["text", "model"]].copy()
    strat["source"] = "old_open_pool_class_stratified"
    atomic_parquet(args.out, strat)
    meta = {
        "arm": "secondary_post_caveat_class_stratified_control",
        "seed": int(args.seed),
        "novel_by_class": {c: int(nc.get(c, 0)) for c in CLASSES},
        "old_available_by_class": {c: int(oc.get(c, 0)) for c in CLASSES},
        "target_drawn_by_class": targets,
        "strat_rows": int(len(strat)),
        "strat_by_class": {c: int((strat["model"] == c).sum()) for c in CLASSES},
        "class_mix_exact_match": all(
            int((strat["model"] == c).sum()) == int(nc.get(c, 0)) for c in CLASSES
        ),
        "note": ("Primary arms unchanged. exp248/333 cap=2000/class already makes "
                 "large-class training counts identical across arms; strat arm is a "
                 "post-caveat control for class mix and within-class sampling."),
        "out": str(args.out),
    }
    atomic_json(args.meta, meta)
    return meta


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; prints the atomic meta JSON."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--novel", type=Path, default=Path("/tmp/opencode/newdata/412/novel_pool.parquet"))
    ap.add_argument("--old-control", type=Path, default=Path("/tmp/opencode/newdata/412/control_old_pool.parquet"))
    ap.add_argument("--out", type=Path, default=Path("/tmp/opencode/newdata/412/strat_control_old_pool.parquet"))
    ap.add_argument("--meta", type=Path, default=ROOT / "assets/outputs/strat_control_build_meta.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    try:
        meta = build(args)
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
