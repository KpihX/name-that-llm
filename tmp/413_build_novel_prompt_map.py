#!/usr/bin/env python3
"""Build a compact normalized-text -> prompt-group map for the 413 centered arm.

PURPOSE
-------
The primary 413 arm uses only ``text``/``model``/``pool_origin`` from the novel
parquet. The optional second arm ``novelqwen_center`` needs the label-free
prompt grouping of the SAME novel rows: ``prompt_canon`` in the parquet and
``prompt_id`` in the newauth CSV. This script rebuilds the exact deduplication
order of ``tmp/413_novelpool_qwen3emb06b_oof.py::load_novel_rows`` and writes a
small parquet keyed by normalized text, so the second arm can align features
without re-staging the 172 MB source file.

USAGE::

    .venv/bin/python tmp/413_build_novel_prompt_map.py \
        --out assets/outputs/novelpool_qwen3emb_prompt_map.parquet

EXAMPLES (API)::

    >>> normalize_text('Hello,  WORLD!')
    'hello world'
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
NOVEL_ORIGINS = {"openai_codex_gen", "claude_code_gen", "nlm_pool_v5"}
CLASSES = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]


def normalize_text(text: str) -> str:
    """Normalize a passage exactly like the primary 413 script.

    Args:
        text: raw passage string.

    Returns:
        Lowercase alphanumeric-token string with collapsed whitespace.

    Examples::

        >>> normalize_text('A—B  C')
        'a b c'
    """
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def build_map(parquet: Path, cg_csv: Path, train_csv: Path) -> pa.Table:
    """Recreate primary dedup order and attach each row's prompt group.

    Args:
        parquet: the staged stage1 union parquet.
        cg_csv: the novel-authorship CSV (has ``prompt_id``).
        train_csv: official train, used only to reproduce the zero-overlap
            exclusion (no labels are used).

    Returns:
        PyArrow table with columns ``normalized_text``, ``prompt_group``,
        ``source`` for the 103,369 retained novel rows.

    Examples::

        >>> t = build_map(Path('/tmp/u.parquet'), Path('/tmp/c.csv'), Path('/tmp/t.csv'))  # doctest: +SKIP
        >>> t.num_rows  # doctest: +SKIP
        103369
    """
    train = pd.read_csv(train_csv, usecols=["text"])
    official = {normalize_text(t) for t in train["text"]}
    tbl = pq.read_table(parquet, columns=["text", "model", "pool_origin", "prompt_canon"])
    df = tbl.to_pandas()
    novel = df[df["pool_origin"].isin(NOVEL_ORIGINS)]
    cg = pd.read_csv(cg_csv, usecols=["text", "model", "prompt_id"])
    pairs: list[tuple[str, str, str, str]] = []
    for text, model, origin, prompt in zip(
        novel["text"], novel["model"], novel["pool_origin"], novel["prompt_canon"], strict=False
    ):
        pairs.append((str(text), str(model), f"parquet:{origin}", f"pq:{prompt}"))
    for text, model, prompt in zip(cg["text"], cg["model"], cg["prompt_id"], strict=False):
        pairs.append((str(text), str(model), "cg_newauth", f"cg:{prompt}"))

    seen: set[str] = set()
    key: list[str] = []
    group: list[str] = []
    source: list[str] = []
    for text, model, src, prompt in pairs:
        if model not in CLASSES:
            continue
        k = normalize_text(text)
        if not k or k in official or k in seen:
            continue
        seen.add(k)
        key.append(k)
        group.append(prompt)
        source.append(src)
    return pa.table(
        {"normalized_text": key, "prompt_group": group, "source": source}
    )


def main(argv: list[str] | None = None) -> int:
    """CLI: atomically write the compact prompt-group map.

    Args:
        argv: optional args; ``--out`` selects destination parquet.

    Returns:
        0 on success.

    Examples::

        >>> main(['--out', '/tmp/opencode/413_map.parquet'])  # doctest: +SKIP
        0
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "assets/outputs/novelpool_qwen3emb_prompt_map.parquet")
    ap.add_argument("--parquet", type=Path, default=Path("/tmp/opencode/newdata/ntl_stage1_pool_union.parquet"))
    ap.add_argument("--cg", type=Path, default=Path("/tmp/opencode/newdata/ntl_newauth_cg.csv"))
    ap.add_argument("--train", type=Path, default=ROOT / "assets/inputs/name-that-llm/train.csv")
    args = ap.parse_args(argv)
    table = build_map(args.parquet, args.cg, args.train)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, args.out)
    print(f"wrote {table.num_rows} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
