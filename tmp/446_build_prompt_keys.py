#!/usr/bin/env python3
"""Reconstruct true prompt keys for the 103,369-row novel pool (exp446 orchestration).

Purpose
-------
``/tmp/opencode/newdata/412/novel_pool.parquet`` deliberately stores only
``text, model, source``; the prompt identity was dropped by exp412.  This script
replays exp412's exact first-occurrence decontamination loop over the two
original sources and attaches the *real* prompt key to every novel row:

* ``stage1_novel`` / ``openai_codex_gen`` and ``claude_code_gen`` -> ``prompt_canon``;
* ``stage1_novel`` / ``nlm_pool_v5`` -> ``v5_prompt_key`` (``prompt_canon`` is null there);
* ``newauth_cg`` -> ``prompt_id`` from ``ntl_newauth_cg.csv``.

Keys are source-prefixed so the three namespaces cannot collide.  Two degenerate
``nlm_pool_v5`` keys (``''`` and ``'dhruvtibarewal:'``, 2,470 rows) are NOT real
prompts: each such row is given its own singleton key so it cannot become a fake
2,000-row "prompt group" in the k=2 deployment proxy.

This is light, local orchestration only: no model fitting, no GPU, no network,
no Kaggle writes.  It writes one derived parquet plus an atomic JSON meta, both
under ``assets/outputs/446_*``.

Args
----
--union      original stage-1 union parquet (default /tmp/opencode/newdata/ntl_stage1_pool_union.parquet).
--newauth    original new-authority CSV (default /tmp/opencode/newdata/ntl_newauth_cg.csv).
--old-pool   old open-pool parquet used as exp412 exclusion set.
--train      official train.csv used as exp412 exclusion set.
--novel      exp412 novel_pool.parquet whose rows are re-keyed.
--out-parquet  derived parquet destination (default assets/outputs/446_novel_promptkeys.parquet).
--out-meta     atomic JSON destination (default assets/outputs/446_build_promptkeys_meta.json).

Return
------
0 on success; writes the re-keyed parquet (``text, model, source, prompt_key,
norm_md5``) and the atomic meta JSON with counts/hashes for provenance.

Examples::

    .venv/bin/python tmp/446_build_prompt_keys.py

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('b446', 'tmp/446_build_prompt_keys.py')  # doctest: +SKIP
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

# Single source of truth: a locally re-typed class order invalidates every score.
CLASSES = list(cg.CLASSES)
NOVEL_ORIGINS = ("openai_codex_gen", "claude_code_gen", "nlm_pool_v5")
DEGENERATE_V5_KEYS = {"", "dhruvtibarewal:"}


def normalize_text(text: str) -> str:
    """Normalise a passage exactly as exp412 did (its MD5 identity key).

    Args:
        text: raw passage string.

    Returns:
        Lowercase, non-alphanumeric runs collapsed to one space, stripped.

    Examples::

        >>> normalize_text('Hello,  WORLD!')
        'hello world'
        >>> normalize_text('  A—B  ')
        'a b'
    """
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def key_of(text: str) -> str:
    """Return the 32-char MD5 of the normalised text.

    Args:
        text: raw passage string.

    Returns:
        Hex MD5 digest.

    Examples::

        >>> len(key_of('a b')) == 32
        True
        >>> key_of(' A  b ') == key_of('a b')
        True
    """
    return hashlib.md5(normalize_text(text).encode("utf-8")).hexdigest()


def sha256_of(path: Path) -> str:
    """Streaming SHA-256 of a file, for source provenance.

    Args:
        path: existing file path.

    Returns:
        Hex SHA-256 digest.

    Examples::

        >>> len(sha256_of(Path('tmp/446_build_prompt_keys.py'))) == 64
        True
    """
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_parquet(path: Path, frame: pd.DataFrame) -> None:
    """Atomically persist a DataFrame as parquet via a temp file + replace.

    Args:
        path: destination path.
        frame: DataFrame to persist.

    Returns:
        None.

    Examples::

        >>> atomic_write_parquet(Path('/tmp/x446.parquet'), pd.DataFrame({'a': [1]}))  # doctest: +SKIP
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    """Atomically persist a JSON object via a temp file + replace.

    Args:
        path: destination path.
        obj: serialisable dict.

    Returns:
        None.

    Examples::

        >>> atomic_write_json(Path('/tmp/x446.json'), {'ok': True})  # doctest: +SKIP
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def build(args: argparse.Namespace) -> dict[str, Any]:
    """Replay exp412 selection and attach prompt keys; return provenance meta.

    Args:
        args: parsed CLI namespace (see module docstring).

    Returns:
        Meta dict with row counts, prompt counts, degenerate-key counts,
        per-class counts and source hashes.

    Examples::

        >>> build(argparse.Namespace(  # doctest: +SKIP
        ...     union=Path('u'), newauth=Path('n'), old_pool=Path('o'),
        ...     train=Path('t'), novel=Path('v'),
        ...     out_parquet=Path('p'), out_meta=Path('m')))
    """
    union = pd.read_parquet(
        args.union,
        columns=["text", "model", "pool_origin", "prompt_canon", "v5_prompt_key"],
    )
    union = union[union["pool_origin"].isin(NOVEL_ORIGINS)].copy()

    # exp412: candidate = stage rows first, then newauth rows, first MD5 wins.
    stage = union[["text", "model"]].copy()
    stage["src"] = "stage1_novel"
    newauth_raw = pd.read_csv(args.newauth, usecols=["model", "text", "prompt_id"])
    newauth = newauth_raw[["text", "model"]].copy()
    newauth["src"] = "newauth_cg"
    pool = pd.concat([stage, newauth], ignore_index=True)
    pool_keys = [normalize_text(t) for t in pool["text"]]

    old = pd.read_parquet(args.old_pool, columns=["text"])
    train = pd.read_csv(args.train, usecols=["text"])
    old_keys = {normalize_text(t) for t in old["text"]}
    train_keys = {normalize_text(t) for t in train["text"]}
    kept: list[int] = []
    seen: set[str] = set()
    for i, k in enumerate(pool_keys):
        if k and k not in train_keys and k not in old_keys and k not in seen:
            seen.add(k)
            kept.append(i)
    selected = pool.iloc[kept].reset_index(drop=True)

    # Prompt-key lookup from the original columns, keyed by normalised text.
    stage_key: dict[str, str] = {}
    for txt, origin, canon, v5 in zip(
        union["text"], union["pool_origin"], union["prompt_canon"], union["v5_prompt_key"], strict=True
    ):
        raw = canon if origin != "nlm_pool_v5" else v5
        if pd.isna(raw) or str(raw) in DEGENERATE_V5_KEYS:
            ident = "row:" + key_of(txt)  # singleton: never a fake group
        else:
            ident = str(raw)
        stage_key[normalize_text(txt)] = f"{origin}:{ident}"
    na_key = {
        normalize_text(t): "cg_newauth:" + str(pid)
        for t, pid in zip(newauth_raw["text"], newauth_raw["prompt_id"], strict=True)
    }

    prompt_keys: list[str] = []
    degenerate_rows = 0
    for txt, src in zip(selected["text"], selected["src"], strict=True):
        k = normalize_text(txt)
        if src == "stage1_novel":
            pk = stage_key[k]
        else:
            pk = na_key[k]
        prompt_keys.append(pk)
        degenerate_rows += int(":row:" in pk)

    novel = pd.read_parquet(args.novel)
    if len(novel) != len(selected) or not np.array_equal(novel["text"].to_numpy(), selected["text"].to_numpy()):
        raise ValueError("exp412 novel_pool rows do not match the replayed selection; refuse to mis-key")

    out = selected[["text", "model"]].copy()
    out["source"] = selected["src"].to_numpy()
    out["prompt_key"] = prompt_keys
    out["norm_md5"] = [key_of(t) for t in out["text"]]
    out = out[["text", "model", "source", "prompt_key", "norm_md5"]]
    if list(out["model"].unique()) and set(out["model"]) - set(CLASSES):
        raise ValueError("novel pool contains a label outside the canonical CLASSES")
    sizes = out.groupby("prompt_key").size()
    meta: dict[str, Any] = {
        "purpose": "reconstruct true prompt keys for exp446 unseen-prompt deployment proxy",
        "novel_rows": int(len(out)),
        "unique_prompts": int(out["prompt_key"].nunique()),
        "degenerate_singleton_rows": int(degenerate_rows),
        "prompts_with_ge2_rows": int((sizes >= 2).sum()),
        "rows_in_prompts_with_ge2": int(sizes[sizes >= 2].sum()),
        "by_source": {str(s): int(v) for s, v in out["source"].value_counts().items()},
        "by_class": {c: int((out["model"] == c).sum()) for c in CLASSES},
        "class_order_source": "scripts/canonical_gate.py:CLASSES",
        "sources_sha256": {
            "union": sha256_of(args.union),
            "newauth": sha256_of(args.newauth),
            "old_pool": sha256_of(args.old_pool),
            "train": sha256_of(args.train),
            "novel": sha256_of(args.novel),
        },
        "out_parquet": str(args.out_parquet),
        "note": "prompt keys oracle for novel rows; not a canonical-gate signal",
    }
    atomic_write_parquet(args.out_parquet, out)
    atomic_write_json(args.out_meta, meta)
    return meta


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; print the atomic meta JSON on success.

    Args:
        argv: optional argument list.

    Returns:
        0 on success, 2 on a data/IO error.

    Examples::

        >>> main(['--help'])  # doctest: +SKIP
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--union", type=Path, default=Path("/tmp/opencode/newdata/ntl_stage1_pool_union.parquet"))
    p.add_argument("--newauth", type=Path, default=Path("/tmp/opencode/newdata/ntl_newauth_cg.csv"))
    p.add_argument("--old-pool", type=Path, default=ROOT / "assets/inputs/open_pool/ntl_open_pool.parquet")
    p.add_argument("--train", type=Path, default=ROOT / "assets/inputs/name-that-llm/train.csv")
    p.add_argument("--novel", type=Path, default=Path("/tmp/opencode/newdata/412/novel_pool.parquet"))
    p.add_argument("--out-parquet", type=Path, default=ROOT / "assets/outputs/446_novel_promptkeys.parquet")
    p.add_argument("--out-meta", type=Path, default=ROOT / "assets/outputs/446_build_promptkeys_meta.json")
    args = p.parse_args(argv)
    try:
        meta = build(args)
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
