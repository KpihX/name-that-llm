#!/usr/bin/env python3
"""Local orchestration-only staging for exp449 (same-prompt triplet ModernBERT).

Imports the canonical class order from ``scripts/canonical_gate`` (single source
of truth), recovers the true prompt keys of the novel pool (the compact
``novel_pool.parquet`` only ships text/model/source), computes the pre-declared
label-free k=100 inferred groups via ``tmp/257::infer_groups``, and writes all
remote inputs to /tmp/opencode/stage449/ for piping to the GPU host.

No model training and no GPU here.  No eval tuning: the configuration is fixed
before any score is observed.

Examples::

    .venv/bin/python tmp/449_prepare_stage.py
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

STAGE = Path("/tmp/opencode/stage449")
NOVEL = Path("/tmp/opencode/newdata/412/novel_pool.parquet")
UNION = Path("/tmp/opencode/newdata/ntl_stage1_pool_union.parquet")
NEWAUTH = Path("/tmp/opencode/newdata/ntl_newauth_cg.csv")


def load_257():
    """Import the pre-declared label-free group inference from tmp/257."""
    spec = importlib.util.spec_from_file_location("r257_449", ROOT / "tmp" / "257_pb115_inferred_groups.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    STAGE.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    novel = pd.read_parquet(NOVEL).reset_index().rename(columns={"index": "ridx"})
    union = pd.read_parquet(UNION, columns=["text", "model", "prompt_canon"])
    newauth = pd.read_csv(NEWAUTH, usecols=["model", "text", "prompt_id"])

    # Recover prompt keys by exact (text, model) identity; both joins are 1:1.
    s1 = novel[novel["source"] == "stage1_novel"].merge(union, on=["text", "model"], how="left")
    na = novel[novel["source"] == "newauth_cg"].merge(
        newauth.assign(prompt_id="NA_" + newauth["prompt_id"].astype(str)),
        on=["text", "model"], how="left",
    )
    assert len(s1) + len(na) == len(novel)
    assert np.array_equal(
        np.concatenate([s1["ridx"].values, na["ridx"].values]), np.arange(len(novel))
    ), "novel pool row order changed"
    assert s1["prompt_canon"].notna().sum() + s1["prompt_canon"].isna().sum() == len(s1)
    assert na["prompt_id"].notna().all()

    keys = np.empty(len(novel), dtype=object)
    keys[s1["ridx"].values] = [
        "S_" + str(p) if pd.notna(p) else "ORPHAN_" + str(i)
        for i, p in zip(s1["ridx"].values, s1["prompt_canon"].values, strict=True)
    ]
    keys[na["ridx"].values] = ["NA_" + str(p)[3:] for p in na["prompt_id"].values]

    # Structural audit: literal same-prompt same-model positives are impossible.
    frame = pd.DataFrame({"key": keys, "model": novel["model"].values})
    gs = frame.groupby("key")["model"]
    size, nuniq = gs.size(), gs.nunique()
    real = [k for k in size.index if not str(k).startswith("ORPHAN_")]
    dup_real = int((size[real] - nuniq[real]).sum())
    n_groups = len(real)
    n_multi = int((size[real] >= 2).sum())
    n_anchor = int(frame["key"].isin(nuniq[real][nuniq[real] >= 2].index).sum())
    if dup_real != 0:
        raise RuntimeError(f"unexpected same-model duplicates inside real prompt groups: {dup_real}")

    # Label-free inferred groups (tmp/257 pre-declared k=100) for official centering.
    r257 = load_257()
    texts = [str(t) for t in train["text"]]
    groups = r257.infer_groups(texts, k=100)
    row_gid = np.full(len(train), -1, dtype=np.int32)
    for gi, idx in enumerate(groups):
        row_gid[idx] = gi
    if (row_gid < 0).any():
        raise RuntimeError("incomplete inferred groups")

    np.save(STAGE / "pool_keys.npy", keys, allow_pickle=True)
    np.save(STAGE / "row_group_id_k100.npy", row_gid)
    (STAGE / "canonical_classes.json").write_text(json.dumps(cg.CLASSES, indent=2) + "\n")
    shutil.copyfile(ROOT / "assets/inputs/name-that-llm/train.csv", STAGE / "train.csv")
    shutil.copyfile(ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy", STAGE / "folds.npy")
    shutil.copyfile(NOVEL, STAGE / "novel_pool.parquet")

    stats = {
        "canonical_classes_source": "scripts/canonical_gate.CLASSES",
        "classes": cg.CLASSES,
        "novel_rows": int(len(novel)),
        "real_prompt_groups": n_groups,
        "groups_with_ge2_rows": n_multi,
        "same_model_duplicate_rows_inside_real_groups": dup_real,
        "anchor_rows_with_same_prompt_hard_negative": n_anchor,
        "implication": (
            "each model occurs at most once per real prompt group, so a literal "
            "same-model/same-prompt positive does not exist; the pre-declared "
            "feasible triplet uses a same-model positive from a DIFFERENT prompt "
            "and a different-model negative from the SAME prompt"
        ),
        "inferred_groups_k": 100,
        "inferred_group_sizes": [int(len(x)) for x in groups],
        "sha256_novel_pool": __import__("hashlib").sha256(NOVEL.read_bytes()).hexdigest(),
    }
    (STAGE / "prepare_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({k: v for k, v in stats.items() if k != "inferred_group_sizes" and k != "classes"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
