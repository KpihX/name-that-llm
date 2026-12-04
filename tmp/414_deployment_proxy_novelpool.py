#!/usr/bin/env python3
"""Deployment-matched proxy: train on official fit rows, score on the novel pool.

The canonical gate samples k=2 passages from factorially complete train prompts
(18 models per prompt), while the hidden test is believed to hold 1-3 passages
per unseen prompt. This experiment measures the same lexical backbone on the
newly discovered 103,369-row novel pool, whose prompts are disjoint from the
official ones: train TF-IDF word+char + LinearSVC strictly on official FIT rows
and score NOVEL-pool passages grouped by their own prompt identifiers. It is a
pure held-out deployment proxy -- no label from the scored rows is used for
fitting -- and it is deliberately NOT a candidate signal for the canonical gate.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/414_deployment_proxy_novelpool.py  # doctest: +SKIP
    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('d', 'tmp/414_deployment_proxy_novelpool.py')  # doctest: +SKIP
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
from scipy.sparse import hstack
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

# Single source of truth: a locally re-typed class order silently invalidates
# every accuracy number, so always import the canonical list.
CLASSES = list(cg.CLASSES)
C2I = {c: i for i, c in enumerate(CLASSES)}


def norm(text: str) -> str:
    """Normalise text for exact-duplicate exclusion.

    Args:
        text: raw passage text.

    Returns:
        Lowercase whitespace-collapsed string.

    Examples::

        >>> norm('  A   b\\n C ')
        'a b c'
        >>> norm('X') == norm('x')
        True
    """
    return re.sub(r"\s+", " ", str(text).strip().lower())


def load_novel() -> pd.DataFrame:
    """Load the pre-built 103,369-row novel pool from the local scratch path.

    Returns:
        DataFrame with at least ``text``, ``model`` and ``prompt_key`` columns.

    Examples::

        >>> df = load_novel()  # doctest: +SKIP
        >>> len(df) > 100000  # doctest: +SKIP
        True
    """
    stage = pd.read_parquet(
        "/tmp/opencode/newdata/ntl_stage1_pool_union.parquet",
        columns=["text", "model", "prompt_canon", "pool_origin"],
    )
    stage = stage[stage["pool_origin"].isin(["openai_codex_gen", "claude_code_gen", "nlm_pool_v5"])]
    newauth = pd.read_csv("/tmp/opencode/newdata/ntl_newauth_cg.csv", usecols=["text", "model", "prompt_id"])
    old = pd.read_parquet(ROOT / "assets/inputs/open_pool/ntl_open_pool.parquet", columns=["text"])
    official = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv", usecols=["text"])
    banned = {hashlib.md5(norm(t).encode()).hexdigest() for t in pd.concat([old["text"], official["text"]])}
    parts = []
    for df, key in ((stage, "prompt_canon"), (newauth, "prompt_id")):
        df = df[df["model"].isin(C2I)].copy()
        keep = ~df["text"].map(lambda t: hashlib.md5(norm(t).encode()).hexdigest() in banned)
        df = df.loc[keep, ["text", "model", key]].rename(columns={key: "prompt_key"})
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def grouped(scores: np.ndarray, truth: np.ndarray, prompt: pd.Series, k: int, seed: int) -> tuple[float, float]:
    """Sample prompt groups and score argmax vs class-distinct Hungarian.

    Args:
        scores: (N, 18) matrix of class scores.
        truth: (N,) true class indices -- MUST be the external labels, never
            ``scores.argmax(1)``, otherwise argmax accuracy is trivially 1.0.
        prompt: per-row prompt key.
        k: passages sampled per prompt.
        seed: RNG seed for sampling.

    Returns:
        ``(argmax_ba, hungarian_ba)`` balanced accuracies over sampled groups.

    Examples::

        >>> s = np.array([[0.9, 0.1], [0.2, 0.8], [0.1, 0.9], [0.7, 0.3]])
        >>> grouped(s, np.array([0, 1, 1, 0]), pd.Series(['a', 'a', 'b', 'b']), 2, 0)
        (1.0, 1.0)
        >>> grouped(s, np.array([0, 0, 1, 1]), pd.Series(['a', 'a', 'b', 'b']), 2, 0)
        (0.5, 0.5)
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(truth)
    by: dict[Any, list[int]] = {}
    for idx, key in enumerate(prompt):
        by.setdefault(key, []).append(idx)
    keys = [key for key, rows in by.items() if len(rows) >= k]
    if not keys:
        return float("nan"), float("nan")
    am, hm = [], []
    for key in keys:
        rows = by[key]
        pick = list(rng.choice(rows, size=k, replace=False))
        sub = scores[pick]
        pred = sub.argmax(1)
        am.append(float((pred == y[pick]).mean()))
        cost = -sub
        r, c = linear_sum_assignment(cost)
        hm.append(float((c == y[pick][r]).mean()))
    return float(np.mean(am)), float(np.mean(hm))


def atomic(obj: dict[str, Any]) -> None:
    """Atomically persist the JSON result.

    Args:
        obj: serialisable result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "deployment_proxy_novelpool_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Fit on official fit rows and score the unseen-prompt novel pool.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    folds = np.load(ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy")
    fit = train[folds != 0]
    novel = load_novel()
    print(f"fit_rows={len(fit)} novel_rows={len(novel)} novel_prompts={novel['prompt_key'].nunique()}", flush=True)

    wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode")
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    xw = wv.fit_transform(fit["text"])
    xc = cv.fit_transform(fit["text"])
    xtr = hstack([xw, xc], format="csr")
    ytr = np.array([C2I[m] for m in fit["model"]])
    clf = SGDClassifier(loss="modified_huber", alpha=1e-5, max_iter=12, average=True, random_state=0)
    clf.fit(xtr, ytr)
    scores = clf.decision_function(hstack([wv.transform(novel["text"]), cv.transform(novel["text"])], format="csr"))
    truth = np.array([C2I[m] for m in novel["model"]])

    out: dict[str, Any] = {
        "fit_rows": len(fit),
        "novel_rows": len(novel),
        "novel_prompts": int(novel["prompt_key"].nunique()),
        "argmax_ba_all": float((scores.argmax(1) == truth).mean()),
        "by_k": {},
        "note": "pure held-out deployment proxy; not a canonical-gate candidate",
    }
    for k in (1, 2, 3):
        cell = {}
        for seed in (0, 8000, 16000):
            am, hm = grouped(scores, truth, novel["prompt_key"], k, seed)
            cell[f"seed{seed}"] = {"argmax": am, "hungarian": hm}
        out["by_k"][str(k)] = cell
        print(f"k={k} " + " ".join(f"{s}:{v['argmax']:.4f}/{v['hungarian']:.4f}" for s, v in cell.items()), flush=True)
    atomic(out)


if __name__ == "__main__":
    main()
