#!/usr/bin/env python3
"""Deployment proxy with old-pool training: does 100k extra rows help unseen prompts?

Companion to ``tmp/414``: the same 16,637 unseen novel-pool prompts are scored,
but the lexical backbone is now trained on official fit rows PLUS a seeded
100,000-row decontaminated subsample of our old open_pool. If the documented
"more identical-distribution pool data does not help" verdict holds on genuinely
unseen prompts, the deployment-matched BA stays near 414's ~0.22 despite the
50x larger fit set. Light CPU only; NOT a canonical-gate candidate.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/415_deployment_proxy_pooltrain.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
MOD414 = ROOT / "tmp" / "414_deployment_proxy_novelpool.py"


def load_mod() -> Any:
    """Import the 414 helper module under a stable alias.

    Returns:
        Imported module with ``norm``, ``load_novel`` and ``grouped`` helpers.

    Examples::

        >>> m = load_mod()  # doctest: +SKIP
        >>> callable(m.grouped)  # doctest: +SKIP
        True
    """
    spec = importlib.util.spec_from_file_location("proxy414", MOD414)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def atomic(obj: dict[str, Any]) -> None:
    """Persist the result atomically.

    Args:
        obj: serialisable result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "deployment_proxy_pooltrain_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Fit on official + 100k old-pool rows, score the unseen novel prompts.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    m = load_mod()
    classes = m.CLASSES
    c2i = {c: i for i, c in enumerate(classes)}

    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    folds = np.load(ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy")
    fit = train[folds != 0]
    official_hashes = {hashlib_md5(t) for t in pd.concat([train["text"], fit["text"]])}

    pool = pd.read_parquet(ROOT / "assets/inputs/open_pool/ntl_open_pool.parquet", columns=["text", "model"])
    pool = pool[pool["model"].isin(c2i)]
    pool = pool[~pool["text"].map(lambda t: hashlib_md5(t) in official_hashes)]
    novel = m.load_novel()
    novel_hashes = {hashlib_md5(t) for t in novel["text"]}
    pool = pool[~pool["text"].map(lambda t: hashlib_md5(t) in novel_hashes)]
    pool = pool.sample(n=min(100_000, len(pool)), random_state=42)
    print(f"fit={len(fit)} pool={len(pool)} novel={len(novel)}", flush=True)

    texts = pd.concat([fit["text"], pool["text"]], ignore_index=True)
    labels = np.array([c2i[x] for x in pd.concat([fit["model"], pool["model"]], ignore_index=True)])
    wv = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True, strip_accents="unicode")
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=300_000, sublinear_tf=True)
    xtr = hstack([wv.fit_transform(texts), cv.fit_transform(texts)], format="csr")
    clf = SGDClassifier(loss="modified_huber", alpha=1e-5, max_iter=12, average=True, random_state=0)
    clf.fit(xtr, labels)
    xt = hstack([wv.transform(novel["text"]), cv.transform(novel["text"])], format="csr")
    scores = clf.decision_function(xt)
    truth = np.array([c2i[x] for x in novel["model"]])

    out: dict[str, Any] = {
        "fit_official_rows": len(fit),
        "fit_pool_rows": len(pool),
        "novel_rows": len(novel),
        "novel_prompts": int(novel["prompt_key"].nunique()),
        "argmax_ba_all": float((scores.argmax(1) == truth).mean()),
        "by_k": {},
        "note": "deployment proxy only; old-pool rows are decontaminated vs official+novel",
    }
    for k in (1, 2, 3):
        cell = {}
        for seed in (0, 8000, 16000):
            am, hm = m.grouped(scores, truth, novel["prompt_key"], k, seed)
            cell[f"seed{seed}"] = {"argmax": am, "hungarian": hm}
        out["by_k"][str(k)] = cell
        print(f"k={k} " + " ".join(f"{s}:{v['argmax']:.4f}/{v['hungarian']:.4f}" for s, v in cell.items()), flush=True)
    atomic(out)


def hashlib_md5(text: str) -> str:
    """Return the MD5 of the whitespace-normalised text.

    Args:
        text: raw passage text.

    Returns:
        32-character hex digest.

    Examples::

        >>> len(hashlib_md5('a b')) == 32
        True
        >>> hashlib_md5(' A  b ') == hashlib_md5('a b')
        True
    """
    import hashlib

    return hashlib.md5(" ".join(str(text).strip().lower().split()).encode()).hexdigest()


if __name__ == "__main__":
    main()
