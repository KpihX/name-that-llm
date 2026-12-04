#!/usr/bin/env python3
"""Cross-prompt calibration on the novel pool: can labels from other prompts help?

The deployment proxy (tmp/415) trains a lexical backbone on official + 100k old
pool rows and scores 16,637 NOVEL prompts that the backbone never saw. This test
fits a 18-way LogisticRegression calibrator on the RAW decision scores of half
those novel prompts (labels only from the fitting prompts) and measures whether
it improves balanced accuracy on the untouched other half. Prompt-disjoint by
construction, so no label from a scored prompt enters any fit. If it works, the
same recipe is deployable at Kaggle runtime using the already-attached open_pool.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/416_cross_prompt_calibration.py  # doctest: +SKIP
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
from sklearn.linear_model import LogisticRegression, SGDClassifier

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"


def load_mod(name: str, alias: str) -> Any:
    """Load a numbered tmp/ helper module under a stable alias.

    Args:
        name: file name inside ``tmp/``.
        alias: import alias.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('414_deployment_proxy_novelpool.py', 'p414')  # doctest: +SKIP
        >>> callable(m.grouped)  # doctest: +SKIP
        True
    """
    path = ROOT / "tmp" / name
    spec = importlib.util.spec_from_file_location(alias, path)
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
    path = OUT / "cross_prompt_calibration_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Train the 415 backbone and test prompt-disjoint calibration on novel rows.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    p414 = load_mod("414_deployment_proxy_novelpool.py", "p414")
    p415 = load_mod("415_deployment_proxy_pooltrain.py", "p415")
    c2i = p414.C2I

    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    folds = np.load(ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy")
    fit = train[folds != 0]
    banned = {p415.hashlib_md5(t) for t in pd.concat([train["text"], fit["text"]])}
    pool = pd.read_parquet(ROOT / "assets/inputs/open_pool/ntl_open_pool.parquet", columns=["text", "model"])
    pool = pool[pool["model"].isin(c2i)]
    pool = pool[~pool["text"].map(lambda t: p415.hashlib_md5(t) in banned)]
    novel = p414.load_novel()
    nh = {p415.hashlib_md5(t) for t in novel["text"]}
    pool = pool[~pool["text"].map(lambda t: p415.hashlib_md5(t) in nh)]
    pool = pool.sample(n=min(100_000, len(pool)), random_state=42)

    texts = pd.concat([fit["text"], pool["text"]], ignore_index=True)
    labels = np.array([c2i[x] for x in pd.concat([fit["model"], pool["model"]], ignore_index=True)])
    wv = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True, strip_accents="unicode")
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=300_000, sublinear_tf=True)
    xtr = hstack([wv.fit_transform(texts), cv.fit_transform(texts)], format="csr")
    clf = SGDClassifier(loss="modified_huber", alpha=1e-5, max_iter=12, average=True, random_state=0)
    clf.fit(xtr, labels)
    scores = clf.decision_function(hstack([wv.transform(novel["text"]), cv.transform(novel["text"])], format="csr"))
    truth = np.array([c2i[x] for x in novel["model"]])
    # Some stage-1 rows have a null prompt_canon; cast to str so the key set is
    # homogeneous and a missing prompt becomes its own explicit group.
    prompts = novel["prompt_key"].fillna("__missing__").astype(str).reset_index(drop=True)
    keys = sorted(prompts.unique())
    rng = np.random.default_rng(42)
    fit_keys = set(rng.choice(np.array(keys), size=len(keys) // 2, replace=False))
    fit_mask = np.array([k in fit_keys for k in prompts])
    held = ~fit_mask
    print(f"novel_rows={len(novel)} prompts={len(keys)} fit_rows={fit_mask.sum()} held_rows={held.sum()}", flush=True)

    cal = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
    cal.fit(scores[fit_mask], truth[fit_mask])
    calibrated = cal.decision_function(scores)

    out: dict[str, Any] = {
        "fit_official_rows": len(fit),
        "fit_pool_rows": len(pool),
        "novel_rows": len(novel),
        "calibration_fit_rows": int(fit_mask.sum()),
        "held_rows": int(held.sum()),
        "prompt_disjoint": True,
        "held_raw_argmax": float((scores[held].argmax(1) == truth[held]).mean()),
        "held_cal_argmax": float((calibrated[held].argmax(1) == truth[held]).mean()),
        "by_k": {},
        "note": "label-free fit on OTHER prompts only; calibration candidate, not a gate signal",
    }
    for k in (1, 2, 3):
        cell = {}
        for seed in (0, 8000):
            raw_am, raw_hm = p414.grouped(scores[held], truth[held], prompts[held].reset_index(drop=True), k, seed)
            cal_am, cal_hm = p414.grouped(calibrated[held], truth[held], prompts[held].reset_index(drop=True), k, seed)
            cell[f"seed{seed}"] = {"raw": [raw_am, raw_hm], "cal": [cal_am, cal_hm]}
        out["by_k"][str(k)] = cell
        print(f"k={k} " + " ".join(f"{s}:raw{v['raw']}/cal{v['cal']}" for s, v in cell.items()), flush=True)
    atomic(out)


if __name__ == "__main__":
    main()
