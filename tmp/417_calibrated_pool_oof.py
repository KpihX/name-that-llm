#!/usr/bin/env python3
"""Fold-held OOF with a calibrator fitted ONLY on open-pool rows (other prompts).

tmp/416 showed that a calibrator fitted on labelled passages from OTHER prompts
raises unseen-prompt BA from ~0.42 to ~0.47-0.50. This script builds the
corresponding leakage-free official OOF: for each utkarsh prompt fold, a lexical
backbone is fit on official FIT rows plus 100k decontaminated old-pool rows; a
LogisticRegression calibrator is fit on the model's own scores for the POOL rows
only (never on the held-out fold), then applied to the held-out official fold.
The result is a (2699,18) log-probability OOF in canonical class order, ready for
scripts/canonical_gate.py and tmp/379_signal_stability.py.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/417_calibrated_pool_oof.py  # doctest: +SKIP
"""

from __future__ import annotations

import argparse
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

        >>> m = load_mod('415_deployment_proxy_pooltrain.py', 'p415')  # doctest: +SKIP
        >>> callable(m.hashlib_md5)  # doctest: +SKIP
        True
    """
    path = ROOT / "tmp" / name
    spec = importlib.util.spec_from_file_location(alias, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def atomic(obj: dict[str, Any], name: str) -> None:
    """Atomically persist a JSON result.

    Args:
        obj: serialisable result dict.
        name: file name inside ``assets/outputs``.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'}, 'probe_meta.json')  # doctest: +SKIP
    """
    path = OUT / name
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Build raw and pool-calibrated fold-held OOF matrices.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool-rows", type=int, default=100_000, help="decontaminated old-pool rows")
    parser.add_argument("--seed", type=int, default=42, help="pool subsample seed")
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    p414 = load_mod("414_deployment_proxy_novelpool.py", "p414")
    p415 = load_mod("415_deployment_proxy_pooltrain.py", "p415")
    c2i = p414.C2I

    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    folds = np.load(ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy")
    banned = {p415.hashlib_md5(t) for t in train["text"]}
    pool = pd.read_parquet(ROOT / "assets/inputs/open_pool/ntl_open_pool.parquet", columns=["text", "model"])
    pool = pool[pool["model"].isin(c2i)]
    pool = pool[~pool["text"].map(lambda t: p415.hashlib_md5(t) in banned)]
    pool = pool.sample(n=min(args.pool_rows, len(pool)), random_state=args.seed).reset_index(drop=True)
    print(f"pool_rows={len(pool)}", flush=True)

    y_all = np.array([c2i[m] for m in train["model"]])
    n = len(train)
    raw = np.full((n, 18), np.nan)
    calibrated = np.full((n, 18), np.nan)
    meta: dict[str, Any] = {"pool_rows": len(pool), "seed": args.seed, "folds": {}}

    pool_scores_by_fold: dict[int, np.ndarray] = {}
    for fold in range(5):
        held = folds == fold
        fit = ~held
        fit_text = pd.concat([train.loc[fit, "text"], pool["text"]], ignore_index=True)
        fit_y = np.concatenate([y_all[fit], np.array([c2i[m] for m in pool["model"]])])
        wv = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True, strip_accents="unicode")
        cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=300_000, sublinear_tf=True)
        xtr = hstack([wv.fit_transform(fit_text), cv.fit_transform(fit_text)], format="csr")
        clf = SGDClassifier(loss="modified_huber", alpha=1e-5, max_iter=12, average=True, random_state=0)
        clf.fit(xtr, fit_y)

        # Calibrator sees ONLY pool rows scored by this fold's backbone.
        xpool = hstack([wv.transform(pool["text"]), cv.transform(pool["text"])], format="csr")
        pool_scores = clf.decision_function(xpool)
        pool_scores_by_fold[fold] = pool_scores
        cal = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
        cal.fit(pool_scores, np.array([c2i[m] for m in pool["model"]]))

        xheld = hstack([wv.transform(train.loc[held, "text"]), cv.transform(train.loc[held, "text"])], format="csr")
        s = clf.decision_function(xheld)
        raw[held] = s
        calibrated[held] = cal.decision_function(s)
        meta["folds"][str(fold)] = {
            "rows": int(held.sum()),
            "raw_acc": float((s.argmax(1) == y_all[held]).mean()),
            "cal_acc": float((cal.decision_function(s).argmax(1) == y_all[held]).mean()),
        }
        print(f"fold{fold}: {meta['folds'][str(fold)]}", flush=True)

    for name, arr in (("417_poolcal_oof", calibrated), ("417_poolraw_oof", raw)):
        path = OUT / f"{name}.npy"
        tmp = path.with_suffix(".npy.tmp")
        with tmp.open("wb") as fh:
            np.save(fh, np.asarray(arr, dtype=float))
        tmp.replace(path)
    meta["outputs"] = ["417_poolcal_oof.npy", "417_poolraw_oof.npy"]
    meta["note"] = "calibrator fitted on pool rows only; held-out fold labels never enter any fit"
    atomic(meta, "417_calibrated_pool_oof_meta.json")


if __name__ == "__main__":
    main()
