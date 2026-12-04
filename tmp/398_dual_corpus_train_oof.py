#!/usr/bin/env python3
"""Fold-held signal trained on BOTH labeled external corpora + official fit rows.

`fullpool_train` (open pool, F3 +0.002756) and `matched_clean_train` (24k
matched rows, F3 -0.000540) were tested separately. This script combines both
as TRAINING data (class-capped pool 2000/class + all 24 443 matched rows,
decontaminated against official text) with the same fold-held TF-IDF+LinearSVC,
producing a (2699,18) log-prob OOF for the canonical gate.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('d', 'tmp/398_dual_corpus_train_oof.py')  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy.special import log_softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
CAP = 2000


def main() -> None:
    """Build the fold-held dual-corpus OOF and gate it.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ctx = cg.context()
    pool = pd.read_parquet(ROOT / "assets" / "inputs" / "open_pool" / "ntl_open_pool.parquet")
    ext = pd.read_parquet(ROOT / "assets" / "inputs" / "matched_clean" / "nlm_matched_clean.parquet")
    labels = list(cg.CLASSES)
    off_text = ctx["train"]["text"].astype(str).tolist()
    official_text = set(t.strip() for t in off_text)
    seen: set[str] = set()
    texts: list[str] = []
    ys: list[int] = []
    per_class: dict[int, int] = {}
    for text, model in zip(ext["text"].astype(str), ext["model"], strict=False):
        s = text.strip()
        if not s or s in official_text or s in seen:
            continue
        seen.add(s)
        texts.append(text)
        ys.append(labels.index(model))
    for text, model in zip(pool["text"].astype(str), pool["model"], strict=False):
        s = text.strip()
        if not s or s in official_text or s in seen:
            continue
        c = labels.index(model)
        if per_class.get(c, 0) >= CAP:
            continue
        seen.add(s)
        texts.append(text)
        ys.append(c)
        per_class[c] = per_class.get(c, 0) + 1
    ext_y = np.array(ys)
    print(f"external kept={len(texts)} (matched + pool cap {CAP})", flush=True)
    folds, y = ctx["folds"], ctx["y"]
    oof = np.full((ctx["N"], cg.K), np.nan)
    for f in range(5):
        te = np.where(folds == f)[0]
        tr = np.where(folds != f)[0]
        all_texts = [off_text[i] for i in tr] + texts
        yy = np.concatenate([y[tr], ext_y])
        wv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=120000)
        cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=120000)
        X = hstack([wv.fit_transform(all_texts), cv.fit_transform(all_texts)]).tocsr()
        clf = LinearSVC(C=0.5, class_weight="balanced", random_state=42, max_iter=3000).fit(X, yy)
        Xe = hstack([wv.transform([off_text[i] for i in te]), cv.transform([off_text[i] for i in te])]).tocsr()
        oof[te] = log_softmax(clf.decision_function(Xe), axis=1)
        print(f"fold{f} n={len(te)} argmax={(oof[te].argmax(1) == y[te]).mean():.6f}", flush=True)
    if not np.isfinite(oof).all():
        raise RuntimeError("non-finite OOF")
    dest = OUT / "dual_corpus_train_oof.npy"
    t = dest.with_suffix(".npy.tmp")
    with t.open("wb") as fh:
        np.save(fh, oof)
    t.replace(dest)
    guard = cg.guarded_accept(oof, "dual_corpus_train")
    print(json.dumps(guard, indent=2), flush=True)
    meta = OUT / "dual_corpus_train_meta.json"
    mt = meta.with_suffix(".json.tmp")
    mt.write_text(json.dumps({"source": "matched_clean 24443 + open_pool 2000/class + official fit, TF-IDF+LinearSVC", "guard": guard}, indent=2) + "\n")
    mt.replace(meta)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
