#!/usr/bin/env python3
"""Fold-held signal trained on the class-capped 226k open pool + official fit rows.

All prior lexical retrains used the pool as a matched-clean eval proxy or as a
contaminated in-sample readout. This script trains a fold-held TF-IDF+LinearSVC
on a class-capped, decontaminated subset of the OPEN POOL (which ships true
``model`` labels) plus the 2160 official rows outside each fold, and predicts
the held fold. Zero held-fold labels enter the fit. Produces a (2699,18)
log-prob OOF for the canonical gate. Memory-safe: <=36k pool rows.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('f', 'tmp/395_fullpool_train_oof.py')  # doctest: +SKIP
"""

from __future__ import annotations

import argparse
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


def main(argv: list[str] | None = None) -> None:
    """Build the fold-held open-pool-trained OOF and gate it.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cap", type=int, default=CAP)
    ap.add_argument("--out", default="fullpool_train")
    args = ap.parse_args(argv)
    cap = args.cap
    ctx = cg.context()
    pool = pd.read_parquet(ROOT / "assets" / "inputs" / "open_pool" / "ntl_open_pool.parquet")
    train = ctx["train"]
    folds = ctx["folds"]
    y = ctx["y"]
    labels = list(cg.CLASSES)
    off_text = train["text"].astype(str).tolist()
    official_text = set(t.strip() for t in off_text)
    seen: set[str] = set()
    kept_text: list[str] = []
    kept_y: list[int] = []
    per_class: dict[int, int] = {}
    for text, model in zip(pool["text"].astype(str), pool["model"], strict=False):
        s = text.strip()
        if not s or s in official_text or s in seen:
            continue
        c = labels.index(model)
        if per_class.get(c, 0) >= cap:
            continue
        seen.add(s)
        kept_text.append(text)
        kept_y.append(c)
        per_class[c] = per_class.get(c, 0) + 1
    pool_y = np.array(kept_y)
    print(f"pool kept={len(kept_text)} per_class_min={min(per_class.values())}", flush=True)
    oof = np.full((ctx["N"], cg.K), np.nan)
    for f in range(5):
        te = np.where(folds == f)[0]
        tr = np.where(folds != f)[0]
        texts = [off_text[i] for i in tr] + kept_text
        yy = np.concatenate([y[tr], pool_y])
        wv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=100000)
        cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=100000)
        X = hstack([wv.fit_transform(texts), cv.fit_transform(texts)]).tocsr()
        clf = LinearSVC(C=0.5, class_weight="balanced", random_state=42, max_iter=3000).fit(X, yy)
        Xe = hstack([wv.transform([off_text[i] for i in te]), cv.transform([off_text[i] for i in te])]).tocsr()
        oof[te] = log_softmax(clf.decision_function(Xe), axis=1)
        print(f"fold{f} n={len(te)} argmax={(oof[te].argmax(1) == y[te]).mean():.6f}", flush=True)
    if not np.isfinite(oof).all():
        raise RuntimeError("non-finite OOF")
    dest = OUT / f"{args.out}_oof.npy"
    t = dest.with_suffix(".npy.tmp")
    with t.open("wb") as fh:
        np.save(fh, oof)
    t.replace(dest)
    guard = cg.guarded_accept(oof, args.out)
    print(json.dumps(guard, indent=2), flush=True)
    meta = OUT / f"{args.out}_meta.json"
    mt = meta.with_suffix(".json.tmp")
    mt.write_text(json.dumps({"source": f"open_pool class-capped {len(kept_text)} rows + official fit rows, TF-IDF word+char + LinearSVC C=0.5 balanced", "guard": guard}, indent=2) + "\n")
    mt.replace(meta)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
