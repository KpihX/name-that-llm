#!/usr/bin/env python3
"""Fold-held family-specialist head on TF-IDF features from official+open pool.

The most orthogonal guard-passing signal of the campaign was `famspec`
(per-family LR specialists on 115 PB-115 features, only 2699 train rows, corr
0.101). This applies the SAME family-specialist mechanism to TF-IDF word+char
features of the class-capped, decontaminated open pool (~36k rows) plus the
2160 official fit rows, evaluated on the prompt-disjoint held fold. A larger,
family-structured training corpus may yield a lower-correlation, more stable
signal than the plain LinearSVC pool classifier (F3 +0.0028, corr 0.665).

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('f', 'tmp/402_familyspec_pool.py')  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
CAP = 2000
FAMILIES = {
    "claude": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"],
    "gemini": ["gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "glm": ["glm-5.3", "glm-5.3-flash"],
    "gpt": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"],
    "other": ["kimi-k3", "qwen3.8-max"],
}


def main() -> None:
    """Build the fold-held family-specialist pool OOF and gate it.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ctx = cg.context()
    pool = pd.read_parquet(ROOT / "assets" / "inputs" / "open_pool" / "ntl_open_pool.parquet")
    labels = list(cg.CLASSES)
    off_text = ctx["train"]["text"].astype(str).tolist()
    official_text = set(t.strip() for t in off_text)
    seen: set[str] = set()
    texts: list[str] = []
    ys: list[int] = []
    per_class: dict[int, int] = {}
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
    pool_y = np.array(ys)
    print(f"pool kept={len(texts)}", flush=True)
    fam_cols = {fam: [labels.index(m) for m in names] for fam, names in FAMILIES.items()}
    oof = np.full((ctx["N"], cg.K), np.nan)
    for f in range(5):
        te = np.where(ctx["folds"] == f)[0]
        tr = np.where(ctx["folds"] != f)[0]
        all_texts = [off_text[i] for i in tr] + texts
        yy = np.concatenate([ctx["y"][tr], pool_y])
        wv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=80000)
        cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=80000)
        X = hstack([wv.fit_transform(all_texts), cv.fit_transform(all_texts)]).tocsr()
        Xe = hstack([wv.transform([off_text[i] for i in te]), cv.transform([off_text[i] for i in te])]).tocsr()
        proba = np.zeros((len(te), cg.K), dtype=float)
        for fam, cols in fam_cols.items():
            mask = np.isin(yy, cols)
            if len(cols) == 1:
                proba[:, cols[0]] = 1.0 / len(FAMILIES)
                continue
            local = np.array([cols.index(v) for v in yy[mask]])
            within = (
                LogisticRegression(C=0.05, class_weight="balanced", max_iter=2000, random_state=42)
                .fit(X[mask], local)
                .predict_proba(Xe)
            )
            proba[:, cols] = within / len(FAMILIES)
        oof[te] = np.log(np.clip(proba, 1e-12, 1))
        print(f"fold{f} n={len(te)} argmax={(oof[te].argmax(1) == ctx['y'][te]).mean():.6f}", flush=True)
    if not np.isfinite(oof).all():
        raise RuntimeError("non-finite OOF")
    dest = OUT / "familyspec_pool_oof.npy"
    t = dest.with_suffix(".npy.tmp")
    with t.open("wb") as fh:
        np.save(fh, oof)
    t.replace(dest)
    guard = cg.guarded_accept(oof, "familyspec_pool")
    print(json.dumps(guard, indent=2), flush=True)
    meta = OUT / "familyspec_pool_meta.json"
    mt = meta.with_suffix(".json.tmp")
    mt.write_text(json.dumps({"source": "family LR specialists on TF-IDF of official+36k pool", "guard": guard}, indent=2) + "\n")
    mt.replace(meta)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
