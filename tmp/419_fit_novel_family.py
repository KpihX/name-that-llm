#!/usr/bin/env python3
"""Fold-held 6-class family head fitted on the genuinely NOVEL labeled pool.

PURPOSE
-------
exp409 fitted the family head on PB-115 likelihood features and reached only
0.443 accuracy (0.499 centred); injected as a mass-preserving family prior its
best F3 was +0.002143 (FAILED).  This script replaces that weak head with a
TF-IDF word(1,2) + char_wb(3,5) LogisticRegression fitted on the 103,369
genuinely novel labeled passages built by exp412 (``novel_pool.parquet``).
The 18-way gate and its guards are untouched: this script only produces the
prompt-disjoint OOF family log-posterior ``q`` (2699, 6) and its 18-way
broadcast, which ``tmp/419_gate_family_prior.py`` consumes on the local box.

TWO PRE-DECLARED ARMS (fixed before any result was seen)
--------------------------------------------------------
* ``novel_only`` (PRIMARY): fit on the novel pool rows ONLY.  The pool was
  built with an exact normalized-MD5 filter against ALL official train text
  (``novelpool_build_meta.json``: 0 excluded, because the sources are novel),
  so no official row, held or fitted, is present in the fit corpus.  Because
  this corpus is fold-independent, one fit is mathematically identical to five
  per-fold fits; the loop below still evaluates each held fold separately and
  caches the identical estimator after the first fold.
* ``novel_plus_fit`` (SECONDARY robustness): fit on the novel pool rows UNION
  the four official FIT folds of the split being evaluated.  The held fold's
  rows and labels NEVER enter the fit.  Refit per fold as required.

No hyperparameter is tuned after seeing a result: word max_features=200000,
char max_features=400000, min_df=2/3, C=4.0, class_weight=balanced,
lbfgs/max_iter=200, seed 42.  Heavy work is remote-only (103k-row char TF-IDF);
this script refuses to run unless ``--allow-local`` is given explicitly.

ARGS
----
--pool / --train / --folds : remote scratch inputs (parquet/csv/npy).
--out-dir                  : remote atomic artifact directory.
--arm                      : ``novel_only`` (default) or ``novel_plus_fit``.
--C / --max-iter           : fixed LogisticRegression hyper-parameters.
--word-features / --char-features : fixed TF-IDF vocabulary caps.
--allow-local              : escape hatch for smoke tests on tiny data only.

RETURN
------
0 on success.  Atomically writes (``*.tmp`` -> ``os.replace``):
  ``<out-dir>/419_family_q_<arm>.npy``          (2699, 6) OOF log posterior
  ``<out-dir>/419_family_broadcast_<arm>.npy``  (2699, 18) family broadcast
  ``<out-dir>/419_fit_<arm>_meta.json``         family diagnostics + provenance

EXAMPLES
--------
    >>> # on an idle campus host, from /tmp/ntl/419_family/
    >>> # OMP_NUM_THREADS=4 /tmp/ntl/venv_512/bin/python \\
    >>> #     419_fit_novel_family.py --arm novel_only \\
    >>> #     --pool novel_pool.parquet --out-dir out          # doctest: +SKIP

    >>> # secondary pre-declared arm (official FIT rows added)
    >>> # OMP_NUM_THREADS=4 /tmp/ntl/venv_512/bin/python \\
    >>> #     419_fit_novel_family.py --arm novel_plus_fit     # doctest: +SKIP

    >>> FAM_NAMES
    ['claude', 'gemini', 'glm', 'gpt', 'kimi', 'qwen']
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score

# Public model taxonomy only: deterministic function of the 18 official names.
# Zero labels of evaluated rows, zero fitted parameters.
CLASSES = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]
FAM_NAMES = ["claude", "gemini", "glm", "gpt", "kimi", "qwen"]
NF = len(FAM_NAMES)


def family_of(model: str) -> str:
    """Map a canonical 18-way model name to its 6-way public family.

    Args:
        model: one string from ``CLASSES``.

    Returns:
        One of ``FAM_NAMES``.

    Examples::

        >>> family_of('claude-opus-5')
        'claude'
        >>> family_of('qwen3.8-max')
        'qwen'
    """
    if model.startswith("claude-"):
        return "claude"
    if model.startswith("gemini-"):
        return "gemini"
    if model.startswith("glm-"):
        return "glm"
    if model.startswith("gpt-"):
        return "gpt"
    if model.startswith("kimi-"):
        return "kimi"
    if model.startswith("qwen"):
        return "qwen"
    raise ValueError(f"unknown family for model {model!r}")


FAM_ID = np.array([FAM_NAMES.index(family_of(c)) for c in CLASSES], dtype=int)


def atomic_npy(path: Path, arr: np.ndarray) -> Path:
    """Write a finite float array atomically (``*.npy.tmp`` -> ``os.replace``).

    Args:
        path: final destination.
        arr: finite float array.

    Returns:
        The final path.

    Examples::

        >>> p = atomic_npy(Path('/tmp/419_a.npy'), np.zeros((2, 3)))  # doctest: +SKIP
        >>> np.load(p).shape  # doctest: +SKIP
        (2, 3)
    """
    if not np.isfinite(arr).all():
        raise ValueError(f"non-finite array for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npy.tmp")
    with tmp.open("wb") as fh:
        np.save(fh, np.asarray(arr, dtype=np.float64))
    os.replace(tmp, path)
    return path


def atomic_json(path: Path, obj: dict[str, Any]) -> Path:
    """Write a JSON report atomically (``*.json.tmp`` -> ``os.replace``).

    Args:
        path: final destination.
        obj: JSON-serialisable dictionary.

    Returns:
        The final path.

    Examples::

        >>> atomic_json(Path('/tmp/419_a.json'), {'ok': True}).exists()  # doctest: +SKIP
        True
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def build_vectorizers(word_features: int, char_features: int):
    """Return the two fixed TF-IDF vectorizers (no data-dependent choices).

    Args:
        word_features: cap on word 1-2 gram vocabulary.
        char_features: cap on char_wb 3-5 gram vocabulary.

    Returns:
        ``(word_vectorizer, char_vectorizer)``.

    Examples::

        >>> w, c = build_vectorizers(100, 100)
        >>> w.ngram_range, c.analyzer, c.ngram_range
        ((1, 2), 'char_wb', (3, 5))
    """
    word = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=word_features,
        sublinear_tf=True, strip_accents="unicode", lowercase=True,
        dtype=np.float32,
    )
    char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3,
        max_features=char_features, sublinear_tf=True, lowercase=True,
        dtype=np.float32,
    )
    return word, char


def make_clf(C: float, max_iter: int) -> LogisticRegression:
    """Return the fixed 6-class family logistic head.

    Args:
        C: fixed inverse-regularisation.
        max_iter: fixed solver iteration cap.

    Returns:
        A new sklearn estimator (unfitted).

    Examples::

        >>> make_clf(4.0, 200).C
        4.0
    """
    return LogisticRegression(
        C=C, class_weight="balanced", solver="lbfgs",
        max_iter=max_iter, tol=1e-3, random_state=42,
    )


def transform(texts: list[str], word, char) -> csr_matrix:
    """Transform passages with the two already-fitted vectorizers.

    Args:
        texts: list of raw passage strings.
        word: fitted word vectorizer.
        char: fitted char_wb vectorizer.

    Returns:
        CSR float32 matrix of hstacked word + char features.

    Examples::

        >>> w, c = build_vectorizers(100, 100)
        >>> x = w.fit_transform(['a b c', 'b c d'])
        >>> y = c.fit_transform(['a b c', 'b c d'])
        >>> transform(['a b c'], w, c).shape[0]
        1
    """
    return hstack([word.transform(texts), char.transform(texts)], format="csr")


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Fit the pre-declared arm, score all five prompt-disjoint folds, persist.

    Args:
        args: parsed CLI namespace (see module docstring).

    Returns:
        Atomic meta dictionary (also persisted).

    Examples::

        >>> run(argparse.Namespace(pool=Path('p'), train=Path('t'),
        ...     folds=Path('f'), out_dir=Path('/tmp/419'), arm='novel_only',
        ...     C=4.0, max_iter=200, word_features=200000,
        ...     char_features=400000))  # doctest: +SKIP
    """
    t0 = time.time()
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    pool = pd.read_parquet(args.pool, columns=["text", "model"])
    pool = pool[pool["model"].isin(CLASSES)].reset_index(drop=True)
    train = pd.read_csv(args.train, usecols=["id", "text", "model"])
    y_class = np.array([CLASSES.index(m) for m in train["model"]], dtype=int)
    yf_off = FAM_ID[y_class]
    folds = np.load(args.folds)
    if len(folds) != len(train) or len(np.unique(folds)) != 5:
        raise ValueError(f"bad folds {folds.shape}")

    novel_text = pool["text"].astype(str).tolist()
    yf_novel = np.array([FAM_NAMES.index(family_of(m)) for m in pool["model"]])
    off_text = train["text"].astype(str).tolist()

    word, char = build_vectorizers(args.word_features, args.char_features)
    tw = time.time()
    Xnov_w = word.fit_transform(novel_text)
    Xnov_c = char.fit_transform(novel_text)
    Xnov = hstack([Xnov_w, Xnov_c], format="csr")
    del Xnov_w, Xnov_c
    Xoff = transform(off_text, word, char)
    print(
        f"TF-IDF fit: novel={Xnov.shape} nnz={Xnov.nnz} "
        f"official={Xoff.shape} in {time.time() - tw:.1f}s",
        flush=True,
    )
    if Xnov.shape[0] != len(novel_text) or Xoff.shape[0] != len(off_text):
        raise ValueError("TF-IDF row count mismatch")

    q = np.full((len(train), NF), np.nan, dtype=float)
    fold_acc: dict[int, float] = {}
    fit_seconds: dict[int, float] = {}
    cached_clf = None  # novel_only: identical fit for all five folds
    for f in range(5):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        tf = time.time()
        if args.arm == "novel_only":
            if cached_clf is None:
                cached_clf = make_clf(args.C, args.max_iter)
                cached_clf.fit(Xnov, yf_novel)
                print(f"novel_only fit (cached for all folds): {time.time() - tf:.1f}s", flush=True)
            clf = cached_clf
            Xte = Xoff[te]
        elif args.arm == "novel_plus_fit":
            Xfit = vstack([Xnov, Xoff[tr]], format="csr")
            yfit = np.concatenate([yf_novel, yf_off[tr]])
            clf = make_clf(args.C, args.max_iter)
            clf.fit(Xfit, yfit)
            del Xfit, yfit
            Xte = Xoff[te]
            print(f"novel_plus_fit fold{f} fit: {time.time() - tf:.1f}s", flush=True)
        else:
            raise ValueError(f"unknown arm {args.arm}")
        proba = np.clip(clf.predict_log_proba(Xte), np.log(1e-12), 0.0)
        q[te] = proba
        fold_acc[f] = float(accuracy_score(yf_off[te], proba.argmax(1)))
        fit_seconds[f] = round(time.time() - tf, 1)
        print(f"fold{f}: family_acc={fold_acc[f]:.6f} rows={len(te)}", flush=True)

    if not np.isfinite(q).all():
        raise ValueError("non-finite family posterior")
    broadcast = q[:, FAM_ID]
    meta: dict[str, Any] = {
        "experiment": 419,
        "arm": args.arm,
        "hypothesis": "novel-pool-trained 6-way family posterior as a stronger "
        "mass-preserving prior than exp409's PB-115 family head",
        "pool": str(args.pool),
        "pool_rows": int(len(pool)),
        "pool_family_counts": {f: int((yf_novel == i).sum()) for i, f in enumerate(FAM_NAMES)},
        "official_rows": int(len(train)),
        "folds": "utkarsh ntl_lora_v3/folds.npy (540/540/540/539/540), fit 4 / predict 5th",
        "vectorizer": {
            "word": f"TfidfVectorizer(ngram=(1,2), min_df=2, max_features={args.word_features}, sublinear_tf)",
            "char": f"TfidfVectorizer(analyzer=char_wb, ngram=(3,5), min_df=3, max_features={args.char_features}, sublinear_tf)",
            "fitted_on": "novel pool only (same vectorizer for both arms)",
        },
        "head": f"LogisticRegression(C={args.C:g}, class_weight=balanced, lbfgs, max_iter={args.max_iter}, tol=1e-3, seed=42)",
        "family_acc_oof": float(accuracy_score(yf_off, q.argmax(1))),
        "family_ba_oof": float(balanced_accuracy_score(yf_off, q.argmax(1))),
        "family_acc_per_fold": fold_acc,
        "fit_seconds_per_fold": fit_seconds,
        "family_recall": {
            f: float((q.argmax(1)[yf_off == i] == i).mean())
            for i, f in enumerate(FAM_NAMES)
        },
        "q_path": str(out / f"419_family_q_{args.arm}.npy"),
        "broadcast_path": str(out / f"419_family_broadcast_{args.arm}.npy"),
        "elapsed_s": round(time.time() - t0, 1),
    }
    atomic_npy(out / f"419_family_q_{args.arm}.npy", q)
    atomic_npy(out / f"419_family_broadcast_{args.arm}.npy", broadcast)
    dest = atomic_json(out / f"419_fit_{args.arm}_meta.json", meta)
    print(f"family_acc_oof={meta['family_acc_oof']:.6f} ba={meta['family_ba_oof']:.6f} -> {dest}", flush=True)
    return meta


def main(argv: list[str] | None = None) -> int:
    """CLI wrapper with an explicit local-compute guard.

    Args:
        argv: CLI args (see module docstring).

    Returns:
        0 on success, 2 on a data/IO failure, 3 if local compute is not allowed.

    Examples::

        >>> main(['--arm', 'novel_only', '--pool', '/tmp/x/p.parquet',
        ...       '--allow-local'])  # doctest: +SKIP
        2
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pool", type=Path, default=Path("/tmp/ntl/419_family/novel_pool.parquet"))
    p.add_argument("--train", type=Path, default=Path("/tmp/ntl/419_family/train.csv"))
    p.add_argument("--folds", type=Path, default=Path("/tmp/ntl/419_family/folds.npy"))
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/ntl/419_family/out"))
    p.add_argument("--arm", choices=("novel_only", "novel_plus_fit"), default="novel_only")
    p.add_argument("--C", type=float, default=4.0)
    p.add_argument("--max-iter", type=int, default=200)
    p.add_argument("--word-features", type=int, default=200000)
    p.add_argument("--char-features", type=int, default=400000)
    p.add_argument("--allow-local", action="store_true")
    args = p.parse_args(argv)
    if not args.allow_local and not str(args.pool).startswith("/tmp/ntl/"):
        print("ERROR: heavy fit must run on an xssh host under /tmp/ntl/ (use --allow-local only for smoke tests)", file=sys.stderr)
        return 3
    try:
        run(args)
    except (OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    raise SystemExit(main())
