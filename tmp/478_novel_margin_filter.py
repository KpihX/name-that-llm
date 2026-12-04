#!/usr/bin/env python3
"""exp478 remote CPU job: pre-declared margin filter on the novel pool.

HYPOTHESIS (from exp477/449): the 103,369-row novel pool carries label noise
(per-source fold-held official accuracy only 0.25--0.33).  Removing low-
consistency novel rows before training may yield an encoder that generalizes
to unseen official prompts.  This script implements the PRE-DECLARED two-stage
filter; there is no eval tuning and no use of test data.

STAGE A (once, deterministic): fit TF-IDF word(1,2) + char_wb(3,5) + SGD
(modified_huber, alpha=1e-5, max_iter=12, average=True, random_state=0) on the
official train ONLY (2699 rows), score every deduplicated novel row, and set
margin = top1 - top2 of ``decision_function``.

STAGE B (per arm): keep novel rows with margin >= t for pre-declared
t in {0.3, 0.6, 1.0}.  For each official fold f, fit a FRESH TF-IDF+SGD with
the identical hyper-parameters on official FIT rows (folds != f) plus the kept
novel rows, and score the held-out rows (folds == f).  Assemble a (2699, 18)
OOF matrix in canonical CLASSES order.  A row-count-matched control arm (same
number of randomly sampled novel rows, no margin filter, fixed seed) is run
for every threshold so the filter effect is attributable.

ALL heavy work runs on the assigned xssh host under /tmp/ntl/478/.  No GPU,
no Kaggle writes, no docs/nbs/scripts modification.  Every artifact is
written atomically (temp file + os.replace).

Examples::

    # remote, one arm per process (run three concurrently on requin):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
      python 478_novel_margin_filter.py --arm 0.3 --in /tmp/ntl/478/in \\
      --out /tmp/ntl/478/out

    # local import (doctest-only; the heavy main() is never run here):
    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('e478', 'tmp/478_novel_margin_filter.py')  # doctest: +SKIP

"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

THRESHOLDS = (0.3, 0.6, 1.0)
SEED_BASE = 478_000
WORD_KW: dict[str, Any] = {
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_features": 100_000,
    "sublinear_tf": True,
    "strip_accents": "unicode",
}
CHAR_KW: dict[str, Any] = {
    "analyzer": "char_wb",
    "ngram_range": (3, 5),
    "min_df": 2,
    "max_features": 150_000,
    "sublinear_tf": True,
}
SGD_KW: dict[str, Any] = {
    "loss": "modified_huber",
    "alpha": 1e-5,
    "max_iter": 12,
    "average": True,
    "random_state": 0,
}


def atomic_npy(path: Path, arr: np.ndarray) -> None:
    """Atomically persist a NumPy array.

    Args:
        path: destination ``.npy`` path (parent is created if absent).
        arr: array to serialize.

    Returns:
        None.

    Examples::

        >>> import tempfile  # doctest: +SKIP
        >>> atomic_npy(Path('/tmp/x.npy'), np.zeros(3))  # doctest: +SKIP
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.npy")
    with tmp.open("wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    """Atomically persist a JSON object.

    Args:
        path: destination ``.json`` path (parent is created if absent).
        obj: JSON-serializable dictionary.

    Returns:
        None.

    Examples::

        >>> atomic_json(Path('/tmp/x.json'), {'ok': True})  # doctest: +SKIP
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.json")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def md5(text: str) -> str:
    """Normalized MD5 of a passage (identical normalizer to exp477).

    Args:
        text: raw passage text.

    Returns:
        32-character lowercase hex digest of the whitespace-collapsed,
        lowercased, stripped text.

    Examples::

        >>> len(md5('A  b')) == 32
        True
        >>> md5('A  b') == md5('a b')
        True
    """
    return hashlib.md5(re.sub(r"\s+", " ", str(text).strip().lower()).encode()).hexdigest()


def fit_features(texts: list[str]) -> tuple[Any, Any]:
    """Fit the pre-declared word+char TF-IDF pair on the given text list.

    Args:
        texts: training passages.

    Returns:
        Tuple ``(word_vectorizer, char_vectorizer)``, both fitted.

    Examples::

        >>> w, c = fit_features(['one two', 'three four'])  # doctest: +SKIP
        >>> w.transform(['one']).shape[0]  # doctest: +SKIP
        1
    """
    wv = TfidfVectorizer(**WORD_KW)
    cv = TfidfVectorizer(**CHAR_KW)
    wv.fit(texts)
    cv.fit(texts)
    return wv, cv


def transform(wv: Any, cv: Any, texts: list[str]) -> Any:
    """Transform passages into the pre-declared stacked CSR feature matrix.

    Args:
        wv: fitted word vectorizer.
        cv: fitted char vectorizer.
        texts: passages to transform.

    Returns:
        CSR matrix ``hstack([word, char])``.

    Examples::

        >>> w, c = fit_features(['one two', 'three four'])  # doctest: +SKIP
        >>> X = transform(w, c, ['one'])  # doctest: +SKIP
        >>> X.shape[0]  # doctest: +SKIP
        1
    """
    return hstack([wv.transform(texts), cv.transform(texts)], format="csr")


def fit_predict_scores(
    train_texts: list[str],
    train_y: np.ndarray,
    eval_texts: list[str],
) -> np.ndarray:
    """Fit a fresh TF-IDF+SGD and return (n_eval, n_class) decision scores.

    Args:
        train_texts: passages used for the TF-IDF fit and the SGD fit.
        train_y: integer labels in canonical class order.
        eval_texts: passages to score; excluded from every fit.

    Returns:
        NumPy array of ``decision_function`` scores, columns in canonical
        class order (the fitted classifier is given labels ``0..K-1``).

    Examples::

        >>> s = fit_predict_scores(['a b', 'c d'], np.array([0, 1]), ['a'])  # doctest: +SKIP
        >>> s.shape  # doctest: +SKIP
        (1, 2)
    """
    wv, cv = fit_features(train_texts)
    Xtr = transform(wv, cv, train_texts)
    Xev = transform(wv, cv, eval_texts)
    clf = SGDClassifier(**SGD_KW)
    clf.fit(Xtr, train_y)
    return np.asarray(clf.decision_function(Xev), dtype=np.float64)


def stage_a_margins(
    train_texts: list[str],
    train_y: np.ndarray,
    novel_texts: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Stage A: score every novel row with an official-only fit; get margins.

    Args:
        train_texts: all 2699 official passages.
        train_y: official integer labels (canonical order).
        novel_texts: deduplicated novel passages.

    Returns:
        Tuple ``(scores, margin)``.  ``scores`` is (n_novel, K); ``margin``
        is the difference between the largest and second-largest score in
        each row.

    Examples::

        >>> s, m = stage_a_margins(['a b', 'c d'], np.array([0, 1]), ['a'])  # doctest: +SKIP
        >>> m.shape == (1,)  # doctest: +SKIP
        True
    """
    scores = fit_predict_scores(train_texts, train_y, novel_texts)
    ordered = np.sort(scores, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    return scores, margin


def control_indices(n: int, seed: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Row-count-matched control: n novel rows sampled without replacement.

    Args:
        n: number of rows to sample (must be <= pool size).
        seed: deterministic seed derived from the threshold.
        rng: optional generator (passed by caller for reproducibility).

    Returns:
        Sorted array of n sampled row indices.

    Examples::

        >>> control_indices(3, 7).shape  # doctest: +SKIP
        (3,)
        >>> control_indices(0, 7).size  # doctest: +SKIP
        0
    """
    g = rng if rng is not None else np.random.default_rng(seed)
    return np.sort(g.choice(n_pool_global, size=n, replace=False))


# Filled once in main(); referenced by control_indices() for the pool size.
n_pool_global: int = 0


def main(argv: list[str] | None = None) -> int:
    """Run one threshold arm (filter + row-count-matched control) end to end.

    Args:
        argv: CLI args ``--arm`` (one of 0.3/0.6/1.0), ``--in`` (staged
            inputs), ``--out`` (atomic outputs).

    Returns:
        0 on success, 2 on a pre-declared invariant failure.

    Examples::

        >>> main(['--arm', '0.3', '--in', '/tmp/ntl/478/in', '--out', '/tmp/ntl/478/out'])  # doctest: +SKIP
    """
    global n_pool_global
    t0 = time.time()
    ap = argparse.ArgumentParser(description="exp478 novel margin filter (one arm)")
    ap.add_argument("--arm", required=True, choices=[str(t) for t in THRESHOLDS])
    ap.add_argument("--in", dest="indir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    t = float(args.arm)
    indir, out = args.indir, args.out
    out.mkdir(parents=True, exist_ok=True)

    classes = json.loads((indir / "canonical_classes.json").read_text())
    K = len(classes)
    c2i = {c: i for i, c in enumerate(classes)}
    train = pd.read_csv(indir / "train.csv")
    folds = np.load(indir / "folds.npy")
    novel = pd.read_parquet(indir / "novel_pool.parquet", columns=["text", "model", "source"])
    if len(train) != 2699 or folds.shape != (2699,) or K != 18:
        raise RuntimeError(f"unexpected shapes: train={len(train)} folds={folds.shape} K={K}")
    if set(novel["model"].unique()) - set(c2i):
        raise RuntimeError("novel pool has labels outside canonical classes")

    # Leakage hygiene: drop novel rows that exactly duplicate official text
    # (same normalizer as exp477).  No other dedup is applied.
    blocked = {md5(x) for x in train["text"]}
    keep_mask = ~novel["text"].map(lambda x: md5(x) in blocked).to_numpy()
    pool = novel.loc[keep_mask].reset_index(drop=True)
    n_pool_global = len(pool)
    train_texts = [str(x) for x in train["text"]]
    train_y = np.array([c2i[str(x)] for x in train["model"]], dtype=np.int64)
    novel_texts = [str(x) for x in pool["text"]]
    novel_y = np.array([c2i[str(x)] for x in pool["model"]], dtype=np.int64)

    print(f"[478 t={t}] pool={n_pool_global} dropped={len(novel)-n_pool_global}", flush=True)
    a_scores, margin = stage_a_margins(train_texts, train_y, novel_texts)
    atomic_npy(out / "478_stageA_scores.npy", a_scores)
    atomic_npy(out / "478_stageA_margin.npy", margin)

    kept_idx = np.where(margin >= t)[0]
    if len(kept_idx) < K:
        raise RuntimeError(f"t={t}: only {len(kept_idx)} kept rows (< {K}) -- arm infeasible")
    rng = np.random.default_rng(SEED_BASE + int(round(t * 100)))
    ctrl_idx = control_indices(len(kept_idx), SEED_BASE + int(round(t * 100)), rng=rng)
    print(
        f"[478 t={t}] kept={len(kept_idx)} control={len(ctrl_idx)} "
        f"margin_q={np.round(np.quantile(margin, [0.5, 0.9, 0.99]), 3).tolist()}",
        flush=True,
    )

    report: dict[str, Any] = {
        "threshold": t,
        "classes_source": "canonical_classes.json (copied from scripts/canonical_gate.CLASSES)",
        "classes": classes,
        "ref": 0.7436545527933395,
        "novel_rows_raw": int(len(novel)),
        "novel_rows_deduped": int(n_pool_global),
        "novel_rows_dropped_exact_official_duplicate": int(len(novel) - n_pool_global),
        "stageA": {
            "fit": "official train only (2699), modified_huber SGD average=True seed=0",
            "score": "decision_function; margin = top1 - top2",
            "margin_quantiles": {
                q: float(np.quantile(margin, q)) for q in (0.5, 0.9, 0.95, 0.99, 1.0)
            },
            "n_ge_threshold": int(len(kept_idx)),
        },
        "kept": {
            "n": int(len(kept_idx)),
            "per_class_counts": {
                c: int((novel_y[kept_idx] == i).sum()) for i, c in enumerate(classes)
            },
            "per_source_counts": {
                str(s): int((pool["source"].to_numpy()[kept_idx] == s).sum())
                for s in sorted(pool["source"].unique())
            },
        },
        "control": {
            "n": int(len(ctrl_idx)),
            "seed": int(SEED_BASE + int(round(t * 100))),
            "sampling": "uniform without replacement from deduped novel pool, no margin filter",
            "per_class_counts": {
                c: int((novel_y[ctrl_idx] == i).sum()) for i, c in enumerate(classes)
            },
        },
        "arms": {},
    }

    for arm_name, idx in (("filter", kept_idx), ("control", ctrl_idx)):
        oof = np.zeros((len(train), K), dtype=np.float64)
        fold_stats: dict[str, Any] = {}
        for f in range(5):
            te = np.where(folds == f)[0]
            fit = np.where(folds != f)[0]
            txt = [train_texts[i] for i in fit] + [novel_texts[i] for i in idx]
            y = np.concatenate([train_y[fit], novel_y[idx]])
            scores = fit_predict_scores(txt, y, [train_texts[i] for i in te])
            oof[te] = scores
            fold_stats[str(f)] = {
                "n_official_fit": int(len(fit)),
                "n_novel_fit": int(len(idx)),
                "n_eval": int(len(te)),
                "eval_argmax_acc": float((scores.argmax(1) == train_y[te]).mean()),
            }
            print(f"[478 t={t} {arm_name}] fold{f} done ({time.time()-t0:.0f}s)", flush=True)
        if not np.isfinite(oof).all():
            raise RuntimeError(f"t={t} {arm_name}: non-finite OOF")
        stem = f"478_{arm_name}_{str(t).replace('.', 'p')}_oof.npy"
        atomic_npy(out / stem, oof)
        report["arms"][arm_name] = {
            "path": stem,
            "shape": list(oof.shape),
            "full_argmax_ba": float((oof.argmax(1) == train_y).mean()),
            "folds": fold_stats,
        }

    report["elapsed_s"] = round(time.time() - t0, 1)
    atomic_json(out / f"478_arm_{str(t).replace('.', 'p')}_meta.json", report)
    (out / f"478_arm_{str(t).replace('.', 'p')}_DONE.flag").write_text("DONE\n")
    print(f"[478 t={t}] DONE in {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    raise SystemExit(main())
