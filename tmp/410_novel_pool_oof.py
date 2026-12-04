#!/usr/bin/env python3
"""Fold-held TF-IDF+LinearSVC OOF from two genuinely novel labeled pools.

PURPOSE
-------
Test whether two newly verified, non-overlapping labeled pools add decision mass
to the canonical Name That LLM gate. Three arms are PRE-DECLARED (no tuning on
any evaluation fold, no outer0 use, no test data):

  * ``no_new_pool``  -- official fit rows only (control: "without the new pool");
  * ``stage1_only``  -- official fit rows + 82,821 stage1-union novel rows
                        (pool_origin in openai_codex_gen / claude_code_gen /
                        nlm_pool_v5);
  * ``plus_newauth`` -- official fit rows + stage1 novel rows + 20,548
                        newauth_cg rows.

For every arm and every utkarsh prompt-disjoint fold f in 0..4, a TF-IDF
word(1,2) + char_wb(3,5) representation and a LinearSVC(C=0.5,
class_weight='balanced') are fitted strictly on rows OUTSIDE fold f, then used
to predict the 539/540 held-out official rows. Output is a (2699, 18) OOF matrix
in canonical CLASSES column order with log_softmax decision values, directly
consumable by ``scripts/canonical_gate.py:guarded_accept``.

Heavy work must run on ONE idle xssh host under /tmp/ntl/ (never on the local
orchestration workstation). Each fold is atomically checkpointed (temp file +
os.replace) so a crash/reboot resumes without recomputing.

ARGS
----
  --data-dir   directory holding train.csv, folds.npy, stage1_pool_union.parquet,
               newauth_cg.csv (default /tmp/ntl/ntl410_novelpool/data)
  --out-dir    destination for the atomic OOF npy + meta json
               (default /tmp/ntl/ntl410_novelpool/out)
  --arms       subset of the three pre-declared arms (default: all three)
  --max-features  cap per TF-IDF view, 100000 by default (matches tmp/395)

RETURN
------
Writes ``<arm>_oof.npy`` (2699,18) and ``<arm>_train_meta.json`` per arm to
``--out-dir``; prints per-fold held-out accuracy and pool row counts. Exit 0 on
success, 2 on data/alignment errors.

EXAMPLES
--------
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \\
      /tmp/ntl/venv/bin/python tmp/410_novel_pool_oof.py \\
      --data-dir /tmp/ntl/ntl410_novelpool/data \\
      --out-dir /tmp/ntl/ntl410_novelpool/out

    /tmp/ntl/venv/bin/python tmp/410_novel_pool_oof.py \\
      --arms plus_newauth --max-features 100000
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
from scipy.sparse import hstack
from scipy.special import log_softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

# Canonical 18-class order (verbatim copy of scripts/canonical_gate.CLASSES so
# this script is self-contained on the remote scratch host).
CLASSES = [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
]
NOVEL_ORIGINS = ("openai_codex_gen", "claude_code_gen", "nlm_pool_v5")
ARMS = ("no_new_pool", "stage1_only", "plus_newauth")
ARM_SOURCES: dict[str, tuple[str, ...]] = {
    "no_new_pool": (),
    "stage1_only": ("stage1",),
    "plus_newauth": ("stage1", "newauth"),
}


def atomic_npy(dest: Path, arr: np.ndarray) -> None:
    """Atomically persist a numpy array (temp file + os.replace)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".npy.tmp")
    with tmp.open("wb") as fh:
        np.save(fh, arr)
    tmp.replace(dest)


def atomic_json(dest: Path, obj: dict[str, Any]) -> None:
    """Atomically persist a JSON object (temp file + os.replace)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)


def norm_key(text: str) -> str:
    """Whitespace-normalized exact-match key used for decontamination."""
    return " ".join(str(text).split()).strip()


def load_all(data_dir: Path) -> dict[str, Any]:
    """Load official train/folds and the two staged novel pools.

    Args:
        data_dir: staged data directory.

    Returns:
        Dict with official texts/labels/folds and per-source novel texts/labels.

    Examples::

        >>> d = load_all(Path('/tmp/ntl/ntl410_novelpool/data'))  # doctest: +SKIP
        >>> len(d['stage1_text'])  # doctest: +SKIP
        82821
    """
    train = pd.read_csv(data_dir / "train.csv")
    missing = set(train["model"].unique()) - set(CLASSES)
    if missing:
        raise RuntimeError(f"unknown official labels: {missing}")
    folds = np.load(data_dir / "folds.npy")
    n = len(train)
    if folds.shape != (n,) or set(np.unique(folds)) != {0, 1, 2, 3, 4}:
        raise RuntimeError(f"bad folds {folds.shape} {np.unique(folds)}")
    y = np.array([CLASSES.index(m) for m in train["model"]], dtype=int)
    off_text = train["text"].astype(str).tolist()
    off_keys = {norm_key(t) for t in off_text}

    parquet = pd.read_parquet(
        data_dir / "stage1_pool_union.parquet", columns=["text", "model", "pool_origin"]
    )
    novel = parquet[parquet["pool_origin"].isin(NOVEL_ORIGINS)]
    stage1_text: list[str] = []
    stage1_y: list[int] = []
    seen = set(off_keys)
    origin_counts: dict[str, int] = {}
    for text, model, origin in zip(
        novel["text"].astype(str), novel["model"], novel["pool_origin"], strict=True
    ):
        if model not in CLASSES:
            raise RuntimeError(f"stage1 unknown label {model}")
        k = norm_key(text)
        if not k or k in seen:
            continue
        seen.add(k)
        stage1_text.append(text)
        stage1_y.append(CLASSES.index(model))
        origin_counts[str(origin)] = origin_counts.get(str(origin), 0) + 1

    cg = pd.read_csv(data_dir / "newauth_cg.csv")
    newauth_text: list[str] = []
    newauth_y: list[int] = []
    for text, model in zip(cg["text"].astype(str), cg["model"], strict=True):
        if model not in CLASSES:
            raise RuntimeError(f"newauth unknown label {model}")
        k = norm_key(text)
        if not k or k in seen:
            continue
        seen.add(k)
        newauth_text.append(text)
        newauth_y.append(CLASSES.index(model))

    return {
        "off_text": off_text,
        "y": y,
        "folds": folds,
        "N": n,
        "stage1_text": stage1_text,
        "stage1_y": np.array(stage1_y, dtype=int),
        "newauth_text": newauth_text,
        "newauth_y": np.array(newauth_y, dtype=int),
        "origin_counts": origin_counts,
        "raw_stage1_rows": int(len(novel)),
        "raw_newauth_rows": int(len(cg)),
    }


def run_arm(
    arm: str, d: dict[str, Any], out_dir: Path, max_features: int
) -> dict[str, Any]:
    """Fit one pre-declared arm, resuming from atomic per-fold checkpoints.

    Args:
        arm: one of ``ARMS``.
        d: loaded data dict from :func:`load_all`.
        out_dir: destination directory for OOF/meta artifacts.
        max_features: per-view TF-IDF vocabulary cap.

    Returns:
        Meta dict with pool counts, per-fold shape/accuracy and provenance.

    Examples::

        >>> meta = run_arm('stage1_only', d, Path('/tmp/out'), 100000)  # doctest: +SKIP
        >>> meta['oof_shape']  # doctest: +SKIP
        [2699, 18]
    """
    sources = ARM_SOURCES[arm]
    pool_text: list[str] = []
    pool_y: list[int] = []
    if "stage1" in sources:
        pool_text.extend(d["stage1_text"])
        pool_y.extend(d["stage1_y"].tolist())
    if "newauth" in sources:
        pool_text.extend(d["newauth_text"])
        pool_y.extend(d["newauth_y"].tolist())
    pool_y_arr = np.array(pool_y, dtype=int)
    if pool_y_arr.size and (
        pool_y_arr.min() < 0 or pool_y_arr.max() >= len(CLASSES) or len(pool_text) != len(pool_y_arr)
    ):
        raise RuntimeError(f"{arm}: bad pool label vector")

    dest = out_dir / f"{arm}_oof.npy"
    partial = out_dir / f"{arm}_oof.partial.npy"
    oof = np.load(partial) if partial.exists() else np.full((d["N"], len(CLASSES)), np.nan)
    if oof.shape != (d["N"], len(CLASSES)):
        raise RuntimeError(f"{arm}: bad checkpoint shape {oof.shape}")

    y, folds, off_text = d["y"], d["folds"], d["off_text"]
    fold_meta: dict[str, Any] = {}
    t0 = time.time()
    for f in range(5):
        te = np.where(folds == f)[0]
        if np.isfinite(oof[te]).all():
            fold_meta[str(f)] = {
                "n_rows": int(len(te)),
                "argmax_accuracy": float((oof[te].argmax(1) == y[te]).mean()),
                "cached": True,
            }
            print(f"{arm} fold{f} CACHED n={len(te)} acc={fold_meta[str(f)]['argmax_accuracy']:.6f}", flush=True)
            continue
        tr = np.where(folds != f)[0]
        texts = [off_text[i] for i in tr] + pool_text
        yy = np.concatenate([y[tr], pool_y_arr])
        wv = TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=max_features
        )
        cv = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=2,
            max_features=max_features,
        )
        X = hstack(
            [wv.fit_transform(texts), cv.fit_transform(texts)], format="csr", dtype=np.float32
        )
        clf = LinearSVC(
            C=0.5, class_weight="balanced", random_state=42, max_iter=3000
        ).fit(X, yy)
        Xe = hstack(
            [
                wv.transform([off_text[i] for i in te]),
                cv.transform([off_text[i] for i in te]),
            ],
            format="csr",
            dtype=np.float32,
        )
        oof[te] = log_softmax(clf.decision_function(Xe), axis=1)
        acc = float((oof[te].argmax(1) == y[te]).mean())
        fold_meta[str(f)] = {"n_rows": int(len(te)), "argmax_accuracy": acc, "cached": False}
        atomic_npy(partial, oof)
        print(
            f"{arm} fold{f} n={len(te)} train={len(texts)} features={X.shape[1]} "
            f"acc={acc:.6f} elapsed={time.time() - t0:.1f}s",
            flush=True,
        )
        del X, Xe, wv, cv, clf

    if not np.isfinite(oof).all():
        raise RuntimeError(f"{arm}: non-finite OOF cells")
    atomic_npy(dest, oof)
    meta = {
        "arm": arm,
        "sources": list(sources),
        "stage1_novel_rows": int(len(d["stage1_text"])) if "stage1" in sources else 0,
        "newauth_rows": int(len(d["newauth_text"])) if "newauth" in sources else 0,
        "official_fit_rows_per_fold": int(d["N"] - max(len(np.where(folds == f)[0]) for f in range(5))),
        "pool_origin_counts": d["origin_counts"] if "stage1" in sources else {},
        "raw_stage1_rows": d["raw_stage1_rows"],
        "raw_newauth_rows": d["raw_newauth_rows"],
        "max_features_per_view": max_features,
        "classifier": "LinearSVC(C=0.5, class_weight=balanced, max_iter=3000, seed=42)",
        "vectorizer": "word(1,2)+char_wb(3,5), sublinear_tf, min_df=2, per-fold fit, label-free",
        "oof_shape": list(oof.shape),
        "folds": fold_meta,
        "elapsed_s": round(time.time() - t0, 1),
        "provenance": "offset log_softmax(decision_function); official held-fold labels never in fit",
    }
    atomic_json(out_dir / f"{arm}_train_meta.json", meta)
    print(f"{arm} DONE oof={oof.shape} meta={out_dir / (arm + '_train_meta.json')}", flush=True)
    return meta


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: load staged data and fit all requested arms.

    Args:
        argv: optional CLI args (see module docstring).

    Returns:
        0 on success, 2 on a data error.

    Examples::

        >>> main([])  # doctest: +SKIP
        0
        >>> main(['--arms', 'no_new_pool'])  # doctest: +SKIP
        0
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=Path("/tmp/ntl/ntl410_novelpool/data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/ntl/ntl410_novelpool/out"))
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--max-features", type=int, default=100000)
    args = ap.parse_args(argv)
    try:
        d = load_all(args.data_dir)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(
        f"loaded official={d['N']} stage1_novel={len(d['stage1_text'])} "
        f"newauth={len(d['newauth_text'])} origins={d['origin_counts']}",
        flush=True,
    )
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for arm in args.arms:
        run_arm(arm, d, out_dir, args.max_features)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    raise SystemExit(main())
