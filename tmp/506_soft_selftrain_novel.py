#!/usr/bin/env python3
"""exp506 remote CPU job: SOFT pseudo-label self-training on the novel pool.

Complementary breadth-first arm to exp505.  exp505 keeps novel rows where a
fold-held teacher's top-1 agrees with the noisy source label and trains a
student with hard labels.  Here the novel rows carry the teacher's full 18-way
SOFT distribution as the training target — this is the literal "soft
pseudo-label" mechanism from the hypothesis.  The agreement/confidence filter
is identical and pre-declared; a row-count-matched control uses noisy hard
labels instead of soft targets, so the soft-target effect is attributable.

TEACHER SUBSTITUTION: as in exp505, the 14-signal v47 OOF stack has no feature
extractor for arbitrary novel text, so the teacher is a fold-held compact
TF-IDF word(1,2)+char_wb(3,5) -> SVD256 -> LogisticRegression(C=1,balanced),
fitted ONLY on official rows with folds != f.  Temperatures were extended after
exp505 showed the raw teacher is under-confident (max-softmax <= 0.24).

PRE-DECLARED CONFIGURATION (no eval tuning): temperatures from EXP505_TEMPS
(default 0.25,0.1,0.05); thresholds (0.6,0.8) on max-softmax; agreement filter
teacher top-1 == noisy source label; student Ridge(alpha=1.0) on the same
SVD256 features, official targets = one-hot, novel targets = teacher soft probs
(filtered) or noisy one-hot (control); exact-MD5 official duplicates removed.

All heavy work is CPU-only on the assigned idle xssh host under /tmp/ntl/506/.
Atomic per-fold/per-cell checkpoints allow lossless resume.

Examples::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
      venv/bin/python 506_soft_selftrain_novel.py --in in --out out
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
from scipy.special import log_softmax, softmax
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge

TEMPS = tuple(
    float(x)
    for x in os.environ.get("EXP505_TEMPS", "0.25,0.1,0.05").split(",")
    if x.strip()
)
THRESHOLDS = (0.6, 0.8)
SVD_DIM = 256
SEED = 506_000
WORD_KW: dict[str, Any] = {
    "ngram_range": (1, 2), "min_df": 2, "max_features": 100_000,
    "sublinear_tf": True, "strip_accents": "unicode",
}
CHAR_KW: dict[str, Any] = {
    "analyzer": "char_wb", "ngram_range": (3, 5), "min_df": 2,
    "max_features": 150_000, "sublinear_tf": True,
}
LR_KW: dict[str, Any] = {
    "C": 1.0, "class_weight": "balanced", "max_iter": 400,
    "solver": "lbfgs", "random_state": 0,
}
RIDGE_ALPHA = 1.0


def atomic_npy(path: Path, arr: np.ndarray) -> None:
    """Atomically persist a NumPy array.

    Args:
        path: destination ``.npy`` path.
        arr: finite array to serialize.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.npy")
    with tmp.open("wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    """Atomically persist a JSON object.

    Args:
        path: destination ``.json`` path.
        obj: JSON-serializable dictionary.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.json")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def md5(text: str) -> str:
    """Normalized MD5 of a passage (identical to exp477/478/505).

    Args:
        text: raw passage text.

    Returns:
        32-character lowercase hex digest.
    """
    return hashlib.md5(re.sub(r"\s+", " ", str(text).strip().lower()).encode()).hexdigest()


def cell_name(T: float, t: float) -> str:
    """Stable filename stem for a (temperature, threshold) cell.

    Args:
        T: teacher softmax temperature.
        t: confidence threshold.

    Returns:
        Stem such as ``T0p25_t0p6``.
    """
    return f"T{str(T).replace('.', 'p')}_t{str(t).replace('.', 'p')}"


def fit_soft_student(
    Z_off: np.ndarray,
    y_off: np.ndarray,
    Z_nov: np.ndarray | None,
    Y_nov: np.ndarray | None,
    Z_eval: np.ndarray,
    K: int,
) -> np.ndarray:
    """Fit Ridge with one-hot official targets and soft/hard novel targets.

    Args:
        Z_off: (n_off, SVD_DIM) official-fit features.
        y_off: (n_off,) official-fit labels.
        Z_nov: novel features, or None for the official-only arm.
        Y_nov: (n_nov, K) novel targets (teacher soft probs or noisy one-hot).
        Z_eval: (n_eval, SVD_DIM) held-out official features.
        K: number of classes.

    Returns:
        (n_eval, K) log-probabilities in canonical class order.
    """
    y_off_one = np.zeros((len(y_off), K), dtype=np.float64)
    y_off_one[np.arange(len(y_off)), y_off] = 1.0
    if Z_nov is None or Y_nov is None:
        Ztr, Ytr = Z_off, y_off_one
    else:
        Ztr = np.concatenate([Z_off, Z_nov], axis=0)
        Ytr = np.concatenate([y_off_one, Y_nov], axis=0)
    clf = Ridge(alpha=RIDGE_ALPHA)
    clf.fit(Ztr, Ytr)
    return log_softmax(np.asarray(clf.predict(Z_eval)), axis=1)


def main(argv: list[str] | None = None) -> int:
    """Run all five folds with per-fold atomic checkpoints.

    Args:
        argv: CLI args ``--in`` (staged inputs) and ``--out`` (atomic outputs).

    Returns:
        0 on success.
    """
    t0 = time.time()
    ap = argparse.ArgumentParser(description="exp506 soft pseudo-label self-training")
    ap.add_argument("--in", dest="indir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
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
        raise RuntimeError("novel pool labels outside canonical classes")

    blocked = {md5(x) for x in train["text"]}
    keep_mask = ~novel["text"].map(lambda x: md5(x) in blocked).to_numpy()
    pool = novel.loc[keep_mask].reset_index(drop=True)
    train_texts = [str(x) for x in train["text"]]
    train_y = np.array([c2i[str(x)] for x in train["model"]], dtype=np.int64)
    novel_texts = [str(x) for x in pool["text"]]
    novel_y = np.array([c2i[str(x)] for x in pool["model"]], dtype=np.int64)
    novel_src = pool["source"].to_numpy()

    report: dict[str, Any] = {
        "experiment": 506,
        "hypothesis": "soft pseudo-label self-training / denoising of the noisy novel pool",
        "teacher": "FOLD-HELD compact TF-IDF+SVD256+LR(C=1,balanced); SUBSTITUTED for the 14-signal stack",
        "student": "Ridge(alpha=1.0) on SVD256; official one-hot + novel teacher SOFT targets",
        "temps": list(TEMPS),
        "thresholds": list(THRESHOLDS),
        "agreement_filter": "teacher top-1 == noisy source label",
        "ref": 0.7436545527933395,
        "novel_rows_raw": int(len(novel)),
        "novel_rows_deduped": int(len(pool)),
        "novel_rows_dropped_exact_official_duplicate": int(len(novel) - len(pool)),
        "folds": {},
    }
    print(f"[506] pool={len(pool)} dropped={len(novel)-len(pool)}", flush=True)

    for f in range(5):
        flag = out / f"506_fold{f}_DONE.flag"
        te = np.where(folds == f)[0]
        fit = np.where(folds != f)[0]
        if flag.exists():
            print(f"[506] fold{f} already done, skip", flush=True)
            continue
        t1 = time.time()
        from scipy.sparse import hstack

        wv = TfidfVectorizer(**WORD_KW)
        cv = TfidfVectorizer(**CHAR_KW)
        fit_texts = [train_texts[i] for i in fit] + novel_texts
        wv.fit(fit_texts)
        cv.fit(fit_texts)
        X_fit = hstack([wv.transform([train_texts[i] for i in fit]),
                        cv.transform([train_texts[i] for i in fit])], format="csr")
        X_te = hstack([wv.transform([train_texts[i] for i in te]),
                       cv.transform([train_texts[i] for i in te])], format="csr")
        X_nov = hstack([wv.transform(novel_texts), cv.transform(novel_texts)], format="csr")
        print(f"[506] fold{f} tfidf done nnz={X_nov.nnz} ({time.time()-t1:.0f}s)", flush=True)

        svd = TruncatedSVD(n_components=SVD_DIM, n_iter=5, random_state=0)
        svd.fit(X_fit)
        Z_fit = svd.transform(X_fit).astype(np.float32)
        Z_te = svd.transform(X_te).astype(np.float32)
        Z_nov = svd.transform(X_nov).astype(np.float32)
        del X_fit, X_te, X_nov

        teacher = LogisticRegression(**LR_KW)
        teacher.fit(Z_fit, train_y[fit])
        teacher_acc = float((teacher.predict_proba(Z_te).argmax(1) == train_y[te]).mean())
        logits_nov = teacher.decision_function(Z_nov)
        agree_base = float((logits_nov.argmax(1) == novel_y).mean())
        fold_info: dict[str, Any] = {
            "n_official_fit": int(len(fit)),
            "n_eval": int(len(te)),
            "teacher_heldout_argmax_acc": teacher_acc,
            "teacher_novel_agreement_rate": agree_base,
            "cells": {},
        }

        oof_official = fit_soft_student(Z_fit, train_y[fit], None, None, Z_te, K)
        atomic_npy(out / f"506_fold{f}_official_only_oof.npy", oof_official)
        fold_info["official_only"] = {
            "path": f"506_fold{f}_official_only_oof.npy",
            "eval_argmax_acc": float((oof_official.argmax(1) == train_y[te]).mean()),
        }

        for T in TEMPS:
            p = softmax(logits_nov / T, axis=1)
            top1 = p.argmax(1)
            conf = p.max(1)
            for t in THRESHOLDS:
                mask = (conf >= t) & (top1 == novel_y)
                kept = np.where(mask)[0]
                stem = cell_name(T, t)
                cinfo: dict[str, Any] = {
                    "n_kept": int(len(kept)),
                    "kept_per_source": {
                        str(s): int((novel_src[kept] == s).sum()) for s in sorted(set(novel_src))
                    },
                }
                if len(kept) < K:
                    cinfo["status"] = "INSUFFICIENT"
                    fold_info["cells"][stem] = cinfo
                    continue
                rng = np.random.default_rng(SEED + f * 100 + int(T * 10) + int(t * 100))
                ctrl = np.sort(rng.choice(len(novel_y), size=len(kept), replace=False))
                hard_one = np.zeros((len(kept), K), dtype=np.float64)
                hard_one[np.arange(len(kept)), novel_y[ctrl]] = 1.0
                # filtered: teacher SOFT targets; control: noisy hard one-hot.
                for arm, idx, targets in (
                    ("filtered", kept, p[kept]),
                    ("control", ctrl, hard_one),
                ):
                    oof = fit_soft_student(Z_fit, train_y[fit], Z_nov[idx], targets, Z_te, K)
                    name = f"506_fold{f}_{stem}_{arm}_oof.npy"
                    atomic_npy(out / name, oof)
                    cinfo[arm] = {
                        "path": name,
                        "n_novel_fit": int(len(idx)),
                        "eval_argmax_acc": float((oof.argmax(1) == train_y[te]).mean()),
                    }
                fold_info["cells"][stem] = cinfo
                print(
                    f"[506] fold{f} {stem} kept={len(kept)} "
                    f"fil={cinfo['filtered']['eval_argmax_acc']:.4f} "
                    f"ctl={cinfo['control']['eval_argmax_acc']:.4f} "
                    f"({time.time()-t1:.0f}s)",
                    flush=True,
                )
        atomic_json(out / f"506_fold{f}_meta.json", fold_info)
        flag.write_text("DONE\n")
        print(f"[506] fold{f} DONE ({time.time()-t1:.0f}s)", flush=True)

    report["elapsed_s"] = round(time.time() - t0, 1)
    atomic_json(out / "506_meta.json", report)
    (out / "506_DONE.flag").write_text("DONE\n")
    print(f"[506] ALL DONE in {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    raise SystemExit(main())
