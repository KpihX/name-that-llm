#!/usr/bin/env python3
"""exp505 remote CPU job: self-training / pseudo-label denoising of the novel pool.

NOVEL HYPOTHESIS (not tested in exp478): the 103,369-row novel pool carries noisy
18-way labels (fold-held official accuracy ~0.25-0.33 for the two sources).
exp478 tried a *margin* filter computed by the official-only SGD and failed F3.
Here a fold-held teacher emits soft pseudo-labels; we keep novel rows where the
teacher is confident AND its top-1 agrees with the noisy source label
(agreement filtering is the new mechanism), then train a compact student on
official-fit + kept novel rows and score the held-out official fold.

TEACHER SUBSTITUTION (DECLARED DEVIATION, NOT A CLAIM OF EQUIVALENCE)
-------------------------------------------------------------------
The deployable v47 mix (12 base signals + FAM + GLM) is a set of OOF matrices on
the 2699 official rows; it has no feature extractor for arbitrary novel text
(LoRA adapters / GLM likelihood files for 103k rows are not staged, and PB-115
needs per-fold GPU adapters far beyond this experiment's scope).  We therefore
use a FOLD-HELD COMPACT TEACHER: word(1,2)+char_wb(3,5) TF-IDF -> TruncatedSVD
(256) -> LogisticRegression(C=1.0, balanced), fitted ONLY on official rows with
folds != f.  Its max-softmax is the confidence; its argmax is the pseudo-label.
Every result below is for this substituted teacher, not for the 14-signal stack.

PRE-DECLARED CONFIGURATION (no eval tuning)
-------------------------------------------
* temperatures T in (1.0, 0.5) applied to teacher decision_function; thresholds
  in (0.6, 0.8) on the resulting max-softmax.
* agreement filter: teacher top-1 == noisy source label (canonical class order).
* arms per (T, threshold): official_only (no novel), filtered (agreement text),
  control (row-count-matched random novel rows, noisy labels, no filter).
* student: identical TF-IDF+SVD pipeline, LogisticRegression(C=1.0, balanced),
  fitted on official FIT rows (+ selected novel rows for filtered/control).
* leakage hygiene: novel rows whose normalized MD5 equals any official text are
  dropped; no held-out official text or label enters any fold's fit.

All heavy work is CPU-only and runs on the assigned xssh host under /tmp/ntl/505/.
Atomic per-fold/per-cell checkpoints allow lossless resume.

Examples::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
      venv/bin/python 505_selftrain_novel.py --in in --out out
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
from scipy.special import softmax
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# PIVOT (declared after observing exp505a under-confidence): the teacher's raw
# max-softmax never reaches 0.6 (measured max 0.238 at T=1, 0.555 at T=0.5), so
# the original grid kept 0 rows. The temperature grid is extended to sharpen the
# SAME teacher scores; the thresholds {0.6, 0.8} and the agreement mechanism are
# unchanged. Sharpening is monotone in confidence and never changes argmax.
TEMPS = tuple(
    float(x)
    for x in os.environ.get("EXP505_TEMPS", "1.0,0.5").split(",")
    if x.strip()
)
THRESHOLDS = (0.6, 0.8)
SVD_DIM = 256
SEED = 505_000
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
LR_KW: dict[str, Any] = {
    "C": 1.0,
    "class_weight": "balanced",
    "max_iter": 400,
    "solver": "lbfgs",
    "random_state": 0,
}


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
    """Normalized MD5 of a passage (identical to exp477/478).

    Args:
        text: raw passage text.

    Returns:
        32-character lowercase hex digest.

    Examples:

        >>> len(md5('A  b')) == 32
        True
        >>> md5('A  b') == md5('a b')
        True
    """
    return hashlib.md5(re.sub(r"\s+", " ", str(text).strip().lower()).encode()).hexdigest()


def cell_name(T: float, t: float) -> str:
    """Stable filename stem for a (temperature, threshold) cell.

    Args:
        T: teacher softmax temperature.
        t: confidence threshold.

    Returns:
        Stem such as ``T1p0_t0p6``.
    """
    return f"T{str(T).replace('.', 'p')}_t{str(t).replace('.', 'p')}"


def fit_student(
    Z_fit: np.ndarray,
    y_fit: np.ndarray,
    Z_eval: np.ndarray,
) -> np.ndarray:
    """Fit a compact LR student and return (n_eval, K) log-probabilities.

    Args:
        Z_fit: (n_fit, SVD_DIM) dense features for the student's training rows.
        y_fit: (n_fit,) integer labels in canonical class order.
        Z_eval: (n_eval, SVD_DIM) dense features for held-out official rows.

    Returns:
        (n_eval, 18) natural log-probabilities, canonical class order.
    """
    clf = LogisticRegression(**LR_KW)
    clf.fit(Z_fit, y_fit)
    p = np.clip(clf.predict_proba(Z_eval), 1e-12, 1.0)
    return np.log(p)


def main(argv: list[str] | None = None) -> int:
    """Run all five folds with per-fold atomic checkpoints.

    Args:
        argv: CLI args ``--in`` (staged inputs) and ``--out`` (atomic outputs).

    Returns:
        0 on success.

    Examples:

        >>> main(['--in', '/tmp/ntl/505/in', '--out', '/tmp/ntl/505/out'])  # doctest: +SKIP
    """
    t0 = time.time()
    ap = argparse.ArgumentParser(description="exp505 self-training on novel pool")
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
        raise RuntimeError("novel pool has labels outside canonical classes")

    blocked = {md5(x) for x in train["text"]}
    keep_mask = ~novel["text"].map(lambda x: md5(x) in blocked).to_numpy()
    pool = novel.loc[keep_mask].reset_index(drop=True)
    train_texts = [str(x) for x in train["text"]]
    train_y = np.array([c2i[str(x)] for x in train["model"]], dtype=np.int64)
    novel_texts = [str(x) for x in pool["text"]]
    novel_y = np.array([c2i[str(x)] for x in pool["model"]], dtype=np.int64)
    novel_src = pool["source"].to_numpy()

    report: dict[str, Any] = {
        "experiment": 505,
        "hypothesis": "self-training / pseudo-label denoising of noisy novel pool",
        "teacher": "FOLD-HELD compact TF-IDF(1,2)+(3,5) -> SVD256 -> LR(C=1,balanced); SUBSTITUTED for the 14-signal OOF stack (no extractor for arbitrary novel text)",
        "student": "same TF-IDF+SVD features, LR(C=1,balanced), fit on official-fit + selected novel",
        "temps": list(TEMPS),
        "thresholds": list(THRESHOLDS),
        "agreement_filter": "teacher top-1 == noisy source label",
        "classes_source": "canonical_classes.json copied from scripts/canonical_gate.CLASSES",
        "ref": 0.7436545527933395,
        "novel_rows_raw": int(len(novel)),
        "novel_rows_deduped": int(len(pool)),
        "novel_rows_dropped_exact_official_duplicate": int(len(novel) - len(pool)),
        "folds": {},
    }
    print(f"[505] pool={len(pool)} dropped={len(novel) - len(pool)}", flush=True)

    for f in range(5):
        flag = out / f"505_fold{f}_DONE.flag"
        te = np.where(folds == f)[0]
        fit = np.where(folds != f)[0]
        if flag.exists():
            print(f"[505] fold{f} already done (checkpoint), skip", flush=True)
            continue
        t1 = time.time()
        # Label-free TF-IDF fit on official FIT rows + all novel text; the
        # held-out official text never enters this fold's fit.
        wv = TfidfVectorizer(**WORD_KW)
        cv = TfidfVectorizer(**CHAR_KW)
        fit_texts = [train_texts[i] for i in fit] + novel_texts
        wv.fit(fit_texts)
        cv.fit(fit_texts)
        eval_texts = [train_texts[i] for i in te]
        # Transform fit rows, held-out rows and novel rows with the same basis.
        from scipy.sparse import hstack  # local import keeps module import light

        X_fit = hstack([wv.transform([train_texts[i] for i in fit]),
                        cv.transform([train_texts[i] for i in fit])], format="csr")
        X_te = hstack([wv.transform(eval_texts), cv.transform(eval_texts)], format="csr")
        X_nov = hstack([wv.transform(novel_texts), cv.transform(novel_texts)], format="csr")
        print(f"[505] fold{f} tfidf done {X_fit.shape} nnz={X_nov.nnz} ({time.time()-t1:.0f}s)", flush=True)

        svd = TruncatedSVD(n_components=SVD_DIM, n_iter=5, random_state=0)
        svd.fit(X_fit)
        Z_fit = svd.transform(X_fit).astype(np.float32)
        Z_te = svd.transform(X_te).astype(np.float32)
        Z_nov = svd.transform(X_nov).astype(np.float32)
        del X_fit, X_te, X_nov
        print(f"[505] fold{f} svd done ({time.time()-t1:.0f}s)", flush=True)

        teacher = LogisticRegression(**LR_KW)
        teacher.fit(Z_fit, train_y[fit])
        teach_te = teacher.predict_proba(Z_te)
        teacher_acc = float((teach_te.argmax(1) == train_y[te]).mean())
        logits_nov = teacher.decision_function(Z_nov)
        top1_base = logits_nov.argmax(1)
        agree_base = float((top1_base == novel_y).mean())

        fold_info: dict[str, Any] = {
            "n_official_fit": int(len(fit)),
            "n_eval": int(len(te)),
            "teacher_heldout_argmax_acc": teacher_acc,
            "teacher_novel_agreement_rate": agree_base,
            "cells": {},
        }
        # Official-only reference is shared across all cells in this fold.
        oof_official = fit_student(Z_fit, train_y[fit], Z_te)
        atomic_npy(out / f"505_fold{f}_official_only_oof.npy", oof_official)
        fold_info["official_only"] = {
            "path": f"505_fold{f}_official_only_oof.npy",
            "eval_argmax_acc": float((oof_official.argmax(1) == train_y[te]).mean()),
        }

        for T in TEMPS:
            p = softmax(logits_nov / T, axis=1)
            top1 = p.argmax(1)
            conf = p.max(1)
            fold_info[f"T{T}"] = {
                "conf_quantiles": {q: float(np.quantile(conf, q)) for q in (0.5, 0.9, 0.99, 1.0)},
            }
            for t in THRESHOLDS:
                mask = (conf >= t) & (top1 == novel_y)
                kept = np.where(mask)[0]
                stem = cell_name(T, t)
                cinfo: dict[str, Any] = {
                    "n_kept": int(len(kept)),
                    "kept_per_source": {
                        str(s): int((novel_src[kept] == s).sum())
                        for s in sorted(set(novel_src))
                    },
                }
                if len(kept) < K:
                    cinfo["status"] = "INSUFFICIENT"
                    fold_info["cells"][stem] = cinfo
                    print(f"[505] fold{f} {stem} kept={len(kept)} INSUFFICIENT", flush=True)
                    continue
                # Row-count-matched control: uniform random novel rows, noisy
                # labels, no confidence/agreement filter.
                rng = np.random.default_rng(SEED + f * 100 + int(T * 10) + int(t * 100))
                ctrl = np.sort(rng.choice(len(novel_y), size=len(kept), replace=False))
                for arm, idx in (("filtered", kept), ("control", ctrl)):
                    Ztr = np.concatenate([Z_fit, Z_nov[idx]], axis=0)
                    ytr = np.concatenate([train_y[fit], novel_y[idx]])
                    oof = fit_student(Ztr, ytr, Z_te)
                    name = f"505_fold{f}_{stem}_{arm}_oof.npy"
                    atomic_npy(out / name, oof)
                    cinfo[arm] = {
                        "path": name,
                        "n_novel_fit": int(len(idx)),
                        "eval_argmax_acc": float((oof.argmax(1) == train_y[te]).mean()),
                    }
                fold_info["cells"][stem] = cinfo
                print(
                    f"[505] fold{f} {stem} kept={len(kept)} "
                    f"fil={cinfo['filtered']['eval_argmax_acc']:.4f} "
                    f"ctl={cinfo['control']['eval_argmax_acc']:.4f} "
                    f"({time.time()-t1:.0f}s)",
                    flush=True,
                )
        atomic_json(out / f"505_fold{f}_meta.json", fold_info)
        flag.write_text("DONE\n")
        print(f"[505] fold{f} DONE ({time.time()-t1:.0f}s)", flush=True)

    report["elapsed_s"] = round(time.time() - t0, 1)
    atomic_json(out / "505_meta.json", report)
    (out / "505_DONE.flag").write_text("DONE\n")
    print(f"[505] ALL DONE in {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    raise SystemExit(main())
