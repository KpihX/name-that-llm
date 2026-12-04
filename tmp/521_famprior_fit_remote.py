#!/usr/bin/env python3
"""Fit the compact TF-IDF+SVD(256) 6-way family head on the NOVEL pool ONLY.

Novel hypothesis vs exp419/exp435: same genuinely-novel 103k-row labelled pool,
but a COMPACT word(1,2)+char_wb(3,5) -> randomized SVD(256) featurizer feeding
the 6-way family head, plus an AGREEMENT-FILTERED arm (novel rows whose noisy
18-way label family agrees with an out-of-fold predicted family). Outputs the
prompt-disjoint OOF family LOG-posterior (2699, 6) for both arms, to be consumed
locally as a log-space prior on the deployed v47 18-way mix.

ZERO official rows/labels enter either fit: official passages are scored only.
Heavy work runs only on an xssh host under /tmp/ntl/ (local box is orchestration).

Examples::

    OMP_NUM_THREADS=4 /tmp/ntl/521fam/venv/bin/python 521_famprior_fit_remote.py \\
        --in-dir /tmp/ntl/521fam/in --out-dir /tmp/ntl/521fam/out
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import KFold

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
    """Canonical 18-way model -> 6-way public family (deterministic)."""
    for fam in FAM_NAMES:
        if model.startswith(fam):
            return fam
    raise ValueError(f"unknown family for {model!r}")


FAM_ID = np.array([FAM_NAMES.index(family_of(c)) for c in CLASSES], dtype=int)


def atomic_npy(path: Path, arr: np.ndarray) -> Path:
    """Atomically persist a finite float array."""
    if not np.isfinite(arr).all():
        raise ValueError(f"non-finite array for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npy.tmp")
    with tmp.open("wb") as fh:
        np.save(fh, np.asarray(arr, dtype=np.float64))
    os.replace(tmp, path)
    return path


def atomic_json(path: Path, obj: dict[str, Any]) -> Path:
    """Atomically persist a JSON report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def make_clf() -> LogisticRegression:
    """Pre-declared fixed 6-way family head (no post-result tuning)."""
    return LogisticRegression(
        C=4.0, class_weight="balanced", solver="lbfgs",
        max_iter=200, tol=1e-3, random_state=42,
    )


def fit_vectorizers() -> tuple[TfidfVectorizer, TfidfVectorizer]:
    """Pre-declared compact featurizer: word(1,2) + char_wb(3,5)."""
    word = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=200000,
        sublinear_tf=True, strip_accents="unicode", lowercase=True, dtype=np.float32,
    )
    char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3,
        max_features=400000, sublinear_tf=True, lowercase=True, dtype=np.float32,
    )
    return word, char


def log_proba(clf: LogisticRegression, X: np.ndarray) -> np.ndarray:
    """Clipped log-posterior (2699,6)-like rows, finite."""
    return np.clip(clf.predict_log_proba(X), np.log(1e-12), 0.0)


def main() -> None:
    """Fit both arms, score five prompt-disjoint official folds, persist OOF q."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in-dir", type=Path, default=Path("/tmp/ntl/521fam/in"))
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/ntl/521fam/out"))
    args = ap.parse_args()
    t0 = time.time()
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    pool = pd.read_parquet(args.in_dir / "novel_pool.parquet", columns=["text", "model"])
    pool = pool[pool["model"].isin(CLASSES)].reset_index(drop=True)
    train = pd.read_csv(args.in_dir / "train.csv", usecols=["id", "text", "model"])
    yf_off = FAM_ID[np.array([CLASSES.index(m) for m in train["model"]], dtype=int)]
    folds = np.load(args.in_dir / "folds.npy")
    if len(folds) != len(train) or len(np.unique(folds)) != 5:
        raise ValueError(f"bad folds {folds.shape}")

    novel_text = pool["text"].astype(str).tolist()
    yf_novel = np.array([FAM_NAMES.index(family_of(m)) for m in pool["model"]], dtype=int)
    off_text = train["text"].astype(str).tolist()

    word, char = fit_vectorizers()
    tw = time.time()
    Xnw = word.fit_transform(novel_text)
    Xnc = char.fit_transform(novel_text)
    Xnov: csr_matrix = hstack([Xnw, Xnc], format="csr")
    del Xnw, Xnc
    Xoff = hstack([word.transform(off_text), char.transform(off_text)], format="csr")
    print(f"TF-IDF novel={Xnov.shape} nnz={Xnov.nnz} official={Xoff.shape} "
          f"in {time.time() - tw:.1f}s", flush=True)

    svd = TruncatedSVD(n_components=256, n_iter=5, algorithm="randomized", random_state=42)
    ts = time.time()
    Sn = svd.fit_transform(Xnov).astype(np.float32)
    So = svd.transform(Xoff).astype(np.float32)
    evr = float(np.sum(svd.explained_variance_ratio_))
    print(f"SVD(256) done in {time.time() - ts:.1f}s evr_sum={evr:.6f} "
          f"Sn={Sn.shape} So={So.shape}", flush=True)
    del Xnov, Xoff

    # --- PRIMARY arm: fit on ALL novel rows, score each held official fold ---
    clf_novel = make_clf()
    tf = time.time()
    clf_novel.fit(Sn, yf_novel)
    print(f"novel_only fit in {time.time() - tf:.1f}s", flush=True)
    q_novel = np.full((len(train), NF), np.nan, dtype=float)
    acc_novel: dict[int, float] = {}
    for f in range(5):
        te = np.where(folds == f)[0]
        q_novel[te] = log_proba(clf_novel, So[te])
        acc_novel[int(f)] = float(accuracy_score(yf_off[te], q_novel[te].argmax(1)))
        print(f"novel_only fold{f}: family_acc={acc_novel[int(f)]:.6f} rows={len(te)}", flush=True)

    # --- SECONDARY arm: AGREEMENT-FILTERED novel rows ---
    # OOF predicted family on novel via 3-fold CV (same unsupervised SVD features,
    # so no official row/label is ever used). Keep rows where the noisy 18-way
    # label's family agrees with the out-of-fold predicted family.
    oof_pred = np.full(len(Sn), -1, dtype=int)
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    ta = time.time()
    for tr, te in kf.split(Sn):
        c = make_clf()
        c.fit(Sn[tr], yf_novel[tr])
        oof_pred[te] = c.predict(Sn[te])
    if (oof_pred < 0).any():
        raise ValueError("incomplete novel OOF")
    agree = oof_pred == yf_novel
    print(f"agreement filter in {time.time() - ta:.1f}s: kept {int(agree.sum())}/{len(agree)} "
          f"({agree.mean():.6f})", flush=True)
    if agree.sum() < 1000:
        raise ValueError("too few agreement rows")
    clf_agree = make_clf()
    tf = time.time()
    clf_agree.fit(Sn[agree], yf_novel[agree])
    print(f"agree fit in {time.time() - tf:.1f}s", flush=True)
    q_agree = np.full((len(train), NF), np.nan, dtype=float)
    acc_agree: dict[int, float] = {}
    for f in range(5):
        te = np.where(folds == f)[0]
        q_agree[te] = log_proba(clf_agree, So[te])
        acc_agree[int(f)] = float(accuracy_score(yf_off[te], q_agree[te].argmax(1)))
        print(f"agree fold{f}: family_acc={acc_agree[int(f)]:.6f} rows={len(te)}", flush=True)

    if not (np.isfinite(q_novel).all() and np.isfinite(q_agree).all()):
        raise ValueError("non-finite family posterior")

    meta: dict[str, Any] = {
        "experiment": 521,
        "hypothesis": "compact TF-IDF+SVD(256) novel-pool family posterior as a "
        "log-space prior on the v47 18-way mix; plus agreement-filtered arm",
        "pool_rows": int(len(pool)),
        "pool_family_counts": {f: int((yf_novel == i).sum()) for i, f in enumerate(FAM_NAMES)},
        "official_rows": int(len(train)),
        "folds": "utkarsh ntl_lora_v3/folds.npy (540/540/540/539/540), fit 4 / predict 5th",
        "vectorizer": "word(1,2) min_df=2 max_features=200000 + char_wb(3,5) min_df=3 "
        "max_features=400000, sublinear_tf, fitted on NOVEL rows only",
        "svd": f"TruncatedSVD(n_components=256, randomized, n_iter=5, seed=42), evr_sum={evr:.6f}",
        "head": "LogisticRegression(C=4.0, class_weight=balanced, lbfgs, max_iter=200, "
        "tol=1e-3, seed=42) fitted ONLY on novel rows",
        "novel_only": {
            "family_acc_oof": float(accuracy_score(yf_off, q_novel.argmax(1))),
            "family_ba_oof": float(balanced_accuracy_score(yf_off, q_novel.argmax(1))),
            "family_acc_per_fold": acc_novel,
            "family_recall": {f: float((q_novel.argmax(1)[yf_off == i] == i).mean())
                              for i, f in enumerate(FAM_NAMES)},
        },
        "agree": {
            "kept_rows": int(agree.sum()),
            "kept_frac": float(agree.mean()),
            "family_acc_oof": float(accuracy_score(yf_off, q_agree.argmax(1))),
            "family_ba_oof": float(balanced_accuracy_score(yf_off, q_agree.argmax(1))),
            "family_acc_per_fold": acc_agree,
            "family_recall": {f: float((q_agree.argmax(1)[yf_off == i] == i).mean())
                              for i, f in enumerate(FAM_NAMES)},
        },
        "leak_provenance": "vectorizers, SVD and both LR heads fitted exclusively on "
        "novel_pool.parquet rows; official passages/labels only scored, never fitted",
        "elapsed_s": round(time.time() - t0, 1),
    }
    atomic_npy(out / "521_q_novel_svd.npy", q_novel)
    atomic_npy(out / "521_q_agree_svd.npy", q_agree)
    dest = atomic_json(out / "521_fit_meta.json", meta)
    print(f"DONE novel_acc={meta['novel_only']['family_acc_oof']:.6f} "
          f"agree_acc={meta['agree']['family_acc_oof']:.6f} -> {dest} "
          f"in {meta['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    main()
