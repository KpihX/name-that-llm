#!/usr/bin/env python3
"""Prompt-grouped OOF refit of the public PB-115 GLM-likelihood readout.

The ``lumibee/ntl-prefixb-full-115`` asset ships 115 likelihood features for the
2699 official rows but no labels and no OOF. This script rebuilds the public
head (LR C=0.025 at 55% + three LightGBM seeds at 45%) strictly inside each
prompt-disjoint utkarsh fold, producing a leak-free candidate signal for the
canonical F1/F2/F3 guard. In-sample scoring of these features is forbidden.

Usage::

    .venv/bin/python tmp/249_pb115_oof.py \
        --out assets/outputs/pb115_oof_logits.npy \
        --meta assets/outputs/pb115_oof_meta.json

Examples (API)::

    >>> load_features(Path('assets/inputs/new_oof5/lumibee_prefixb115')).shape
    (2699, 115)
    >>> build_oof(X, y, folds).shape
    (2699, 18)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "assets" / "inputs" / "new_oof5" / "lumibee_prefixb115"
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


def load_features(base: Path = BASE) -> np.ndarray:
    """Load and align the 115 PB-115 features to official train row order.

    Args:
        base: directory containing ``flash_features.csv``, ``glm53_features.csv``
            and ``paired_token_features.parquet`` keyed by official train id.

    Returns:
        Float array of shape ``(2699, 115)``: 24 flash + 24 glm + 6 difference
        + 61 paired-token columns, in the published ``spec.json`` order.

    Examples::

        >>> load_features().shape
        (2699, 115)
        >>> bool(np.isfinite(load_features()).all())
        True
    """
    train = pd.read_csv(ROOT / "assets" / "inputs" / "name-that-llm" / "train.csv")
    ids = train["id"].astype(str)
    flash = pd.read_csv(base / "flash_features.csv").set_index("id")
    flash.index = flash.index.astype(str)
    glm = pd.read_csv(base / "glm53_features.csv").set_index("id")
    glm.index = glm.index.astype(str)
    paired = pd.read_parquet(base / "paired_token_features.parquet")
    paired.index = paired.index.astype(str)
    parts = []
    for frame in (flash, glm, paired):
        aligned = frame.reindex(ids.to_numpy())
        if aligned.isna().any().any():
            raise ValueError("PB-115 feature coverage is incomplete")
        parts.append(aligned)
    F = pd.concat(
        [p.add_prefix(f"{t}:") for p, t in zip(parts[:2], ("flash", "glm53"), strict=True)],
        axis=1,
    )
    for col in ("lp_mean", "lp_q50", "ent_mean", "top1", "logrank_mean", "fdg"):
        F[f"d:{col}"] = F[f"flash:{col}"] - F[f"glm53:{col}"]
    spec = json.loads((base / "spec.json").read_text())
    X54 = F.reindex(columns=spec["features_54"]).to_numpy(dtype=float)
    X61 = parts[2][spec["features_61"]].to_numpy(dtype=float)
    X = np.hstack([X54, X61])
    if X.shape != (len(train), 115):
        raise ValueError(f"unexpected PB-115 shape {X.shape}")
    return X


def build_oof(X: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Cross-fit the PB-115 head over prompt-disjoint folds.

    Args:
        X: feature matrix of shape ``(2699, 115)`` aligned to train rows.
        y: integer class labels of shape ``(2699,)`` in ``CLASSES`` order.
        folds: fold assignment array of shape ``(2699,)`` (utkarsh folds).

    Returns:
        Log-probability matrix of shape ``(2699, 18)``; each row was predicted
        by a head that never saw that row or its prompt during fitting.

    Examples::

        >>> L = build_oof(X, y, folds)
        >>> L.shape
        (2699, 18)
        >>> bool(np.allclose(np.exp(L).sum(1), 1.0, atol=1e-4))
        True
    """
    proba = np.zeros((len(y), 18), dtype=float)
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(C=0.025, class_weight="balanced", max_iter=2000)
        lr.fit(sc.transform(X[tr]), y[tr])
        p_lr = lr.predict_proba(sc.transform(X[te]))
        lgb_probs = []
        for seed in (42, 1042, 2042):
            model = LGBMClassifier(
                objective="multiclass",
                num_class=18,
                n_estimators=220,
                learning_rate=0.03,
                num_leaves=15,
                min_child_samples=25,
                subsample=0.8,
                colsample_bytree=0.7,
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=seed,
                verbose=-1,
                n_jobs=4,
            )
            model.fit(X[tr], y[tr])
            lgb_probs.append(model.predict_proba(X[te]))
        p = 0.55 * p_lr + 0.45 * np.mean(lgb_probs, axis=0)
        proba[te] = np.clip(p, 1e-10, 1)
        acc = float(balanced_accuracy_score(y[te], p.argmax(1)))
        print(f"fold{f} n={len(te)} argmax_BA={acc:.6f}", flush=True)
    return np.log(proba)


def main(argv: list[str] | None = None) -> int:
    """CLI: refit PB-115 and write an atomic leak-free OOF logit matrix.

    Args:
        argv: optional argument list with ``--out`` and ``--meta`` paths.

    Returns:
        0 on success, 2 on a data/alignment error.

    Examples::

        >>> main(['--out', '/tmp/pb115.npy'])
        0
        >>> main(['--help'])
        0
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=ROOT / "assets" / "outputs" / "pb115_oof_logits.npy"
    )
    parser.add_argument(
        "--meta", type=Path, default=ROOT / "assets" / "outputs" / "pb115_oof_meta.json"
    )
    args = parser.parse_args(argv)
    train = pd.read_csv(ROOT / "assets" / "inputs" / "name-that-llm" / "train.csv")
    y = np.array([CLASSES.index(m) for m in train["model"]])
    folds = np.load(ROOT / "assets" / "inputs" / "utkarsh" / "ntl_lora_v3" / "folds.npy")
    X = load_features()
    L = build_oof(X, y, folds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(f"{args.out.stem}.atomic.npy")
    with tmp.open("wb") as fh:
        np.save(fh, L)
    tmp.replace(args.out)
    meta = {
        "signal": "pb115_oof_logits",
        "source_asset": "lumibee/ntl-prefixb-full-115 (CC0-1.0, 2.75 MB)",
        "protocol": "prompt-grouped 5-fold, LR C=0.025 (0.55) + 3x LGB (0.45)",
        "shape": list(L.shape),
        "argmax_ba": float(balanced_accuracy_score(y, L.argmax(1))),
        "path": str(args.out),
    }
    mtmp = args.meta.with_suffix(".json.tmp")
    mtmp.write_text(json.dumps(meta, indent=2) + "\n")
    mtmp.replace(args.meta)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
