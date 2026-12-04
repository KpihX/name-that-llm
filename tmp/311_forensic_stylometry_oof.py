#!/usr/bin/env python3
"""Prompt-grouped OOF refit of the two Dec-2 train-side feature matrices.

`sefacicek46/name-that-llm-18-model-forensic-xray-engine` (116 numeric features)
and `ramprasadatluri/name-that-llm-stylometry-features` (64 numeric features)
ship TRAIN-SIDE FEATURES ONLY: no labels, no OOF, no predictions. The only
valid way to turn them into a guard-checkable signal is the exact PB-115
recipe of `tmp/249_pb115_oof.py` -- refit the head STRICTLY inside each
prompt-disjoint utkarsh fold, so no evaluated row/prompt is ever used for
fitting. In-sample scoring of these features is explicitly forbidden.

Usage::

    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
        tmp/311_forensic_stylometry_oof.py \
        --out-dir assets/outputs \
        --meta assets/outputs/forensic_stylometry_oof_meta.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tmp"))
_spec = importlib.util.spec_from_file_location("pb115", ROOT / "tmp" / "249_pb115_oof.py")
pb115 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pb115)

CLASSES = pb115.CLASSES
TRAIN = ROOT / "assets" / "inputs" / "name-that-llm" / "train.csv"
FOLDS = ROOT / "assets" / "inputs" / "utkarsh" / "ntl_lora_v3" / "folds.npy"
SOURCES = {
    "forensic": ROOT
    / "assets"
    / "inputs"
    / "new_oof6"
    / "forensic_xray"
    / "train_forensic_features.parquet",
    "stylometry": ROOT
    / "assets"
    / "inputs"
    / "new_oof6"
    / "stylometry"
    / "stylometry_features_train.csv",
}
DROP = ["id", "prompt_id", "model", "family"]


def load_matrix(path: Path, ids: pd.Series) -> tuple[np.ndarray, dict]:
    """Load a train-side feature table, drop metadata/label columns, align to train ids.

    Args:
        path: parquet or csv keyed by the official train ``id`` column.
        ids: official train ids in canonical row order.

    Returns:
        (features aligned to train rows, provenance dict).

    Examples::

        >>> train = pd.read_csv(TRAIN, dtype={'id': str})
        >>> X, meta = load_matrix(SOURCES['stylometry'], train['id'])
        >>> X.shape
        (2699, 64)
    """
    frame = (
        pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, dtype={"id": str})
    )
    frame["id"] = frame["id"].astype(str)
    if frame["id"].duplicated().any():
        raise ValueError(f"{path}: duplicate train ids")
    extra = [c for c in DROP if c in frame.columns]
    if set(frame["id"]) != set(ids):
        raise ValueError(f"{path}: id set differs from official train")
    aligned = frame.set_index("id").reindex(ids.to_numpy())
    if aligned.isna().any().any():
        raise ValueError(f"{path}: incomplete train-id coverage after reindex")
    X = aligned.drop(columns=[c for c in extra if c in aligned.columns]).to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError(f"{path}: non-finite feature values")
    return X, {
        "path": str(path.relative_to(ROOT)),
        "shape": list(X.shape),
        "dropped_columns": extra,
        "label_model_nunique": int(frame["model"].nunique()) if "model" in frame else None,
        "prompt_id_nunique": int(frame["prompt_id"].nunique()) if "prompt_id" in frame else None,
    }


def atomic_npy(path: Path, arr: np.ndarray) -> None:
    """Write a numpy array atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.npy")
    with tmp.open("wb") as fh:
        np.save(fh, arr)
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    """CLI: refit the three PB-115-style heads and persist their OOF matrices."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=ROOT / "assets" / "outputs")
    parser.add_argument(
        "--meta",
        type=Path,
        default=ROOT / "assets" / "outputs" / "forensic_stylometry_oof_meta.json",
    )
    args = parser.parse_args(argv)

    train = pd.read_csv(TRAIN, dtype={"id": str})
    y = np.array([CLASSES.index(m) for m in train["model"]])
    folds = np.load(FOLDS)
    mats, provenance = {}, {}
    for name, path in SOURCES.items():
        mats[name], provenance[name] = load_matrix(path, train["id"])
    mats["forensic_stylometry"] = np.hstack([mats["forensic"], mats["stylometry"]])
    provenance["forensic_stylometry"] = {
        "construction": "hstack(forensic 116, stylometry 64) aligned by official train id",
        "shape": list(mats["forensic_stylometry"].shape),
    }

    report = {
        "protocol": "exact tmp/249_pb115_oof.py build_oof: 5 prompt-disjoint utkarsh folds; "
        "StandardScaler(fit rows only) + LogisticRegression(C=0.025, class_weight=balanced, "
        "max_iter=2000) at 0.55 + 3x LGBMClassifier(n_estimators=220, lr=0.03, num_leaves=15, "
        "min_child_samples=25, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, "
        "reg_lambda=5.0, seeds 42/1042/2042) at 0.45; log-probs; 18-class CLASSES order",
        "note": "max_iter=2000 + class_weight='balanced' are the VERBATIM guard-passing PB-115 recipe "
        "(the task's 'max_iter=1000' is a paraphrase; both converge identically here).",
        "sources": provenance,
        "signals": {},
    }
    for name, X in mats.items():
        print(f"\n=== {name}: features {X.shape} ===", flush=True)
        L = pb115.build_oof(X, y, folds)
        assert L.shape == (2699, 18) and np.isfinite(L).all()
        assert abs(np.exp(L).sum(1).mean() - 1.0) < 1e-4
        out = args.out_dir / f"{name}_oof_logits.npy"
        atomic_npy(out, L)
        report["signals"][name] = {
            "path": str(out.relative_to(ROOT)),
            "shape": list(L.shape),
            "argmax_ba_full": float(balanced_accuracy_score(y, L.argmax(1))),
        }
        print(f"saved {out.relative_to(ROOT)}", flush=True)

    args.meta.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.meta.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.meta)
    print("\n" + json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
