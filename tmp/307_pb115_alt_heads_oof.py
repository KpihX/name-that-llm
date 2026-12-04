#!/usr/bin/env python3
"""Alternative heads on the PB-115 115-feature matrix (pre-declared, prompt-OOF).

The published PB-115 head (``tmp/249_pb115_oof.py``: LR C=0.025 at 0.55 + 3x
LightGBM at 0.45) is the only head ever fitted on these 115 likelihood features.
This script pre-declares six alternatives and fits EACH strictly inside each
prompt-disjoint utkarsh fold (fit the four other folds, predict the fifth),
producing (2699, 18) log-probability matrices in canonical CLASSES order. No
outer0 tuning, no test data, no label of an evaluated fold used for fitting.

Pre-declared heads (fixed hyperparameters, no selection at runtime):

* ``hgb_l15``  HistGradientBoostingClassifier(max_iter=200, lr=0.06, l2=1.0,
               max_leaf_nodes=15, min_samples_leaf=20) on StandardScaler X.
* ``hgb_l31``  same with max_leaf_nodes=31.
* ``et500``    ExtraTreesClassifier(500 trees, min_samples_leaf=3,
               max_features=0.7) on raw X.
* ``svc_cal``  CalibratedClassifierCV(LinearSVC(C=0.5, balanced), sigmoid, cv=3)
               on StandardScaler X.
* ``rbf_pca``  SVC(RBF, C=5.0, gamma=scale, balanced) calibrated by 5-fold
               sigmoid CalibratedClassifierCV(ensemble=False) on PCA(40)
               of StandardScaler X (equivalent to SVC(probability=True)).
* ``famspec``  Per-family (claude/gemini/glm/gpt/other) LR specialists,
               equal 1/5 family prior, within-family multi-class probabilities.

Light CPU workload (2699 x 115, n_jobs=1): run with
``OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`` on the local
orchestration box; no GPU, no remote dispatch needed.

Usage::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      .venv/bin/python tmp/307_pb115_alt_heads_oof.py \
      --out-dir assets/outputs --meta assets/outputs/pb115_alt_heads_oof_meta.json

Examples (API)::

    >>> build_head_oof('hgb_l15', X, y, folds).shape
    (2699, 18)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

CLASSES = cg.CLASSES
K = len(CLASSES)
HEADS = ("hgb_l15", "hgb_l31", "et500", "svc_cal", "rbf_pca", "famspec")


def _load_pb115_module() -> object:
    """Load the PB-115 loader from its numeric filename via importlib."""
    path = ROOT / "tmp" / "249_pb115_oof.py"
    spec = importlib.util.spec_from_file_location("pb115_loader", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load PB-115 loader from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _family_groups() -> dict[str, list[int]]:
    """Map family name to canonical class indices (pre-declared grouping)."""
    families: dict[str, list[int]] = {"claude": [], "gemini": [], "glm": [], "gpt": [], "other": []}
    for i, name in enumerate(CLASSES):
        family = next((f for f in families if name.startswith(f)), "other")
        families[family].append(i)
    if any(len(v) == 0 for v in families.values()):
        raise RuntimeError("empty family in the pre-declared grouping")
    return families


def fit_predict(name: str, Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    """Fit one pre-declared head on fit rows and return class probabilities.

    Args:
        name: one of ``HEADS``.
        Xtr: PB-115 features of the fit folds.
        ytr: integer labels in CLASSES order for the fit folds.
        Xte: PB-115 features of the held-out fold.

    Returns:
        Float array ``(len(Xte), 18)`` of probabilities in CLASSES order.

    Examples::

        >>> X = np.random.default_rng(0).normal(size=(40, 115))
        >>> y = np.arange(40) % 18
        >>> p = fit_predict('et500', X, y, X[:4])
        >>> p.shape, bool(np.allclose(p.sum(1), 1.0))
        ((4, 18), True)
    """
    if name not in HEADS:
        raise ValueError(f"unknown head {name!r}")
    if name == "hgb_l15":
        model = make_pipeline(
            StandardScaler(),
            HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.06,
                l2_regularization=1.0,
                max_leaf_nodes=15,
                min_samples_leaf=20,
                early_stopping=False,
                random_state=42,
            ),
        )
        return model.fit(Xtr, ytr).predict_proba(Xte)
    if name == "hgb_l31":
        model = make_pipeline(
            StandardScaler(),
            HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.06,
                l2_regularization=1.0,
                max_leaf_nodes=31,
                min_samples_leaf=20,
                early_stopping=False,
                random_state=42,
            ),
        )
        return model.fit(Xtr, ytr).predict_proba(Xte)
    if name == "et500":
        model = ExtraTreesClassifier(
            n_estimators=500,
            min_samples_leaf=3,
            max_features=0.7,
            random_state=42,
            n_jobs=1,
        )
        return model.fit(Xtr, ytr).predict_proba(Xte)
    if name == "svc_cal":
        model = make_pipeline(
            StandardScaler(),
            CalibratedClassifierCV(
                estimator=LinearSVC(C=0.5, class_weight="balanced", max_iter=5000, random_state=42),
                method="sigmoid",
                cv=3,
            ),
        )
        return model.fit(Xtr, ytr).predict_proba(Xte)
    if name == "rbf_pca":
        model = make_pipeline(
            StandardScaler(),
            PCA(n_components=40, random_state=42),
            CalibratedClassifierCV(
                estimator=SVC(
                    C=5.0, kernel="rbf", gamma="scale", class_weight="balanced", random_state=42
                ),
                method="sigmoid",
                cv=5,
                ensemble=False,
            ),
        )
        return model.fit(Xtr, ytr).predict_proba(Xte)
    # famspec: equal per-family prior, within-family multi-class LR specialists.
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    proba = np.zeros((len(Xte), K), dtype=float)
    families = _family_groups()
    for fam, cols in families.items():
        mask = np.isin(ytr, cols)
        if len(cols) == 1:
            proba[:, cols[0]] = 1.0 / len(families)
            continue
        local = np.array([cols.index(v) for v in ytr[mask]])
        within = (
            LogisticRegression(C=0.05, class_weight="balanced", max_iter=2000, random_state=42)
            .fit(Xtr_s[mask], local)
            .predict_proba(Xte_s)
        )
        proba[:, cols] = within / len(families)
    return proba


def build_head_oof(
    name: str, X: np.ndarray, y: np.ndarray, folds: np.ndarray
) -> tuple[np.ndarray, dict[int, float]]:
    """Cross-fit one head over the five prompt-disjoint utkarsh folds.

    Args:
        name: pre-declared head name.
        X: PB-115 matrix aligned to official train rows.
        y: integer labels in CLASSES order.
        folds: utkarsh fold ids (prompt-disjoint).

    Returns:
        Tuple of (log-probability matrix, per-fold argmax balanced accuracy).

    Examples::

        >>> folds = np.arange(2699) % 5
        >>> X = np.random.default_rng(1).normal(size=(2699, 115))
        >>> y = np.arange(2699) % 18
        >>> L, _ = build_head_oof('et500', X, y, folds)
        >>> L.shape
        (2699, 18)
    """
    proba = np.zeros((len(y), K), dtype=float)
    detail: dict[int, float] = {}
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        p = np.asarray(fit_predict(name, X[tr], y[tr], X[te]), dtype=float)
        if p.shape != (len(te), K) or not np.isfinite(p).all():
            raise RuntimeError(f"{name} fold{f}: invalid probability matrix {p.shape}")
        if not np.allclose(p.sum(1), 1.0, atol=1e-4):
            raise RuntimeError(f"{name} fold{f}: probabilities do not sum to 1")
        proba[te] = np.clip(p, 1e-10, 1)
        detail[f] = float(balanced_accuracy_score(y[te], p.argmax(1)))
        print(f"{name} fold{f} n={len(te)} argmax_BA={detail[f]:.6f}", flush=True)
    return np.log(proba), detail


def _atomic_npy(path: Path, a: np.ndarray) -> None:
    """Write a numpy array atomically via a temp file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.npy")
    with tmp.open("wb") as fh:
        np.save(fh, a)
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    """CLI: fit all pre-declared heads and persist atomic OOF matrices + meta.

    Args:
        argv: optional args ``--out-dir`` and ``--meta``.

    Returns:
        0 on success, 2 on a data/alignment error.

    Examples::

        >>> main(['--help'])
        0
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=ROOT / "assets" / "outputs")
    parser.add_argument(
        "--meta", type=Path, default=ROOT / "assets" / "outputs" / "pb115_alt_heads_oof_meta.json"
    )
    args = parser.parse_args(argv)

    train = cg.context()["train"]
    y = np.array([CLASSES.index(m) for m in train["model"]])
    folds = np.load(ROOT / "assets" / "inputs" / "utkarsh" / "ntl_lora_v3" / "folds.npy")
    loader = _load_pb115_module()
    X = loader.load_features()
    if X.shape != (len(y), 115):
        raise RuntimeError(f"unexpected PB-115 shape {X.shape}")

    report: dict[str, object] = {
        "source_features": "lumibee/ntl-prefixb-full-115 via tmp/249_pb115_oof.py load_features()",
        "protocol": "prompt-disjoint utkarsh 5-fold OOF: fit 4 folds, predict 5th; log-probs in CLASSES order",
        "no_outer0_tuning": True,
        "no_test_data": True,
        "n_rows": int(len(y)),
        "classes": CLASSES,
        "heads": {},
    }
    for name in HEADS:
        L, detail = build_head_oof(name, X, y, folds)
        path = args.out_dir / f"{name}_oof.npy"
        _atomic_npy(path, L)
        entry = {
            "path": str(path.relative_to(ROOT)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "shape": list(L.shape),
            "fold_argmax_ba": detail,
            "full_argmax_ba": float(balanced_accuracy_score(y, L.argmax(1))),
        }
        report["heads"][name] = entry  # type: ignore[index]
        print(f"WROTE {path} sha256={entry['sha256'][:12]}", flush=True)

    args.meta.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.meta.with_name(f"{args.meta.stem}.atomic.json")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.meta)
    print(f"WROTE {args.meta}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
