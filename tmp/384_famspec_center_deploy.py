#!/usr/bin/env python3
"""Fit the validated centered-famspec head on ALL 2699 train rows for deployment.

This is the deployment counterpart of ``tmp/383_famspec_centered.py`` (k=100
variant).  The recipe is reproduced verbatim:

* PB-115 115 features via ``tmp/249_pb115_oof.py::load_features``;
* label-free prompt centering with text-inferred groups k=100 via
  ``tmp/257_pb115_inferred_groups.py::infer_groups`` (no labels enter the
  centering statistic);
* the ``famspec`` head of ``tmp/307_pb115_alt_heads_oof.py``: StandardScaler,
  one LogisticRegression(C=0.05, class_weight='balanced', max_iter=2000,
  random_state=42) per family (claude/gemini/glm/gpt/other), equal 1/5 prior.

The fitted head is exported as a compact JSON data file (no LightGBM payload),
and a round-trip check asserts max abs probability difference < 1e-6 against
the in-memory sklearn model.  Light local CPU only; no GPU, no Kaggle writes.

Examples::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/384_famspec_center_deploy.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

CLASSES = cg.CLASSES
K = len(CLASSES)
K_GROUPS = 100
OUT_DIR = ROOT / "nbs"
HEAD_PATH = OUT_DIR / "famspec_center_deploy_head.json"
META_PATH = ROOT / "assets" / "outputs" / "famspec_center_deploy_build_meta.json"


def load_mod(alias: str, filename: str) -> Any:
    """Import a numbered tmp experiment module under a stable alias."""
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    if spec is None or spec.loader is None:
        raise ImportError(filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def family_groups() -> dict[str, list[int]]:
    """Replicate tmp/307::_family_groups exactly (pre-declared order)."""
    families: dict[str, list[int]] = {
        "claude": [], "gemini": [], "glm": [], "gpt": [], "other": []
    }
    for i, name in enumerate(CLASSES):
        family = next((f for f in families if name.startswith(f)), "other")
        families[family].append(i)
    if any(not v for v in families.values()):
        raise RuntimeError("empty family in the pre-declared grouping")
    return families


def fit_head(Xc: np.ndarray, y: np.ndarray) -> tuple[Any, dict[str, Any]]:
    """Fit scaler + 5 family LR specialists on centered features (full train)."""
    sc = StandardScaler().fit(Xc)
    Xs = sc.transform(Xc)
    families = family_groups()
    models: dict[str, Any] = {}
    payload: dict[str, Any] = {}
    for fam, cols in families.items():
        mask = np.isin(y, cols)
        if len(cols) == 1:
            models[fam] = None
            payload[fam] = {"cols": cols, "classes": cols, "coef": [[0.0] * Xc.shape[1]],
                            "intercept": [1.0]}
            continue
        local = np.array([cols.index(int(v)) for v in y[mask]])
        lr = LogisticRegression(
            C=0.05, class_weight="balanced", max_iter=2000, random_state=42
        ).fit(Xs[mask], local)
        models[fam] = lr
        payload[fam] = {
            "cols": [int(c) for c in cols],
            "classes": [int(c) for c in lr.classes_],
            "coef": lr.coef_.tolist(),
            "intercept": lr.intercept_.tolist(),
        }
    return (sc, models), payload


def reconstruct(head: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Reconstruct 18-class probabilities from the exported JSON head."""
    mean = np.asarray(head["scaler"]["mean"], dtype=np.float64)
    scale = np.asarray(head["scaler"]["scale"], dtype=np.float64)
    Xs = (np.asarray(X, dtype=np.float64) - mean) / scale
    n_fam = len(head["families"])
    p = np.zeros((len(Xs), K), dtype=np.float64)
    for fam in head["families_order"]:
        spec = head["families"][fam]
        cols = [int(c) for c in spec["cols"]]
        coef = np.asarray(spec["coef"], dtype=np.float64)
        inter = np.asarray(spec["intercept"], dtype=np.float64)
        if len(cols) == 1:
            p[:, cols[0]] = 1.0 / n_fam
            continue
        if coef.shape[0] == 1:
            # sklearn binary LogisticRegression stores one coefficient row:
            # column 0 = P(class_0) = 1-sigmoid(z), column 1 = sigmoid(z).
            z = np.clip(Xs @ coef[0] + float(inter[0]), -60.0, 60.0)
            s = 1.0 / (1.0 + np.exp(-z))
            within = np.stack([1.0 - s, s], axis=1)
        else:
            z = Xs @ coef.T + inter
            z -= z.max(axis=1, keepdims=True)
            e = np.exp(z)
            within = e / e.sum(axis=1, keepdims=True)
        p[:, cols] = within / n_fam
    return p


def main() -> int:
    """Fit, export and round-trip verify the centered-famspec deployment head."""
    m249 = load_mod("pb115_384", "249_pb115_oof.py")
    m257 = load_mod("groups_384", "257_pb115_inferred_groups.py")
    m307 = load_mod("alt_heads_384", "307_pb115_alt_heads_oof.py")

    ctx = cg.context()
    X = m249.load_features()
    y = np.asarray(ctx["y"], dtype=int)
    if X.shape != (len(y), 115):
        raise RuntimeError(f"unexpected PB-115 shape {X.shape}")
    families = m307._family_groups()
    if families != family_groups():
        raise RuntimeError("family grouping differs from tmp/307")

    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    groups = m257.infer_groups(texts, K_GROUPS)
    Xc = X.copy()
    centered_rows = 0
    for g in groups:
        if len(g) >= 2:
            Xc[g] -= Xc[g].mean(0, keepdims=True)
            centered_rows += len(g)
    if not np.isfinite(Xc).all():
        raise RuntimeError("non-finite centered features")

    (sc, models), fam_payload = fit_head(Xc, y)
    proba_expected = np.zeros((len(y), K), dtype=np.float64)
    n_fam = len(families)
    Xs = sc.transform(Xc)
    for fam, cols in families.items():
        mask = np.isin(y, cols)
        if len(cols) == 1:
            proba_expected[:, cols[0]] = 1.0 / n_fam
            continue
        local = np.array([cols.index(int(v)) for v in y[mask]])
        proba_expected[:, cols] = models[fam].predict_proba(Xs) / n_fam

    spec = json.loads(
        (ROOT / "assets" / "inputs" / "new_oof5" / "lumibee_prefixb115" / "spec.json").read_text()
    )
    features = list(spec["features_54"]) + list(spec["features_61"])
    if len(features) != 115:
        raise RuntimeError(f"unexpected spec feature count {len(features)}")
    head: dict[str, Any] = {
        "format": "famspec-center-deploy-head-v1",
        "source": "tmp/383 famspec_center_k100 recipe refit on all 2699 train rows",
        "classes": list(CLASSES),
        "n_features": 115,
        "k_groups": K_GROUPS,
        "features": features,
        "diff_features": list(spec["diff_features"]),
        "scaler": {"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist()},
        "families_order": list(families),
        "families": fam_payload,
        "head": {"C": 0.05, "max_iter": 2000, "random_state": 42, "n_families": n_fam},
        "centering": {
            "word_ngram": [1, 2],
            "char_analyzer": "char",
            "char_ngram": [3, 5],
            "min_df": 2,
            "sublinear_tf": True,
            "strip_accents": "unicode",
            "linkage": "average",
            "k": K_GROUPS,
            "min_group_size": 2,
        },
        "deployment": {"blend_weight": 0.35, "max_changed": 0.25, "clip_delta": 3.0},
        "n_rows_fit": int(len(y)),
        "centered_rows": int(centered_rows),
    }
    proba_rebuilt = reconstruct(head, Xc)
    diff = float(np.abs(proba_rebuilt - proba_expected).max())
    head["round_trip_max_abs_diff"] = diff
    if diff >= 1e-6:
        raise RuntimeError(f"round-trip mismatch {diff:.3e} >= 1e-6")
    if not np.allclose(proba_rebuilt.sum(axis=1), 1.0, atol=1e-6):
        raise RuntimeError("reconstructed probabilities do not sum to 1")
    if len(head["features"]) != 115:
        raise RuntimeError(f"bad feature count {len(head['features'])}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = HEAD_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(head, indent=1) + "\n", encoding="utf-8")
    tmp.replace(HEAD_PATH)

    meta = {
        "head_path": str(HEAD_PATH),
        "head_sha256": __import__("hashlib").sha256(HEAD_PATH.read_bytes()).hexdigest(),
        "format": head["format"],
        "classes": CLASSES,
        "n_features": 115,
        "k_groups": K_GROUPS,
        "n_rows_fit": int(len(y)),
        "centered_rows": int(centered_rows),
        "families": {f: len(v) for f, v in families.items()},
        "round_trip_max_abs_diff": diff,
        "bytes": HEAD_PATH.stat().st_size,
        "cv_signal": "assets/outputs/famspec_center_k100_oof.npy",
        "cv_gate": 0.7541106081900353,
        "stability": "fresh-seed/outer stability FAILS (winners=[]); calibration-tier candidate only",
    }
    META_PATH.parent.mkdir(parents=True, exist_ok=True)
    mt = META_PATH.with_suffix(".json.tmp")
    mt.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    mt.replace(META_PATH)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    raise SystemExit(main())
