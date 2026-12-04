#!/usr/bin/env python3
"""Cross-fitted nonlinear readouts on halley fold-held 14B features.

The published ``centered`` head is a linear map on prompt-centered features.
This experiment asks whether a nonlinear head (RBF-SVM or an MLP on a PCA
bottleneck), trained on four folds and applied to the fifth, produces a
genuinely orthogonal fold-held signal. All features are already fold-held:
the adapter that produced fold k's features never saw fold k's labels.

Protocol: for each outer fold k, center features within each prompt group of
that fold (label-free), fit PCA + classifier on the other four folds' centered
features, predict fold k, and assemble a (2699, 18) log-probability OOF matrix.
The matrix is written atomically and then gated with ``scripts/canonical_gate.py``.

Examples:
    >>> build_oof("halley_lora14b_e2", "rbf")  # doctest: +SKIP
    saves assets/outputs/halley_e2_rbf_oof.npy (2699, 18) float32
    >>> build_oof("halley_lora14b_e2", "mlp")  # doctest: +SKIP
    saves assets/outputs/halley_e2_mlp_oof.npy (2699, 18) float32
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "assets" / "inputs"
OUT = ROOT / "assets" / "outputs"
FEA = IN / "halley_rebuild"
CLASSES = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
    "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
    "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max",
]


def feature_paths(model: str) -> dict[str, Path]:
    """Map a halley model name to its five fold feature/index file paths.

    Args:
        model: Directory name under ``assets/inputs/halley_rebuild``.

    Returns:
        Dict with keys ``f0..f4`` (feature paths) and ``i0..i4`` (index paths).

    Examples:
        >>> sorted(feature_paths("halley_lora14b_e2").keys())[:2]
        ['f0', 'f1']
        >>> feature_paths("halley_lora14b_e2")["f0"].name
        'val_feats.npy'
    """
    d = FEA / model
    paths: dict[str, Path] = {}
    for k in range(5):
        pre = "" if k == 0 else f"fold{k}_"
        paths[f"f{k}"] = d / f"{pre}val_feats.npy"
        paths[f"i{k}"] = d / f"{pre}val_idx.npy"
    return paths


def centre_by_group(F: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Subtract the per-prompt-group mean from each row (label-free centring).

    Args:
        F: Feature matrix of shape (n_rows, n_features), float32.
        groups: Prompt-group identifier per row, shape (n_rows,).

    Returns:
        Centred matrix of the same shape as ``F``.

    Examples:
        >>> centre_by_group(np.array([[1., 3.], [3., 5.]]), np.array([0, 0]))
        array([[-1., -1.], [ 1.,  1.]], dtype=float32)
        >>> centre_by_group(np.array([[1., 3.], [3., 5.]]), np.array([0, 1])).shape
        (2, 2)
    """
    Fc = np.empty_like(F)
    for g in np.unique(groups):
        m = groups == g
        Fc[m] = F[m] - F[m].mean(axis=0, keepdims=True)
    return Fc


def make_estimator(kind: str):
    """Build the sklearn estimator used for a cross-fitted readout.

    Args:
        kind: One of ``"rbf"``, ``"mlp"`` or ``"lr"``.

    Returns:
        An unfitted sklearn estimator instance.

    Examples:
        >>> type(make_estimator("rbf")).__name__
        'SVC'
        >>> type(make_estimator("mlp")).__name__
        'MLPClassifier'
    """
    if kind == "rbf":
        return SVC(C=2.0, gamma="scale", kernel="rbf", probability=False,
                   decision_function_shape="ovr", random_state=0)
    if kind == "mlp":
        return MLPClassifier(hidden_layer_sizes=(256,), max_iter=120,
                             alpha=1.0, early_stopping=True, random_state=0)
    if kind == "lr":
        return LogisticRegression(C=0.05, max_iter=2000, random_state=0)
    raise ValueError(f"unknown estimator kind: {kind}")


def build_oof(model: str, kind: str, n_components: int = 128) -> np.ndarray:
    """Assemble a cross-fitted (2699, 18) log-probability OOF matrix.

    Args:
        model: Halley model directory name under ``assets/inputs/halley_rebuild``.
        kind: Estimator kind, one of ``"rbf"``, ``"mlp"``, ``"lr"``.
        n_components: PCA bottleneck dimension fitted on the training folds only.

    Returns:
        Float32 log-probability matrix of shape (2699, 18), all finite.

    Examples:
        >>> o = build_oof("halley_lora14b_e2", "lr")  # doctest: +SKIP
        >>> o.shape, bool(np.isfinite(o).all())  # doctest: +SKIP
        ((2699, 18), True)
    """
    train = pd.read_csv(IN / "name-that-llm" / "train.csv")
    y = np.array([CLASSES.index(m) for m in train["model"]])
    g = train["prompt_id"].values
    paths = feature_paths(model)
    mats = {k: np.load(paths[f"f{k}"]).astype(np.float32) for k in range(5)}
    idxs = {k: np.load(paths[f"i{k}"]).astype(int) for k in range(5)}
    centred = {k: centre_by_group(mats[k], g[idxs[k]]) for k in range(5)}
    out = np.full((len(train), 18), np.nan, dtype=np.float32)
    for k in range(5):
        tr = np.concatenate([centred[j] for j in range(5) if j != k], axis=0)
        yt = np.concatenate([y[idxs[j]] for j in range(5) if j != k])
        te = centred[k]
        pca = PCA(n_components=n_components, svd_solver="randomized", random_state=0)
        Ztr = pca.fit_transform(tr)
        Zte = pca.transform(te)
        est = make_estimator(kind)
        est.fit(Ztr, yt)
        if hasattr(est, "predict_proba"):
            P = est.predict_proba(Zte)
            P = np.clip(P, 1e-9, None)
            logp = np.log(P)
        else:
            D = est.decision_function(Zte)
            D = D - D.max(axis=1, keepdims=True)
            e = np.exp(D)
            logp = np.log(e / e.sum(axis=1, keepdims=True))
        out[idxs[k]] = logp.astype(np.float32)
        print(f"{model}/{kind} fold{k} n={len(idxs[k])} argmax={float((out[idxs[k]].argmax(1)==y[idxs[k]]).mean()):.6f}", flush=True)
        del tr, yt, Ztr, Zte, pca, est
    assert np.isfinite(out).all()
    return out


def main() -> None:
    """Entry point: build and atomically save one model/estimator OOF matrix.

    Args:
        None (reads ``sys.argv[1:3]`` for model and estimator kind).

    Returns:
        None; writes ``assets/outputs/<model>_<kind>_oof.npy``.

    Examples:
        >>> main()  # doctest: +SKIP
        writes assets/outputs/halley_lora14b_e2_rbf_oof.npy
    """
    model = sys.argv[1] if len(sys.argv) > 1 else "halley_lora14b_e2"
    kind = sys.argv[2] if len(sys.argv) > 2 else "rbf"
    oof = build_oof(model, kind)
    name = model.replace("halley_", "")
    p = OUT / f"{name}_{kind}_oof.npy"
    t = Path(str(p) + ".tmp")
    with open(t, "wb") as fh:
        np.save(fh, oof)
    t.replace(p)
    print(f"SAVED {p}", flush=True)


if __name__ == "__main__":
    main()
