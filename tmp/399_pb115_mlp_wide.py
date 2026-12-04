#!/usr/bin/env python3
"""Pre-declared WIDER MLP head (256,128) on PB-115 features.

The (128,64) MLP (tmp/373) was the closest F3 miss (+0.004658). This is ONE
new fixed config declared before any score: hidden (256,128), alpha 1.0,
lr 1e-3, max_iter 300, early_stopping, seed 42. Same verbatim fold-held
protocol. No tuning on outer0/eval; if F3 fails the family closes. If F3
passes, stability (tmp/375 protocol) still gates any claim.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

CONFIG = {
    "hidden_layer_sizes": (256, 128),
    "activation": "relu",
    "alpha": 1.0,
    "learning_rate_init": 0.001,
    "max_iter": 300,
    "early_stopping": True,
    "validation_fraction": 0.15,
    "random_state": 42,
}


def load_features() -> np.ndarray:
    spec = importlib.util.spec_from_file_location("pb115", ROOT / "tmp" / "249_pb115_oof.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_features()


def main() -> None:
    F = load_features()
    ctx = cg.context()
    y, folds = ctx["y"], ctx["folds"]
    out = np.full((len(y), 18), np.nan, dtype=float)
    for f in sorted(np.unique(folds)):
        te = np.where(folds == f)[0]
        tr = np.where(folds != f)[0]
        sc = StandardScaler().fit(F[tr])
        clf = MLPClassifier(**CONFIG).fit(sc.transform(F[tr]), y[tr])
        out[te] = np.log(np.clip(clf.predict_proba(sc.transform(F[te])), 1e-12, 1))
        print(f"fold{f} argmax={(out[te].argmax(1) == y[te]).mean():.6f}", flush=True)
    dest = ROOT / "assets" / "outputs" / "pb115_mlp_wide_oof.npy"
    t = dest.with_suffix(".npy.tmp")
    with t.open("wb") as fh:
        np.save(fh, out)
    t.replace(dest)
    print("SAVED", dest, flush=True)
    print(cg.guarded_accept(out, "pb115_mlp_wide"), flush=True)


if __name__ == "__main__":
    main()
