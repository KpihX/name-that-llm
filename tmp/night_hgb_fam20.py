#!/usr/bin/env python3
"""Follow-up: family-head blend on the 20-signal stack (best overall).

Reuses night_hgb.py helpers. X20 = X17 + s421 + s434 + pb115, cfg i100_l31.
Compares 0.5 flat + 0.5 hier (plain and class-weighted family head) against the
20-signal flat OOF (grouped 0.8540 / k2 0.8563).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from night_hgb import (  # noqa: E402
    CLASSES, CODE, OUT, ROOT, TRAIN, K,
    SIGNALS_17, SIGNALS_OPT3, load_signal, make_folds,
    grouped_argmax, k2_score, fit_oof, family_blend_oof, per_family_recall,
)

CFG = (100, 31, 1.0, 0.1)
train = pd.read_csv(TRAIN)
y = np.array([CLASSES.index(m) for m in train["model"]])
groups = train["prompt_id"].values
folds = make_folds(groups, seed=0)
n = len(train)

Z = {name: load_signal(name, path, kind, n) for name, path, kind in SIGNALS_17}
O = {name: load_signal(name, path, kind, n) for name, path, kind in SIGNALS_OPT3}
X20 = np.concatenate([np.concatenate([Z[k] for k, _, _ in SIGNALS_17], axis=1)]
                     + [O[k] for k in ["s421", "s434", "pb115"]], axis=1)
print("X20", X20.shape, flush=True)

P_flat = np.load(CODE / "night_hgb_i100_l31_plus3_oof.npy")
for weighted in (False, True):
    P_hier = family_blend_oof(X20, y, folds, CFG, weighted_head=weighted)
    P_blend = 0.5 * P_flat + 0.5 * P_hier
    tag = "w" if weighted else "plain"
    np.save(CODE / f"night_hgb_i100_l31_plus3_fam_{tag}_blend_oof.npy", P_blend)
    ga = grouped_argmax(P_blend, y, folds)
    k2 = k2_score(P_blend, y, folds, groups)
    fr, _ = per_family_recall(P_blend, y)
    print(f"[20sig family {tag}] grouped={ga['overall']:.4f} "
          f"per-fold={[round(v, 4) for v in ga['per_fold'].values()]} "
          f"k2={k2['mean']:.4f} CI95=[{k2['ci95'][0]:.4f},{k2['ci95'][1]:.4f}] "
          f"hier-only={grouped_argmax(P_hier, y, folds)['overall']:.4f}", flush=True)
    print(f"  per-family recall: {{{', '.join(f'{k}: {v:.3f}' for k, v in fr.items())}}}", flush=True)
print("DONE", flush=True)
