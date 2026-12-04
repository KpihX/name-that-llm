#!/usr/bin/env python3
"""Contamination diagnostic for the fixed HGB stack (no tuning, no artifact change).

Recomputes the best config's cross-fitted OOF log-probs and reports:
  * full-train argmax BA, and argmax BA on the clean outer0 reference (539 rows,
    leak-free ref 0.4838 per exp62), for both the HGB stack and the 18-signal
    linear full+glm stack;
  * guarded_accept() F1/F2/F3 on the z-scored HGB OOF matrix.

Read-only: writes nothing. Single-threaded local CPU, OMP_NUM_THREADS=1.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tmp" / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


hgb = _load("hgb253_diag", "253_pb115_hgb_stack.py")
o72 = _load("o72_diag", "72_outer_128draw.py")

ctx = cg.context()
base = cg.base_z(ctx)
cands = o72.load_cands()
best = "l31_ml20"
X, names = hgb.build_features(base, cands, hgb.CONFIGS[best]["add_q8n"])
LP = hgb.hgb_crossfit(X, ctx["y"], ctx["folds"], hgb.CONFIGS[best]["params"])

hgb_full = float(balanced_accuracy_score(ctx["y"], LP.argmax(1)))
hgb_o0 = float((LP[ctx["m0"]].argmax(1) == ctx["y"][ctx["m0"]]).mean())

# Linear 18-signal full+glm stack (fixed weights from fit_weights, full cross-fit).
names_lin = ["pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain", "glm"]
Z = dict(base)
for n in names_lin:
    Z[n] = cands[n]
ms = hgb.ms
W = np.zeros((len(Z), ctx["N"], cg.K))
for f in range(5):
    tr = np.where(ctx["folds"] != f)[0]
    W += ms.fit_weights(Z, ctx, tr)
lin_full = float(balanced_accuracy_score(ctx["y"], W.sum(0).argmax(1)))
lin_o0 = float((W.sum(0)[ctx["m0"]].argmax(1) == ctx["y"][ctx["m0"]]).mean())

g = cg.guarded_accept(LP, "hgb_stack_l31_ml20", ctx)
print(f"HGB   full argmax BA={hgb_full:.6f}  outer0 argmax={hgb_o0:.6f}")
print(f"LINEAR full argmax BA={lin_full:.6f}  outer0 argmax={lin_o0:.6f}")
print("clean outer0 ref=0.4838  F1 threshold<0.75")
print(f"guarded_accept: F1={g['outer0']:.6f} F2={g['corr']:.6f} "
      f"F3={g['gain']:+.6f} all={g['all_guards_pass']} (F1_pass={g['F1']})")
