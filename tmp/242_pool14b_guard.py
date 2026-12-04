#!/usr/bin/env python3
"""Blocking guard F1/F2/F3 for the pool14b pool-trained adapter signal. Local venv, no GPU."""

import json
import sys
from pathlib import Path

import numpy as np

SIG = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("assets/outputs/pool14b_oof_logits.npy")
META = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("assets/outputs/pool14b_guard.json")
src = Path("tmp/173_canonical_gate.py").read_text()
ns = {"__file__": str(Path("tmp/173_canonical_gate.py").resolve())}
exec(compile(src.split("t0=time.time(); baseZ=")[0], "h", "exec"), ns)
CLASSES = ns["CLASSES"]
HALLEY = ns["HALLEY"]
folds = ns["folds"]
y = ns["y"]
N = ns["N"]
K = ns["K"]
LOG = np.load(SIG).astype(float)
assert LOG.shape == (N, K) and np.isfinite(LOG).all(), (LOG.shape, np.isfinite(LOG).all())
baseZ = {k: ns["normz"](v) for k, v in ns["BASE"].items()}
o0 = ns["o0"]
# F1: outer0 argmax accuracy (clean reference 0.4838 -> reject if >= 0.75)
f1 = float((LOG[o0].argmax(1) == y[o0]).mean())
print("F1 outer0 argmax acc", round(f1, 6), "(<0.75 PASS)", f1 < 0.75, flush=True)
# F2: correlation to active gate (cross-fitted HGB OOF)
from sklearn.ensemble import HistGradientBoostingClassifier

RAW = {
    "lo": ns["halley"](ns["MIRROR"] / "assets__inputs__llama8b_centered_loo_oof.npy"),
    "lg": ns["halley"](ns["MIRROR"] / "assets__inputs__llama8b_centered_group_oof.npy"),
}
for m in ["lora14b_e2", "lora14b_p2x_g1", "lora14b_p9"]:
    P = np.asarray(np.load(f"assets/outputs/{m}_centered_group_oof.npy"), float)
    RAW[m] = P[:, [HALLEY.index(c) for c in CLASSES]]
PK = np.asarray(np.load("assets/outputs/kokatrn_centered_pref_oof.npy"), float)
RAW["kok"] = np.log(np.clip(PK, 1e-300, None))
S = dict(baseZ)
S.update({n: ns["normz"](v) for n, v in RAW.items()})
X = np.concatenate([S[s] for s in S], axis=1)
Pg = np.zeros((N, K))
for f in range(5):
    tr = np.where(folds != f)[0]
    te = np.where(folds == f)[0]
    m = HistGradientBoostingClassifier(
        max_iter=100,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        learning_rate=0.1,
        early_stopping=False,
        random_state=0,
    )
    m.fit(X[tr], y[tr])
    Pg[te] = m.predict_proba(X[te])
f2 = float(np.corrcoef(ns["normz"](LOG).ravel(), np.log(np.clip(Pg, 1e-12, 1)).ravel())[0, 1])
print("F2 corr to gate", round(f2, 6), "(<0.88 PASS)", f2 < 0.88, flush=True)


# F3: cross-fitted k=2 gate gain
def gate(Z):
    from scipy.optimize import minimize

    names = list(Z.keys())
    fi = {names.index("TS"): 0.45}
    free = [i for i in range(len(names)) if i not in fi]
    W = np.zeros((len(names), N, K))
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        Xt = np.stack([Z[k][tr] for k in names], axis=0)

        def build(v):
            w = np.zeros(len(names))
            w[names.index("TS")] = 0.45
            v = np.abs(v)
            v /= v.sum() + 1e-9
            for i, j in enumerate(free):
                w[j] = v[i] * 0.55
            return w

        def loss(v):
            return -ns["balanced_accuracy_score"](
                y[tr], np.tensordot(build(v), Xt, axes=1).argmax(1)
            )

        best, bv = None, -1
        for s in range(4):
            rr = minimize(
                loss,
                np.random.default_rng(s).random(len(free)),
                method="Nelder-Mead",
                options={"maxiter": 70},
            )
            if -rr.fun > bv:
                bv, best = -rr.fun, build(rr.x)
        for i, k in enumerate(names):
            W[i][te] = best[i] * Z[k][te]
    L = np.sum(W, axis=0)
    fullg = [
        np.where(ns["g"] == p)[0]
        for p in dict.fromkeys(ns["g"])
        if len(np.where(ns["g"] == p)[0]) >= 2
    ]
    aa = []
    for off in range(1600, 8000, 16):
        rr = []
        for gi in fullg:
            rng = np.random.default_rng(off + len(rr))
            rr.extend(rng.choice(gi, 2, replace=False).tolist())
        rr = np.array(rr)
        aa.append(float(ns["balanced_accuracy_score"](y[rr], L[rr].argmax(1))))
    return float(np.mean(aa))


b0 = gate(baseZ)
Z2 = dict(baseZ)
Z2["POOL14B"] = ns["normz"](LOG)
b1 = gate(Z2)
f3 = b1 - b0
print(
    "gate base",
    round(b0, 6),
    "+pool14b",
    round(b1, 6),
    "F3 gain",
    round(f3, 6),
    "(>0.005 PASS)",
    f3 > 0.005,
    flush=True,
)
allpass = bool(f1 < 0.75 and f2 < 0.88 and f3 > 0.005)
print("ALL_GUARDS_PASS", allpass, flush=True)
meta = {
    "signal": str(SIG),
    "F1": f1,
    "F2": f2,
    "F3": f3,
    "gate_base": b0,
    "gate_plus_pool14b": b1,
    "f1_pass": f1 < 0.75,
    "f2_pass": f2 < 0.88,
    "f3_pass": f3 > 0.005,
    "all_guards_pass": allpass,
    "outer0_ref_clean": 0.4838,
    "per_fold_argmax_acc": {
        str(f): float((LOG[folds == f].argmax(1) == y[folds == f]).mean()) for f in range(5)
    },
}
META.parent.mkdir(parents=True, exist_ok=True)
json.dump(meta, open(META, "w"), indent=2)
print("META", META, flush=True)
