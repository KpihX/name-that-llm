#!/usr/bin/env python3
"""Assemble 5-fold custom-adapter OOF, run guarded_accept, report F1/F2/F3. Local venv."""

from pathlib import Path

import numpy as np

src = Path("tmp/173_canonical_gate.py").read_text()
ns = {"__file__": str(Path("tmp/173_canonical_gate.py").resolve())}
exec(compile(src.split("t0=time.time(); baseZ=")[0], "h", "exec"), ns)
CLASSES = ns["CLASSES"]
HALLEY = ns["HALLEY"]
folds = ns["folds"]
y = ns["y"]
N = ns["N"]
K = ns["K"]
# assemble 5 fold logits (each saved as f{f} rows in CLASSES order)
LOG = np.full((N, K), np.nan)
for f in range(5):
    L = np.load(f"/tmp/my14b_oof_logits_f{f}_fixed.npy")  # (n_fold,K)
    rows = np.where(folds == f)[0]
    assert L.shape == (len(rows), K), (f, L.shape, len(rows))
    LOG[rows] = L
assert np.isfinite(LOG).all()
np.save("assets/outputs/my14b_custom_oof_logits.npy", LOG)
baseZ = {k: ns["normz"](v) for k, v in ns["BASE"].items()}
# F1: accuracy on outer0 (must the adapter's OOF never saw its fold - true by 5-fold assembly)
o0 = ns["o0"]
f1 = float((LOG[o0].argmax(1) == y[o0]).mean())
print("F1 outer0 argmax acc", round(f1, 4), "(<0.75 PASS)", f1 < 0.75)
# F2: correlation to active gate (HGB OOF) -- recompute gate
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
SIG = dict(baseZ)
SIG.update({n: ns["normz"](v) for n, v in RAW.items()})
X = np.concatenate([SIG[s] for s in SIG], axis=1)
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
print("F2 corr to gate", round(f2, 4), "(<0.88 PASS)", f2 < 0.88)
# F3: cross-fitted gate gain of adding this signal to the 18-signal NM gate
import json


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
    offs = list(range(1600, 8000, 16))
    # direct k2 score
    fullg = [
        np.where(ns["g"] == p)[0]
        for p in dict.fromkeys(ns["g"])
        if len(np.where(ns["g"] == p)[0]) >= 2
    ]
    aa = []
    for off in offs:
        rr = []
        for gi in fullg:
            rng = np.random.default_rng(off + len(rr))
            rr.extend(rng.choice(gi, 2, replace=False).tolist())
        rr = np.array(rr)
        aa.append(float(ns["balanced_accuracy_score"](y[rr], L[rr].argmax(1))))
    return float(np.mean(aa))


b0 = gate(baseZ)
Z2 = dict(baseZ)
Z2["CUSTOM"] = ns["normz"](LOG)
b1 = gate(Z2)
f3 = b1 - b0
print(
    "gate base",
    round(b0, 6),
    "+custom",
    round(b1, 6),
    "F3 gain",
    round(f3, 6),
    "(>0.005 PASS)",
    f3 > 0.005,
)
allp = bool(f1 < 0.75 and f2 < 0.88 and f3 > 0.005)
print("ALL_GUARDS_PASS", allp)
json.dump(
    {"F1": f1, "F2": f2, "F3": f3, "gate_base": b0, "gate_custom": b1, "all_pass": allp},
    open("assets/outputs/custom_adapter_guard.json", "w"),
    indent=2,
)
