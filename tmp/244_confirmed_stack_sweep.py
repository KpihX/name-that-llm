#!/usr/bin/env python3
"""244 - Sweep stack methods on the 10 provenance-confirmed halley signals.

All 10 signals pass the 1e-5 fold-head alignment check, 2699/2699 coverage, 0 dup,
and F1 outer0 0.65-0.70 (assets/outputs/halley10_provenance_verify.json,
halley10_f1_guard.json). This script asks: does ANY provenance-confirmed stack reach
nested prompt-disjoint k2 BA >= 0.765? Protocol mirrors the frozen 231 gate but the
HGB is fit only on prompts OUTSIDE each outer fold (no stack-level leakage).

Run: .venv/bin/python tmp/244_confirmed_stack_sweep.py
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / "tmp/231_final_inference.py").read_text()
ns = {"__file__": str((ROOT / "tmp/231_final_inference.py").resolve())}
exec(compile(src.split("# --- FINAL reproducible")[0], "inline", "exec"), ns)
g, y, N = ns["g"], ns["y"], ns["N"]
id2row, normz = ns["id2row"], ns["normz"]
base = Path(ROOT / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24")

baseZ = {k: normz(v) for k, v in ns["BASE"].items()}
C = np.load(ROOT / "assets/outputs/halley10_centered_signals.npz")
sig = {k: C[k] for k in C.files}

outer_rows, outer_prompts = {}, {}
for s in range(5):
    z = np.load(base / f"outer{s}/validation_features.npz", allow_pickle=True)
    rows = np.array([id2row[i] for i in z["ids"].tolist()])
    outer_rows[s] = rows
    outer_prompts[s] = set(g[rows].tolist())

OFF = list(range(1600, 8000, 16))


def k2(L, yloc, rows):
    pr = {p: np.where(g[rows] == p)[0] for p in dict.fromkeys(g[rows].tolist())}
    accs = []
    for off in OFF:
        pick = []
        for p, ix in pr.items():
            if len(ix) >= 2:
                pick.extend(
                    np.random.default_rng(off + len(pick))
                    .choice(ix, min(2, len(ix)), replace=False)
                    .tolist()
                )
        pick = np.array(pick)
        accs.append(float(balanced_accuracy_score(yloc[pick], L[pick].argmax(1))))
    return float(np.mean(accs))


def evaluate(make_fit_predict, keys, tag):
    X = np.concatenate([baseZ[k] for k in baseZ] + [sig[k] for k in keys], axis=1)
    vals = []
    for s in range(5):
        te = outer_rows[s]
        hold = outer_prompts[s]
        tr = np.array([i for i in range(N) if g[i] not in hold])
        L = make_fit_predict(X, y, tr, te)
        vals.append(k2(L, y[te], te))
    v = np.array(vals)
    print(
        f"{tag:34s} n={len(keys):2d} mean={v.mean():.6f} min={v.min():.6f} "
        f"npass={int((v >= 0.765).sum())}/5 folds={[round(float(x), 4) for x in v]}",
        flush=True,
    )
    return {
        "tag": tag,
        "keys": keys,
        "mean": float(v.mean()),
        "min": float(v.min()),
        "npass": int((v >= 0.765).sum()),
        "folds": [float(x) for x in v],
    }


def hgb(cfg):
    def f(X, y, tr, te):
        m = HistGradientBoostingClassifier(**cfg)
        m.fit(X[tr], y[tr])
        return np.log(np.clip(m.predict_proba(X[te]), 1e-12, 1))

    return f


def lr(C):
    def f(X, y, tr, te):
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
        m.fit(X[tr], y[tr])
        return m.predict_log_proba(X[te])

    return f


def wavg(X, y, tr, te):
    # fit per-signal class weights via multinomial LR on each z-scored signal, then average log-probs
    K = 18
    Ls = []
    dim = len(baseZ) + 0
    n_base = len(baseZ)
    n_sig = X.shape[1] - n_base
    # split back into signals: baseZ then sig
    blocks = [baseZ[k] for k in baseZ] + [sig[k] for k in sig]
    for B in blocks:
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)
        m.fit(B[tr], y[tr])
        Ls.append(m.predict_log_proba(B[te]))
    return logsumexp(np.stack(Ls), axis=0)


results = []
L3 = ["lora14b_e2", "lora14b_p2x_g1", "lora14b_p9"]
ALL = list(sig.keys())
for keys, tag in [(L3, "lora3"), (ALL, "all10")]:
    results.append(
        evaluate(
            hgb(
                dict(
                    max_iter=100,
                    max_leaf_nodes=31,
                    l2_regularization=1.0,
                    learning_rate=0.1,
                    min_samples_leaf=60,
                    early_stopping=False,
                    random_state=0,
                )
            ),
            keys,
            f"HGB-msl60 {tag}",
        )
    )
    results.append(
        evaluate(
            hgb(
                dict(
                    max_iter=200,
                    max_leaf_nodes=15,
                    l2_regularization=1.0,
                    learning_rate=0.1,
                    min_samples_leaf=30,
                    early_stopping=False,
                    random_state=0,
                )
            ),
            keys,
            f"HGB-msl30 {tag}",
        )
    )
    results.append(
        evaluate(
            hgb(
                dict(
                    max_iter=100,
                    max_leaf_nodes=63,
                    l2_regularization=10.0,
                    learning_rate=0.05,
                    min_samples_leaf=10,
                    early_stopping=False,
                    random_state=0,
                )
            ),
            keys,
            f"HGB-msl10 {tag}",
        )
    )
    results.append(evaluate(lr(1.0), keys, f"LR-C1 {tag}"))
    results.append(evaluate(lr(0.1), keys, f"LR-C0.1 {tag}"))
    results.append(evaluate(wavg, keys, f"WAVG {tag}"))

out = ROOT / "assets/outputs/confirmed_stack_sweep_meta.json"
json.dump(
    {
        "baseline": 0.7436545527933395,
        "protocol": "nested prompt-disjoint k2, 400 draws",
        "all_signals_provenance_confirmed": True,
        "results": results,
        "best_mean": max(r["mean"] for r in results),
        "GE_TARGET": any(r["mean"] >= 0.765 for r in results),
        "submission": "NONE",
    },
    open(out, "w"),
    indent=2,
)
print(
    "saved",
    out,
    "BEST_MEAN=",
    max(r["mean"] for r in results),
    "GE_TARGET=",
    any(r["mean"] >= 0.765 for r in results),
    flush=True,
)
