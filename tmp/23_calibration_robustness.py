#!/usr/bin/env python3
"""23_calibration_robustness.py - Pressure-test exp22's stable gains.

1. Verify saved artifact reproduces reported BA.
2. Repeat A/B calibration on 5 seeds -> mean/std held-out gain (is it a split artifact?).
3. Class-prior transfer check: evaluate on a class-BALANCED subsample of B
   (official test is ~balanced per prompt; matched-clean is imbalanced). If the
   gain survives balanced eval, it is structural; if it collapses, it is a prior artifact.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
EPS = 1e-12
NCLASS = 18

LINES: list[str] = []


def log(m=""):
    print(m, flush=True)
    LINES.append(m)


def fast_ba(y, pred):
    cm = np.bincount(y * NCLASS + pred, minlength=NCLASS * NCLASS).reshape(NCLASS, NCLASS)
    c = np.diag(cm).astype(float)
    s = cm.sum(1).astype(float)
    r = np.divide(c, s, out=np.zeros(NCLASS), where=s > 0)
    return float(r[s > 0].mean())


def logp(a):
    return np.log(np.clip(a, EPS, 1.0))


def softmax(X):
    z = X - X.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def split(y, seed):
    rng = np.random.default_rng(seed)
    A = []
    B = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = int(round(len(idx) * 0.5))
        A.extend(idx[:n])
        B.extend(idx[n:])
    return np.array(A), np.array(B)


DELTAS = np.round(np.arange(-0.30, 0.301, 0.02), 3)
GAMMA = np.round(np.arange(0.0, 2.001, 0.05), 3)


def fit_greedy(logits, y, fit, sweeps=2, max_abs=0.6):
    b = np.zeros(NCLASS)
    cur = fast_ba(y[fit], (logits[fit] + b).argmax(1))
    for _ in range(sweeps):
        for k in range(NCLASS):
            bd, bs = 0.0, cur
            for d in DELTAS:
                if abs(b[k] + d) > max_abs:
                    continue
                t = b.copy()
                t[k] += d
                sc = fast_ba(y[fit], (logits[fit] + t).argmax(1))
                if sc > bs:
                    bs, bd = sc, d
            b[k] += bd
            cur = bs
    return b


def fit_gamma(logits, y, fit, prior):
    bg, bs = 0.0, -1
    for g in GAMMA:
        sc = fast_ba(y[fit], softmax(logits[fit] - g * np.log(prior)).argmax(1))
        if sc > bs:
            bs, bg = sc, float(g)
    return bg


def main():
    le = LabelEncoder().fit(pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")["model"])
    m = pd.read_parquet(ROOT / "assets/inputs/matched_clean/nlm_matched_clean.parquet")
    y = le.transform(m["model"].tolist())
    prior = np.bincount(y, minlength=NCLASS).astype(float) / len(y)

    base = np.load(OUT / "probs_best_blend_matched.npy")
    L = logp(base)
    saved = np.load(OUT / "probs_best_calibrated_matched.npy")
    meta = json.loads((OUT / "probs_best_calibrated_meta.json").read_text())
    log("=== 1. Artifact verification ===")
    log(
        f"saved calibrated full BA = {fast_ba(y, saved.argmax(1)):.6f} "
        f"(meta claims {meta['full_set_ba_with_A_params']:.6f})"
    )

    idxA, idxB = split(y, 42)
    refit = LogisticRegression(C=1.0, max_iter=2000).fit(L[idxA], y[idxA]).predict_proba(L)
    log(
        f"argmax agreement saved-vs-fresh-refit = {(saved.argmax(1) == refit.argmax(1)).mean():.6f}"
    )

    # ---- 2. multi-seed stability ----
    log("\n=== 2. Multi-seed A/B held-out gain (mean +/- std over 5 seeds) ===")
    variants = ["logreg_C1.0", "logreg_C0.1", "logreg_C1.0_balanced", "bias_greedy", "bias_prior"]
    acc = {v: {"A->B": [], "B->A": []} for v in variants}
    baselines = {"A->B": [], "B->A": []}
    for seed in [42, 7, 123, 2024, 999]:
        A, B = split(y, seed)
        bA, bB = fast_ba(y[A], base[A].argmax(1)), fast_ba(y[B], base[B].argmax(1))
        baselines["A->B"].append(bB)
        baselines["B->A"].append(bA)
        row = [f"seed={seed:<5d} base B={bB:.4f} A={bA:.4f}"]
        for v in variants:
            gb = ga = float("nan")
            try:
                if v.startswith("logreg"):
                    C = 0.1 if "0.1" in v else 1.0
                    cw = "balanced" if "balanced" in v else None
                    cA = LogisticRegression(C=C, max_iter=2000, class_weight=cw).fit(L[A], y[A])
                    cB = LogisticRegression(C=C, max_iter=2000, class_weight=cw).fit(L[B], y[B])
                    gb = fast_ba(y[B], cA.predict_proba(L[B]).argmax(1)) - bB
                    ga = fast_ba(y[A], cB.predict_proba(L[A]).argmax(1)) - bA
                elif v == "bias_greedy":
                    bA_ = fit_greedy(L, y, A)
                    bB_ = fit_greedy(L, y, B)
                    gb = fast_ba(y[B], softmax(L[B] + bA_).argmax(1)) - bB
                    ga = fast_ba(y[A], softmax(L[A] + bB_).argmax(1)) - bA
                elif v == "bias_prior":
                    gA = fit_gamma(L, y, A, prior)
                    gB = fit_gamma(L, y, B, prior)
                    gb = fast_ba(y[B], softmax(L[B] - gA * np.log(prior)).argmax(1)) - bB
                    ga = fast_ba(y[A], softmax(L[A] - gB * np.log(prior)).argmax(1)) - bA
            except Exception as e:
                row.append(f"{v}:ERR {e}")
            acc[v]["A->B"].append(gb)
            acc[v]["B->A"].append(ga)
            row.append(f"{v}: +{gb:.4f}/+{ga:.4f}")
        log("  " + " | ".join(row))
    log(f"  baseline mean: B={np.mean(baselines['A->B']):.4f} A={np.mean(baselines['B->A']):.4f}")
    for v in variants:
        a = np.array(acc[v]["A->B"])
        b = np.array(acc[v]["B->A"])
        log(
            f"  {v:>22s}: A->B gain {a.mean():+.4f}+/-{a.std():.4f} | "
            f"B->A gain {b.mean():+.4f}+/-{b.std():.4f} | min {min(a.min(), b.min()):+.4f}"
        )

    # ---- 3. class-balanced eval (transfer simulation) ----
    log("\n=== 3. Class-balanced evaluation on B (official test is ~balanced per prompt) ===")
    rng = np.random.default_rng(0)
    n_per = np.bincount(y[idxB], minlength=NCLASS).min()
    Bb = np.concatenate(
        [rng.choice(np.where(y[idxB] == c)[0], n_per, replace=False) for c in range(NCLASS)]
    )
    Bb.sort()
    bbal = fast_ba(y[Bb], base[Bb].argmax(1))
    log(f"  class-balanced B: n={len(Bb)} baseline BA={bbal:.6f}")
    for v in ["logreg_C1.0", "logreg_C0.1", "logreg_C1.0_balanced", "bias_greedy", "bias_prior"]:
        if v.startswith("logreg"):
            C = 0.1 if "0.1" in v else 1.0
            cw = "balanced" if "balanced" in v else None
            p = (
                LogisticRegression(C=C, max_iter=2000, class_weight=cw)
                .fit(L[idxA], y[idxA])
                .predict_proba(L[Bb])
            )
        elif v == "bias_greedy":
            p = softmax(L[Bb] + fit_greedy(L, y, idxA))
        else:
            p = softmax(L[Bb] - fit_gamma(L, y, idxA, prior) * np.log(prior))
        sb = fast_ba(y[Bb], p.argmax(1))
        log(f"  {v:>22s}: balanced-B BA={sb:.6f} (delta {sb - bbal:+.6f})")

    (ROOT / "tmp/23_calibration_robustness.log").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
