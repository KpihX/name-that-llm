#!/usr/bin/env python3
"""22_calibration_logit_blend.py - Push matched-clean proxy BA beyond 0.752711 using ONLY saved probs.

NO retraining, NO embeddings. Explores calibration/blending variants with strict
leakage control: fit calibration params on half A, evaluate on half B (and vice versa),
plus full-set BA with A-fitted params for reference only.

Variants:
  (a) temperature scaling per component inside the fixed best blend
  (b) per-class bias correction on the best blend's logits (freq-prior, greedy diagonal, multinomial LR)
  (c) prob-space vs log-space vs odds-space blending (grid weights, fit on half)
  (d) rank/softmax calibration variants (rank-space blend, log-blend + prior bias)
  (e) clean end-to-end blend weight refit on half (sanity: is exp20 weight tuning itself overfit?)

A gain is declared STABLE only if it improves the HELD-OUT half in BOTH directions
(A-fit->B and B-fit->A) relative to the unchanged baseline on each half.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
MATCHED_PATH = ROOT / "assets/inputs/matched_clean/nlm_matched_clean.parquet"
TRAIN_PATH = ROOT / "assets/inputs/name-that-llm/train.csv"
BEST_PROBS_PATH = OUT / "probs_best_blend_matched.npy"
SAVE_PROBS_PATH = OUT / "probs_best_calibrated_matched.npy"
SAVE_META_PATH = OUT / "probs_best_calibrated_meta.json"
EPS = 1e-12
SEED = 42
NCLASS = 18
BASELINE_FULL = 0.7527114295591623

LINES: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LINES.append(msg)


def fast_ba(y_true: np.ndarray, pred: np.ndarray) -> float:
    cm = np.bincount(y_true * NCLASS + pred, minlength=NCLASS * NCLASS).reshape(NCLASS, NCLASS)
    correct = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    recalls = np.divide(correct, support, out=np.zeros(NCLASS), where=support > 0)
    return float(recalls[support > 0].mean())


def ba_probs(y_true: np.ndarray, probs: np.ndarray) -> float:
    return fast_ba(y_true, probs.argmax(axis=1))


def softmax(X: np.ndarray) -> np.ndarray:
    z = X - X.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def logp(a: np.ndarray) -> np.ndarray:
    return np.log(np.clip(a, EPS, 1.0))


def stratified_split(y: np.ndarray, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a_idx: list[int] = []
    b_idx: list[int] = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_a = int(round(len(idx) * 0.5))
        a_idx.extend(idx[:n_a])
        b_idx.extend(idx[n_a:])
    return np.array(a_idx), np.array(b_idx)


def reorder_probs(probs, src_labels, dst_labels, name):
    src_idx = {lbl: i for i, lbl in enumerate(src_labels)}
    perm = np.array([src_idx[lbl] for lbl in dst_labels], dtype=int)
    return probs[:, perm]


def simplex_weights(n: int, step: float):
    levels = int(round(1.0 / step))
    if n == 2:
        for i in range(levels + 1):
            yield (i * step, 1.0 - i * step)
    elif n == 4:
        for i in range(levels + 1):
            w1 = i * step
            for j in range(levels + 1 - i):
                w2 = j * step
                for k in range(levels + 1 - i - j):
                    w3 = k * step
                    w4 = 1.0 - w1 - w2 - w3
                    if w4 < -1e-12:
                        continue
                    yield (w1, w2, w3, max(0.0, w4))
    else:
        raise ValueError("simplex_weights supports n in {2,4}")


# ---------- transform spaces ----------
def transform(arrays: list[np.ndarray], w: tuple[float, ...], space: str) -> np.ndarray:
    if space == "prob":
        p = np.zeros_like(arrays[0], dtype=np.float64)
        for a, wi in zip(arrays, w):
            if wi:
                p += wi * a
        return p
    if space == "log":
        L = np.zeros_like(arrays[0], dtype=np.float64)
        for a, wi in zip(arrays, w):
            if wi:
                L += wi * logp(a)
        return softmax(L)
    if space == "odds":
        L = np.zeros_like(arrays[0], dtype=np.float64)
        for a, wi in zip(arrays, w):
            if wi:
                a = np.clip(a, EPS, 1.0)
                L += wi * np.log(a / (1.0 - a))
        return softmax(L)
    if space == "rank":
        p = np.zeros_like(arrays[0], dtype=np.float64)
        for a, wi in zip(arrays, w):
            if wi:
                ranks = np.argsort(np.argsort(a, axis=1), axis=1).astype(np.float64)
                p += wi * (ranks / (NCLASS - 1))
        return p
    raise ValueError(space)


def search_weights(y, fit_idx, arrays, space, step=0.05, center=None, radius=0.1, fine_step=0.01):
    """Coarse simplex search then optional local refinement; returns (fit_ba, best_w)."""
    best = (-1.0, None)
    for w in simplex_weights(len(arrays), step):
        p = transform(arrays, w, space)
        sc = fast_ba(y[fit_idx], p[fit_idx].argmax(axis=1))
        if sc > best[0]:
            best = (sc, tuple(w))
    if center is None:
        center = best[1]
    # local refine on the simplex around center
    ref = (-1.0, None)
    grids = []
    for c in center:
        vals = np.arange(max(0.0, c - radius), min(1.0, c + radius) + 1e-12, fine_step)
        grids.append(np.unique(np.clip(np.round(vals / fine_step) * fine_step, 0.0, 1.0)))
    if len(arrays) == 4:
        for w1 in grids[0]:
            for w2 in grids[1]:
                rem = 1.0 - w1 - w2
                if rem < -1e-12:
                    continue
                for w3 in grids[2]:
                    w4 = 1.0 - w1 - w2 - w3
                    if w4 < -1e-12:
                        continue
                    w = (float(w1), float(w2), float(w3), float(w4))
                    p = transform(arrays, w, space)
                    sc = fast_ba(y[fit_idx], p[fit_idx].argmax(axis=1))
                    if sc > ref[0]:
                        ref = (sc, w)
    if ref[1] is not None and ref[0] >= best[0]:
        return ref
    return best


# ---------- temperature ----------
def temp(p: np.ndarray, T: float) -> np.ndarray:
    if abs(T - 1.0) < 1e-9:
        return p
    return softmax(logp(p) / T)


T_GRID = np.round(np.arange(0.60, 1.801, 0.05), 3)


def apply_temps(arrays, weights, Ts):
    arrs = [temp(a, T) for a, T in zip(arrays, Ts)]
    return transform(arrs, weights, "prob")


# ---------- bias ----------
def apply_bias(logits: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return softmax(logits + bias[None, :])


def fit_greedy_bias(logits, y, fit_idx, delta_grid, max_abs=0.6, sweeps=2, start=None):
    bias = np.zeros(NCLASS) if start is None else start.copy()
    cur = fast_ba(y[fit_idx], (logits[fit_idx] + bias[None, :]).argmax(axis=1))
    Lfit = logits[fit_idx]
    for _ in range(sweeps):
        for k in range(NCLASS):
            best_d, best_sc = 0.0, cur
            for d in delta_grid:
                nb = bias[k] + d
                if abs(nb) > max_abs:
                    continue
                bias_k = bias.copy()
                bias_k[k] = nb
                sc = fast_ba(y[fit_idx], (Lfit + bias_k[None, :]).argmax(axis=1))
                if sc > best_sc:
                    best_sc, best_d = sc, d
            bias[k] += best_d
            cur = best_sc
    return bias, cur


def main() -> None:
    le, canon = (lambda le: (le, list(le.classes_)))(
        LabelEncoder().fit(pd.read_csv(TRAIN_PATH)["model"])
    )
    log(f"Canonical classes ({len(canon)}): {canon}")

    matched = pd.read_parquet(MATCHED_PATH)
    y = le.transform(matched["model"].tolist())
    log(f"matched-clean rows: {len(matched)}")
    prior = np.bincount(y, minlength=NCLASS).astype(np.float64) / len(y)

    # ---- load & align components ----
    svc = np.load(OUT / "probs_svc_prefit_matched.npy")
    svc_labels = json.loads((OUT / "probs_svc_prefit_labels.json").read_text())
    comps = {
        "svc_prefit": reorder_probs(svc, svc_labels, canon, "svc_prefit"),
        "sgd": np.load(OUT / "probs_sgd_pool_ext.npy"),
        "bank": np.load(OUT / "probs_svc_bank_matched.npy"),
        "qwen_hgb": np.load(OUT / "probs_qwen_hgb.npy"),
    }
    base = np.load(BEST_PROBS_PATH)  # saved best blend (full-set tuned)
    log(f"best_blend full BA (sklearn) = {balanced_accuracy_score(y, base.argmax(1)):.6f}")
    log(
        f"best_blend full BA (fast)    = {ba_probs(y, base):.6f}  (baseline target {BASELINE_FULL:.6f})"
    )

    # verify reconstruction of base from 4 comps with exp20 weights
    w_exp20 = (0.67, 0.01, 0.25, 0.07)
    arr4 = [comps[n] for n in ("svc_prefit", "sgd", "bank", "qwen_hgb")]
    rec = transform(arr4, w_exp20, "prob")
    agree = float((rec.argmax(1) == base.argmax(1)).mean())
    log(f"exp20 reconstruction argmax agreement with saved best_blend: {agree:.6f}")

    idxA, idxB = stratified_split(y)
    log(f"Stratified split seed={SEED}: |A|={len(idxA)} |B|={len(idxB)} (50/50 per class)")

    base_A = ba_probs(y[idxA], base[idxA])
    base_B = ba_probs(y[idxB], base[idxB])
    log(f"Baseline best_blend: BA_A={base_A:.6f}  BA_B={base_B:.6f}  (calibration-free refs)")

    results: dict[str, dict] = {}

    def record(name, params, fitA_B, fitB_A, full_Aparams, note=""):
        gB = fitA_B - base_B
        gA = fitB_A - base_A
        stable = (gB > 1e-9) and (gA > 1e-9)
        results[name] = dict(
            params=params,
            fitA_B=fitA_B,
            fitB_A=fitB_A,
            full_Aparams=full_Aparams,
            gain_B=gB,
            gain_A=gA,
            stable=stable,
            note=note,
        )
        log(
            f"  [{name:>24s}] A->B BA={fitA_B:.6f} (d{gB:+.6f}) | B->A BA={fitB_A:.6f} "
            f"(d{gA:+.6f}) | full(A-params)={full_Aparams:.6f} | stable={stable} {note}"
        )

    # ================= (a) temperature scaling =================
    log("\n=== (a) Temperature scaling per component (inside fixed best blend) ===")
    fixed_w = w_exp20
    # a1: tune each component's T alone on fit half, keep the best single component
    for label, smooth in [("A", idxA), ("B", idxB)]:
        best_single = (-1, None, None)
        for ci, name in enumerate(("svc_prefit", "sgd", "bank", "qwen_hgb")):
            bt = (-1, None)
            for T in T_GRID:
                Ts = [1.0] * 4
                Ts[ci] = float(T)
                p = apply_temps(arr4, fixed_w, Ts)
                sc = fast_ba(y[smooth], p[smooth].argmax(1))
                if sc > bt[0]:
                    bt = (sc, float(T))
            if bt[0] > best_single[0]:
                best_single = (bt[0], name, bt[1])
        log(f"  best single-T on {label}: {best_single}")

    # coordinate ascent over all 4 temperatures, fit on A then on B
    def fit_temps(fit_idx):
        Ts = [1.0, 1.0, 1.0, 1.0]
        cur = fast_ba(y[fit_idx], apply_temps(arr4, fixed_w, Ts)[fit_idx].argmax(1))
        for _ in range(2):
            for ci in range(4):
                bt, bsc = 1.0, cur
                for T in T_GRID:
                    trial = Ts.copy()
                    trial[ci] = float(T)
                    sc = fast_ba(y[fit_idx], apply_temps(arr4, fixed_w, trial)[fit_idx].argmax(1))
                    if sc > bsc:
                        bsc, bt = sc, float(T)
                Ts[ci] = bt
                cur = bsc
        return Ts, cur

    Ts_A, fa = fit_temps(idxA)
    Ts_B, fb = fit_temps(idxB)
    pA = apply_temps(arr4, fixed_w, Ts_A)
    pB = apply_temps(arr4, fixed_w, Ts_B)
    record(
        "temp_coord",
        dict(T=Ts_A, T_Bfit=Ts_B),
        ba_probs(y[idxB], pA[idxB]),
        ba_probs(y[idxA], pB[idxA]),
        ba_probs(y, pA),
    )

    # ================= (b) per-class bias on best blend logits =================
    log("\n=== (b) Per-class bias correction on best-blend logits ===")
    base_logits = logp(base)

    # b1: frequency-prior bias  bias_k = -gamma * log(prior_k)
    def prior_bias(gamma):
        return -gamma * np.log(prior)

    GAMMA = np.round(np.arange(0.0, 2.001, 0.05), 3)

    def fit_gamma(fit_idx):
        bg, bs = 0.0, -1.0
        for g in GAMMA:
            sc = fast_ba(y[fit_idx], apply_bias(base_logits[fit_idx], prior_bias(g)).argmax(1))
            if sc > bs:
                bs, bg = sc, float(g)
        return bg, bs

    gA, _ = fit_gamma(idxA)
    gB, _ = fit_gamma(idxB)
    pA = apply_bias(base_logits, prior_bias(gA))
    pB = apply_bias(base_logits, prior_bias(gB))
    record(
        "bias_prior",
        dict(gamma=gA, gamma_Bfit=gB),
        ba_probs(y[idxB], pA[idxB]),
        ba_probs(y[idxA], pB[idxA]),
        ba_probs(y, pA),
    )

    # b2: greedy diagonal 18-term bias
    DELTAS = np.round(np.arange(-0.30, 0.301, 0.02), 3)
    bA, _ = fit_greedy_bias(base_logits, y, idxA, DELTAS)
    bB, _ = fit_greedy_bias(base_logits, y, idxB, DELTAS)
    pA = apply_bias(base_logits, bA)
    pB = apply_bias(base_logits, bB)
    record(
        "bias_greedy",
        dict(bias=bA.tolist(), bias_Bfit=bB.tolist()),
        ba_probs(y[idxB], pA[idxB]),
        ba_probs(y[idxA], pB[idxA]),
        ba_probs(y, pA),
    )

    # b3: multinomial logistic regression on log-probs (regularized, many params)
    for C in (0.1, 1.0):
        clfA = LogisticRegression(C=C, max_iter=2000).fit(base_logits[idxA], y[idxA])
        clfB = LogisticRegression(C=C, max_iter=2000).fit(base_logits[idxB], y[idxB])
        pA = clfA.predict_proba(base_logits)
        pB = clfB.predict_proba(base_logits)
        record(
            f"logreg_logit_C{C}",
            dict(C=C),
            ba_probs(y[idxB], pA[idxB]),
            ba_probs(y[idxA], pB[idxA]),
            ba_probs(y, pA),
        )

    # ================= (c) prob vs log vs odds blending =================
    log("\n=== (c) Blend space: prob / log / odds (weights fit on half) ===")
    for space in ("prob", "log", "odds"):
        scA, wA = search_weights(y, idxA, arr4, space, step=0.05)
        scB, wB = search_weights(y, idxB, arr4, space, step=0.05)
        pA = transform(arr4, wA, space)
        pB = transform(arr4, wB, space)
        record(
            f"blend_{space}",
            dict(weights=wA, weights_Bfit=wB, fit_BA=scA, fit_BA_B=scB),
            ba_probs(y[idxB], pA[idxB]),
            ba_probs(y[idxA], pB[idxA]),
            ba_probs(y, pA),
        )

    # ================= (d) rank + log-blend with prior bias =================
    log("\n=== (d) Rank / softmax calibration variants ===")
    # d1 rank-space blend
    scA, wA = search_weights(y, idxA, arr4, "rank", step=0.05)
    scB, wB = search_weights(y, idxB, arr4, "rank", step=0.05)
    pA = transform(arr4, wA, "rank")
    pB = transform(arr4, wB, "rank")
    record(
        "blend_rank",
        dict(weights=wA, weights_Bfit=wB),
        ba_probs(y[idxB], pA[idxB]),
        ba_probs(y[idxA], pB[idxA]),
        ba_probs(y, pA),
    )

    # d2 log-space blend + frequency-prior bias (2-stage, both fit on half)
    def fit_logblend_prior(fit_idx):
        sw, ww = search_weights(y, fit_idx, arr4, "log", step=0.05)
        L = transform(arr4, ww, "log")
        Lfit = logp(L)
        bg, bs = 0.0, -1.0
        for g in GAMMA:
            sc = fast_ba(y[fit_idx], apply_bias(Lfit[fit_idx], prior_bias(g)).argmax(1))
            if sc > bs:
                bs, bg = sc, float(g)
        return ww, bg

    wA, gA2 = fit_logblend_prior(idxA)
    wB, gB2 = fit_logblend_prior(idxB)
    LA = transform(arr4, wA, "log")
    LB = transform(arr4, wB, "log")
    pA = apply_bias(logp(LA), prior_bias(gA2))
    pB = apply_bias(logp(LB), prior_bias(gB2))
    record(
        "logblend_prior",
        dict(weights=wA, gamma=gA2, weights_Bfit=wB, gamma_Bfit=gB2),
        ba_probs(y[idxB], pA[idxB]),
        ba_probs(y[idxA], pB[idxA]),
        ba_probs(y, pA),
    )

    # ================= (e) clean end-to-end blend refit (sanity) =================
    log(
        "\n=== (e) Clean end-to-end: prob-blend weights refit on half (leakage check on exp20 weights) ==="
    )
    scA, wA = search_weights(y, idxA, arr4, "prob", step=0.05)
    scB, wB = search_weights(y, idxB, arr4, "prob", step=0.05)
    pA = transform(arr4, wA, "prob")
    pB = transform(arr4, wB, "prob")
    record(
        "blend_prob_refit",
        dict(weights=wA, weights_Bfit=wB, fit_BA=scA, fit_BA_B=scB),
        ba_probs(y[idxB], pA[idxB]),
        ba_probs(y[idxA], pB[idxA]),
        ba_probs(y, pA),
    )

    # ================= selection & save =================
    log("\n=== Selection (worst-case held-out gain = min(gain_A, gain_B)) ===")
    ranked = sorted(
        results.items(), key=lambda kv: min(kv[1]["gain_A"], kv[1]["gain_B"]), reverse=True
    )
    for name, r in ranked:
        log(f"  {name:>24s}: min_gain={min(r['gain_A'], r['gain_B']):+.6f} stable={r['stable']}")

    stable = [(n, r) for n, r in results.items() if r["stable"]]
    if stable:
        best_name, best_r = max(stable, key=lambda kv: min(kv[1]["gain_A"], kv[1]["gain_B"]))
        selection_reason = "best stable worst-case held-out gain"
    else:
        best_name, best_r = ranked[0]
        selection_reason = "NO stable gain best worst-case held-out gain (CAVEAT: not robust)"

    log(f"\nSELECTED: {best_name} ({selection_reason})")
    log(
        f"  fitA->B BA={best_r['fitA_B']:.6f} | fitB->A BA={best_r['fitB_A']:.6f} | "
        f"full(A-params) BA={best_r['full_Aparams']:.6f}"
    )

    # rebuild winning full-set probs with A-fitted params (definition in record closure)
    p = None
    if best_name == "temp_coord":
        p = apply_temps(arr4, fixed_w, best_r["params"]["T"])
    elif best_name == "bias_prior":
        p = apply_bias(base_logits, prior_bias(best_r["params"]["gamma"]))
    elif best_name == "bias_greedy":
        p = apply_bias(base_logits, np.array(best_r["params"]["bias"]))
    elif best_name.startswith("logreg_logit_C"):
        C = best_r["params"]["C"]
        p = (
            LogisticRegression(C=C, max_iter=2000)
            .fit(base_logits[idxA], y[idxA])
            .predict_proba(base_logits)
        )
    elif best_name in ("blend_prob", "blend_log", "blend_odds", "blend_rank", "blend_prob_refit"):
        p = transform(
            arr4,
            best_r["params"]["weights"],
            "prob" if best_name == "blend_prob_refit" else best_name.replace("blend_", ""),
        )
    elif best_name == "logblend_prior":
        LA = transform(arr4, best_r["params"]["weights"], "log")
        p = apply_bias(logp(LA), prior_bias(best_r["params"]["gamma"]))
    if p is None:
        raise RuntimeError("could not rebuild winning probs")

    p = p / p.sum(axis=1, keepdims=True)
    np.save(SAVE_PROBS_PATH, p.astype(np.float32))
    meta = {
        "method": best_name,
        "selection_reason": selection_reason,
        "params_A_fit": best_r["params"],
        "baseline_full_ba": BASELINE_FULL,
        "baseline_A": base_A,
        "baseline_B": base_B,
        "fitA_evalB_ba": best_r["fitA_B"],
        "fitB_evalA_ba": best_r["fitB_A"],
        "full_set_ba_with_A_params": best_r["full_Aparams"],
        "gain_A": best_r["gain_A"],
        "gain_B": best_r["gain_B"],
        "stable": best_r["stable"],
        "delta_vs_0_752711_full_Aparams": best_r["full_Aparams"] - BASELINE_FULL,
        "seed": SEED,
        "all_results": results,
    }
    SAVE_META_PATH.write_text(json.dumps(meta, indent=2))
    log(f"\nSaved calibrated probs -> {SAVE_PROBS_PATH}")
    log(f"Saved meta            -> {SAVE_META_PATH}")

    log("\n=== FINAL SUMMARY ===")
    log(f"baseline full BA = {BASELINE_FULL:.6f}")
    log(f"selected = {best_name}")
    log(
        f"best stable BA (worst-case held-out min) = {min(best_r['gain_A'], best_r['gain_B']):+.6f} gain "
        f"-> held-out A={best_r['fitB_A']:.6f} / B={best_r['fitA_B']:.6f}"
    )
    log(
        f"full-set BA with A-params = {best_r['full_Aparams']:.6f} "
        f"(delta vs baseline {best_r['full_Aparams'] - BASELINE_FULL:+.6f})"
    )
    log(
        f">=0.765 (A-params full)? {best_r['full_Aparams'] >= 0.765}  | "
        f">=0.765 (both held-out)? {(best_r['fitA_B'] >= 0.765) and (best_r['fitB_A'] >= 0.765)}"
    )

    (ROOT / "tmp/22_calibration_logit_blend.log").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
