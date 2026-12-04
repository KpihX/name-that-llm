#!/usr/bin/env python3
"""Canonical self-contained k=2 cross-fitted gate verifier (local mirror, no GPU).
Protocol equals tmp/165_guarded_accept_v4.py; baseline MUST reproduce 0.7436545527933395.
"""

import warnings

warnings.filterwarnings("ignore")
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
MIRROR = ROOT / "assets" / "inputs" / "oof_mirror"
CLASSES = [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
]
HALLEY = [
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "qwen3.8-max",
    "glm-5.3",
    "glm-5.3-flash",
    "kimi-k3",
]
REF = 0.7436545527933395
K = len(CLASSES)
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
y = np.array([CLASSES.index(m) for m in train["model"]])
g = train["prompt_id"].values
N = len(train)
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}


def normz(X):
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-6)


def load_csv(p):
    d = pd.read_csv(p)
    cols = list(d.columns)
    Q = np.full((N, K), np.nan)
    cmap = [next((x for x in [c, "p_" + c, "pred_" + c] if x in cols), None) for c in CLASSES]
    assert all(x is not None for x in cmap), p
    v = d[cmap].values.astype(float)
    ids = d["id"].astype(str).values
    for i in range(len(d)):
        Q[id2row[ids[i]]] = v[i]
    assert np.isfinite(Q).all()
    return np.log(np.clip(Q, 1e-10, 1))


D1 = ROOT / "assets/inputs/new_oof"
D2 = ROOT / "assets/inputs/new_oof2"
U = ROOT / "assets/inputs/utkarsh/ntl_lora_v3"
C24 = np.full((N, K), np.nan)
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
for j in range(5):
    zz = np.load(D / f"job_{j}/valid_features.npz", allow_pickle=True)
    ids, F = zz["ids"].tolist(), zz["features"].astype(float)
    r = np.load(D / f"job_{j}/readouts.npz", allow_pickle=True)
    p2 = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([train.set_index("id").loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    rr = np.array([id2row[i] for i in ids])
    C24[rr] = (Fc @ r["center_coef"].T + r["center_intercept"])[:, p2]
assert np.isfinite(C24).all()
BASE = {
    "U": np.load(U / "lora_oof_logits.npy").astype(float),
    "T": np.load(U / "tfidf_oof_scores.npy").astype(float),
    "C24": C24,
    "MIS": load_csv(D1 / "oof_mistral7b.csv"),
    "OLM": load_csv(D1 / "oof_olmo2_7b.csv"),
    "MB": np.load(OUT / "modernbert_oof_logits.npy").astype(float),
    "L3": load_csv(D2 / "oof_llama3_8b_lora.csv"),
    "Q14": load_csv(D2 / "oof_qwen3_14b_lora.csv"),
    "Q8": load_csv(D2 / "oof_qwen3_8b_lora.csv"),
    "TSVM": load_csv(D2 / "oof_tfidf_svm.csv"),
    "LGB": load_csv(D2 / "ens3_lgbm_w3_oof_proba.csv"),
    "TS": np.load(MIRROR / "assets__outputs__ts14b_oof_logits.npy").astype(float),
}
assert all(v.shape == (N, K) and np.isfinite(v).all() for v in BASE.values())
folds = np.load(U / "folds.npy")
prompts = list(dict.fromkeys(g))
groups = [np.where(g == p)[0] for p in prompts]
o0 = np.array(
    [
        id2row[i]
        for i in np.load(
            ROOT
            / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24/outer0/validation_features.npz",
            allow_pickle=True,
        )["ids"].tolist()
    ]
)
m0 = np.zeros(N, bool)
m0[o0] = True
FIX = {"TS": 0.45}


def k2_groups(rows):
    rs = set(rows.tolist())
    return [
        np.intersect1d(idx, np.array(sorted(rs)))
        for idx in groups
        if len(np.intersect1d(idx, np.array(sorted(rs)))) >= 2
    ]


def sample(gs, seed):
    rng = np.random.default_rng(seed)
    sel = []
    for idx in gs:
        sel.extend(rng.choice(idx, size=min(2, len(idx)), replace=False).tolist())
    return np.array(sel)


def build_w(names, v, fixed_idx, psum):
    w = np.zeros(len(names))
    for i, val in fixed_idx.items():
        w[i] = val
    v = np.abs(v)
    v /= v.sum() + 1e-9
    free = [j for j in range(len(names)) if j not in fixed_idx]
    for i, j in enumerate(free):
        w[j] = v[i] * (1.0 - psum)
    return w


def score_from_w(W, distinct=False):
    detail = {}
    for f in range(5):
        te = np.where(folds == f)[0]
        L = np.sum(W[:, te], axis=0)
        teg = k2_groups(te)
        accs = []
        for sd in range(16):
            s = sample(teg, sd)
            loc = np.array([np.where(te == r)[0][0] for r in s])
            if distinct:
                pred = L[loc].argmax(1).copy()
                for grp in k2_groups(s):
                    ii = [np.where(s == r)[0][0] for r in grp]
                    if len(ii) == 2 and pred[ii[0]] == pred[ii[1]]:
                        old = pred[ii[0]]
                        la, lb = L[loc[ii[0]]], L[loc[ii[1]]]
                        aa = np.argsort(la)[::-1][:4]
                        bb = np.argsort(lb)[::-1][:4]
                        best = None
                        for ca in aa:
                            if ca == old:
                                continue
                            for cb in bb:
                                if cb == old:
                                    continue
                                val = la[ca] + lb[cb]
                                if best is None or val > best[0]:
                                    best = (val, ca, cb)
                        if best is not None:
                            pred[ii[0]], pred[ii[1]] = best[1], best[2]
                accs.append(float(balanced_accuracy_score(y[s], pred)))
            else:
                accs.append(float(balanced_accuracy_score(y[s], L[loc].argmax(1))))
        detail[f] = float(np.mean(accs))
    return float(np.mean(list(detail.values()))), detail


def gate_nm(Z, distinct=False):
    names = list(Z.keys())
    fixed_idx = {names.index(k): v for k, v in FIX.items()}
    free = [i for i in range(len(names)) if i not in fixed_idx]
    psum = sum(FIX.values())
    W = np.zeros((len(names), N, K))
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        Xtr = np.stack([Z[k][tr] for k in names], axis=0)

        def loss(v):
            return -balanced_accuracy_score(
                y[tr], np.tensordot(build_w(names, v, fixed_idx, psum), Xtr, axes=1).argmax(1)
            )

        best, bv = None, -1
        for seed in range(4):
            rr = minimize(
                loss,
                np.random.default_rng(seed).random(len(free)),
                method="Nelder-Mead",
                options={"maxiter": 70},
            )
            if -rr.fun > bv:
                bv, best = -rr.fun, build_w(names, rr.x, fixed_idx, psum)
        for i, k in enumerate(names):
            W[i][te] = best[i] * Z[k][te]
    return score_from_w(W, distinct)


def gate_ce(Z, T=1.0, pin=True, distinct=False):
    names = list(Z.keys())
    fixed = {names.index(k): v for k, v in FIX.items()} if pin else {}
    free = [i for i in range(len(names)) if i not in fixed]
    psum = sum(fixed.values())
    W = np.zeros((len(names), N, K))
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        X = np.stack([Z[k][tr] for k in names], axis=0)
        yt = y[tr]

        def unpack(v):
            w = np.zeros(len(names))
            for i, val in fixed.items():
                w[i] = val
            v = np.abs(v)
            v /= v.sum() + 1e-9
            for i, j in enumerate(free):
                w[j] = v[i] * (1.0 - psum)
            return w

        def obj(v):
            lg = np.tensordot(unpack(v), X, axes=1) / T
            lg -= lg.max(1, keepdims=True)
            return (-lg[np.arange(len(yt)), yt] + logsumexp(lg, axis=1)).mean()

        best, bv = None, 1e18
        for seed in range(3):
            r = minimize(
                obj,
                np.random.default_rng(seed).random(len(free)),
                method="SLSQP",
                bounds=[(0, 1)] * len(free),
                constraints=[{"type": "eq", "fun": lambda v: np.sum(np.abs(v)) - 1}],
                options={"maxiter": 150, "ftol": 1e-8},
            )
            if r.fun < bv:
                bv, best = r.fun, unpack(r.x)
        for i, k in enumerate(names):
            W[i][te] = best[i] * Z[k][te]
    return score_from_w(W, distinct)


def atomic(name, obj):
    p = OUT / name
    t = p.with_suffix(".json.tmp")
    json.dump(obj, open(t, "w"), indent=2)
    t.replace(p)
    print("[saved]", name, flush=True)


def halley(path, log=True):
    a = np.asarray(np.load(path), dtype=float)
    if a.ndim == 3:
        a = a.mean(0)
    assert a.shape == (N, K)
    a = a[:, [HALLEY.index(c) for c in CLASSES]]
    return np.log(np.clip(a, 1e-12, 1)) if log else a


def q35_component(name="qwen14_center"):
    z = np.load(MIRROR / "assets__inputs__q35_oof__oof_predictions.npz", allow_pickle=True)
    names, cls = list(z["component_names"]), list(z["classes"])
    a = z["components"][names.index(name)].mean(0).astype(float)
    return a[:, [cls.index(c) for c in CLASSES]]


# --- exp224: CORRECTED per-class ensemble (fix exp224 scoring bug) ---
# exp223 stored the weight instead of weight*signal -> constant score -> chance 0.0556.
# Correct: L[i,c] = sum_s W[c,s] * Z_s[i,c]; regularize W[c,s] toward global scalar w_s.
import json
import time

import numpy as np

baseZ = {k: normz(v) for k, v in BASE.items()}
b0, _ = gate_nm(baseZ)
assert abs(b0 - REF) < 1e-6
EVAL = list(range(1600, 8000, 16))
TUNE = list(range(0, 320, 16))
RAW = {
    "lo": halley(MIRROR / "assets__inputs__llama8b_centered_loo_oof.npy"),
    "lg": halley(MIRROR / "assets__inputs__llama8b_centered_group_oof.npy"),
}
for m in ["lora14b_e2", "lora14b_p2x_g1", "lora14b_p9"]:
    P = np.asarray(np.load(f"assets/outputs/{m}_centered_group_oof.npy"), float)
    RAW[m] = P[:, [HALLEY.index(c) for c in CLASSES]]
PK = np.asarray(np.load("assets/outputs/kokatrn_centered_pref_oof.npy"), float)
RAW["kok"] = np.log(np.clip(PK, 1e-300, None))
CUR = {n: normz(v) for n, v in RAW.items()}
SEL = ["lo", "lg", "lora14b_e2", "lora14b_p2x_g1", "kok", "lora14b_p9"]
Z = dict(baseZ)
for n in SEL:
    Z[n] = CUR[n]
names = list(Z.keys())
S = len(names)
print(f"signals ({S})", flush=True)


def fit_global(Z):
    names = list(Z.keys())
    fi = {names.index("TS"): 0.45}
    free = [i for i in range(len(names)) if i not in fi]
    ps = 0.45
    W = np.zeros((len(names), N, K))
    BW = np.zeros((5, len(names)))
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        X = np.stack([Z[k][tr] for k in names], axis=0)

        def build(v):
            w = np.zeros(len(names))
            w[names.index("TS")] = ps
            v = np.abs(v)
            v /= v.sum() + 1e-9
            for i, j in enumerate(free):
                w[j] = v[i] * (1 - ps)
            return w

        def loss(v):
            return -balanced_accuracy_score(y[tr], np.tensordot(build(v), X, axes=1).argmax(1))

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
        BW[f] = best
        for i, k in enumerate(names):
            W[i][te] = best[i] * Z[k][te]
    return W, BW


Wg, BW = fit_global(Z)


def fit_perclass(Z, BW, ndraw=16, lam=0.05):
    names = list(Z.keys())
    S = len(names)
    Wpc = np.zeros((S, N, K))
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        fr = np.concatenate([sample(k2_groups(tr), d) for d in range(ndraw)])
        X = np.stack([Z[k][fr] for k in names], axis=0)
        Xt = X.transpose(1, 0, 2)
        yf = y[fr]
        M = len(yf)
        idx = np.arange(M)
        W0 = np.tile(BW[f][None, :], (K, 1))

        def obj(wv):
            W = wv.reshape(K, S)
            L = np.einsum("cs,msc->mc", W, Xt)
            L -= L.max(1, keepdims=True)
            ex = np.exp(L)
            P = ex / ex.sum(1, keepdims=True)
            ce = -np.log(np.clip(P[idx, yf], 1e-12, None)).mean()
            dP = P.copy()
            dP[idx, yf] -= 1
            grad = np.einsum("mc,msc->cs", dP, Xt) / M + 2 * lam * (W - W0)
            return ce, grad.ravel()

        r = minimize(
            obj, W0.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 200, "ftol": 1e-10}
        )
        W = r.x.reshape(K, S)
        for s in range(S):
            Wpc[s][te] = W[:, s][None, :] * Z[names[s]][te]
    return Wpc


def score(Wpc, offsets):
    per = {}
    for off in offsets:
        fa = []
        for f in range(5):
            te = np.where(folds == f)[0]
            L = np.sum(Wpc[:, te], axis=0)
            teg = k2_groups(te)
            accs = []
            for sd in range(16):
                s = sample(teg, off + sd)
                loc = np.array([np.where(te == r)[0][0] for r in s])
                accs.append(float(balanced_accuracy_score(y[s], L[loc].argmax(1))))
            fa.append(float(np.mean(accs)))
        per[off] = float(np.mean(fa))
    return per


def stats(per, seed=7):
    a = np.array(list(per.values()))
    rng = np.random.default_rng(seed)
    b = np.array([rng.choice(a, len(a), replace=True).mean() for _ in range(20000)])
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {
        "mean": float(a.mean()),
        "ci95": [float(lo), float(hi)],
        "ge_mean": bool(a.mean() >= 0.765),
        "ge_ci_low": bool(lo >= 0.765),
    }


# sanity: global scalar reconstruction must reproduce the 0.7599 full6 argmax gate
WgL = np.sum(Wg, axis=0)


def scoreL(L, offsets):
    per = {}
    for off in offsets:
        fa = []
        for f in range(5):
            te = np.where(folds == f)[0]
            teg = k2_groups(te)
            accs = []
            for sd in range(16):
                s = sample(teg, off + sd)
                loc = np.array([np.where(te == r)[0][0] for r in s])
                accs.append(float(balanced_accuracy_score(y[s], L[loc].argmax(1))))
            fa.append(float(np.mean(accs)))
        per[off] = float(np.mean(fa))
    return per


san = stats(scoreL(WgL, EVAL))
print(f"global reconstruction sanity: {san['mean']:.6f} (expect ~0.7599)", flush=True)
res = {"sanity_global": san}
t0 = time.time()
for ndraw in [16, 32]:
    for lam in [0.01, 0.1, 1.0]:
        Wpc = fit_perclass(Z, BW, ndraw=ndraw, lam=lam)
        st_t = stats(score(Wpc, TUNE))
        st_e = stats(score(Wpc, EVAL))
        key = f"pc_nd{ndraw}_lam{lam}"
        res[key] = {"tune": st_t, "eval": st_e}
        print(
            f"{key:20s} TUNE={st_t['mean']:.6f} EVAL={st_e['mean']:.6f} CI=[{st_e['ci95'][0]:.6f},{st_e['ci95'][1]:.6f}] GE={st_e['ge_mean']}",
            flush=True,
        )
        atomic(
            "canonical_gate_224_perclass_corrected.json",
            {"baseline": b0, "selection": SEL, "results": res, "elapsed_s": time.time() - t0},
        )
print("DONE", time.time() - t0, flush=True)
