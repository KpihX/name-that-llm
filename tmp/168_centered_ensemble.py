#!/usr/bin/env python3
"""163 - Corrected guarded_accept: identical optimizer for baseline and candidate.
Fixes two defects in 160/162:
  (A) pin weights were used in loss but NOT in scoring (scored with raw optimizer vector);
  (B) F3 compared an unpinned 13-signal gate against a PINNED 12-signal reference.
Protocol: TS fixed at 0.45 (exp152 reference). All other weights (incl. candidate)
are fit on 4 folds, k=2 scored on the 5th. Baseline MUST reproduce 0.743655.
"""

import warnings

warnings.filterwarnings("ignore")
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score

ROOT = Path("/tmp/ntl")
OUT = ROOT / "assets/outputs"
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
K = len(CLASSES)
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
y = np.array([CLASSES.index(m) for m in train["model"]])
g = train["prompt_id"].values
N = len(train)
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}


def normz(X):
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-6)


U = ROOT / "assets/inputs/utkarsh/ntl_lora_v3"


def load_csv(p):
    d = pd.read_csv(p)
    cols = list(d.columns)
    Q = np.full((N, K), np.nan)
    cmap = [next((x for x in [c, "p_" + c, "pred_" + c] if x in cols), None) for c in CLASSES]
    v = d[cmap].values.astype(float)
    ids = d["id"].astype(str).values
    for i in range(len(d)):
        Q[id2row[ids[i]]] = v[i]
    return np.log(np.clip(Q, 1e-10, 1)) if np.isfinite(Q).all() else None


D1 = ROOT / "assets/inputs/new_oof"
D2 = ROOT / "assets/inputs/new_oof2"
C24 = np.full((N, K), np.nan)
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
for j in range(5):
    zz = np.load(D / (f"job_{j}") / "valid_features.npz", allow_pickle=True)
    ids, F = zz["ids"].tolist(), zz["features"].astype(float)
    r = np.load(D / (f"job_{j}") / "readouts.npz", allow_pickle=True)
    p2 = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([train.set_index("id").loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    rr = np.array([id2row[i] for i in ids])
    C24[rr] = (Fc @ r["center_coef"].T + r["center_intercept"])[:, p2]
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
    "TS": np.load(OUT / "ts14b_oof_logits.npy").astype(float),
}
folds = np.load(U / "folds.npy")
prompts = list(dict.fromkeys(g))
groups = [np.where(g == p)[0] for p in prompts]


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


FIX = {"TS": 0.45}


def gate(Z):
    """TS fixed; other weights fit on 4 folds; SAME w used in loss and scoring."""
    names = list(Z.keys())
    fixed_idx = {names.index(k): v for k, v in FIX.items()}
    free = [i for i in range(len(names)) if i not in fixed_idx]
    detail = {}
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        Xtr = np.stack([Z[k][tr] for k in names], axis=0)
        Xte = np.stack([Z[k][te] for k in names], axis=0)

        def build(v):
            w = np.zeros(len(names))
            for i, val in fixed_idx.items():
                w[i] = val
            v = np.abs(v)
            v /= v.sum() + 1e-9
            for i, j in enumerate(free):
                w[j] = v[i] * (1 - sum(fixed_idx.values()))
            return w

        def loss(v):
            return -balanced_accuracy_score(y[tr], np.tensordot(build(v), Xtr, axes=1).argmax(1))

        best = None
        bestv = -1
        for seed in range(4):
            rr = minimize(
                loss,
                np.random.default_rng(seed).random(len(free)),
                method="Nelder-Mead",
                options={"maxiter": 70},
            )
            if -rr.fun > bestv:
                bestv, best = -rr.fun, build(rr.x)
        w = best  # build() already applied inside the optimizer loop
        teg = k2_groups(te)
        accs = []
        for sd in range(16):
            s = sample(teg, sd)
            local = np.array([np.where(te == r)[0][0] for r in s])
            Lg = np.tensordot(w, Xte[:, local], axes=1)
            accs.append(float(balanced_accuracy_score(y[s], Lg.argmax(1))))
        detail[f] = float(np.mean(accs))
    return float(np.mean(list(detail.values())))


baseZ = {k: normz(v) for k, v in BASE.items()}
b0 = gate(baseZ)
print(
    f"BASELINE 12 signals (TS pinned 0.45) = {b0:.9f}  target_ref=0.743654553  diff={b0 - 0.7436545527933395:+.2e}",
    flush=True,
)
assert abs(b0 - 0.7436545527933395) < 1e-6, "baseline does not reproduce exp152 - ABORT"


def load_candidate(path, mode="halley", is_log=False, component=None):
    z = np.load(path, allow_pickle=True)
    is_npz = hasattr(z, "files")
    if is_npz and "components" in z.files:
        names = list(z["component_names"])
        cls = list(z["classes"])
        key = component or "qwen14_center"
        A = z["components"][names.index(key)].mean(0).astype(float)
        pm = [cls.index(c) for c in CLASSES]
        A = A[:, pm]
    elif is_npz:
        key = "oof_predictions" if "oof_predictions" in z.files else list(z.files)[0]
        A = np.asarray(z[key], dtype=float)
        if A.ndim == 3:
            A = A.mean(0)
        assert A.shape == (N, K), f"shape {A.shape}"
        if mode == "halley":
            pm = [HALLEY.index(c) for c in CLASSES]
            A = A[:, pm]
    else:
        A = np.asarray(z, dtype=float)
        if A.ndim == 3:
            A = A.mean(0)
        assert A.shape == (N, K), f"shape {A.shape}"
        if mode == "halley":
            pm = [HALLEY.index(c) for c in CLASSES]
            A = A[:, pm]
    return A if is_log else np.log(np.clip(A, 1e-12, 1))


import itertools

NAMES = ["olmo13b_p5", "gemma9b_v1", "glm9b_p4", "q27b_p2x", "llama8b"]
CEN = {}
for nm in NAMES:
    p = ROOT / "assets/inputs" / f"{nm}_centered_group_oof.npy"
    A = np.asarray(np.load(p), dtype=float)
    pm = [HALLEY.index(c) for c in CLASSES]
    A = A[:, pm]
    CEN[nm] = normz(np.log(np.clip(A, 1e-12, 1)))
print("INTER-CORRELATION of centered signals (flattened):", flush=True)
ks = list(CEN)
print("  " + " ".join(f"{k[:8]:>9s}" for k in ks), flush=True)
for a in ks:
    print(
        f"{a[:8]:8s} "
        + " ".join(f"{np.corrcoef(CEN[a].ravel(), CEN[b].ravel())[0, 1]:9.3f}" for b in ks),
        flush=True,
    )
# cross-fitted combination weights: fit on 4 folds, apply to 5th
comb = np.zeros((N, K))
Wfit = {}
for f in range(5):
    tr = np.where(folds != f)[0]
    te = np.where(folds == f)[0]
    Xtr = np.stack([CEN[k][tr] for k in ks], axis=0)

    def loss(v):
        v = np.abs(v)
        v /= v.sum() + 1e-9
        return -balanced_accuracy_score(y[tr], np.tensordot(v, Xtr, axes=1).argmax(1))

    best = None
    bv = -1
    for seed in range(4):
        rr = minimize(
            loss,
            np.random.default_rng(seed).random(len(ks)),
            method="Nelder-Mead",
            options={"maxiter": 80},
        )
        if -rr.fun > bv:
            bv, best = -rr.fun, np.abs(rr.x) / np.abs(rr.x).sum()
    Wfit[f] = best
    comb[te] = np.tensordot(best, np.stack([CEN[k][te] for k in ks], axis=0), axes=1)
    print(f"fold{f} weights " + ", ".join(f"{k[:6]}={w:.3f}" for k, w in zip(ks, best)), flush=True)
# equal-weight version
eq = np.mean(np.stack([CEN[k] for k in ks], axis=0), axis=0)
baseZ = {k: normz(v) for k, v in BASE.items()}
b0 = gate(baseZ)
print(f"BASELINE {b0:.9f} (ref 0.743654553)", flush=True)
assert abs(b0 - 0.7436545527933395) < 1e-6, "baseline drift - ABORT"
zc = np.load(
    ROOT
    / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24/outer0/validation_features.npz",
    allow_pickle=True,
)
o0 = np.array([id2row[i] for i in zc["ids"].tolist()])
m0 = np.zeros(N, bool)
m0[o0] = True


def eval_cand(name, M):
    a0 = float((M[m0].argmax(1) == y[m0]).mean())
    Z = dict(baseZ)
    Z["CAND"] = normz(M)
    baseref = sum(
        w * Z[k]
        for k, w in {
            "U": 0.010,
            "T": 0.028,
            "C24": 0.094,
            "MIS": 0.069,
            "OLM": 0.011,
            "MB": 0.047,
            "L3": 0.056,
            "Q14": 0.019,
            "Q8": 0.084,
            "TSVM": 0.014,
            "LGB": 0.046,
            "TS": 0.45,
        }.items()
    )
    corr = float(np.corrcoef(Z["CAND"].ravel(), baseref.ravel())[0, 1])
    b1 = gate(Z)
    gain = b1 - b0
    print(
        f"{name:26s} outer0={a0:.4f} corr={corr:.4f} gate={b1:.6f} gain={gain:+.6f} F1={a0 < 0.75} F2={corr < 0.88} F3={gain > 0.005}",
        flush=True,
    )
    return {
        "outer0": a0,
        "corr": corr,
        "gate": b1,
        "gain": gain,
        "F1": bool(a0 < 0.75),
        "F2": bool(corr < 0.88),
        "F3": bool(gain > 0.005),
    }


res = {
    "equal_weight": eval_cand("CENT_equal_weight", eq),
    "crossfit_weight": eval_cand("CENT_crossfit_weight", comb),
}
json.dump(
    {
        "baseline": b0,
        "intercorr": {
            f"{a}|{b}": float(np.corrcoef(CEN[a].ravel(), CEN[b].ravel())[0, 1])
            for a, b in itertools.combinations(ks, 2)
        },
        "fold_weights": {str(k): v.tolist() for k, v in Wfit.items()},
        "results": res,
    },
    open(OUT / "centered_ensemble_meta.json", "w"),
    indent=2,
)
print("saved", flush=True)
