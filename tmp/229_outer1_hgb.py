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


# --- exp229: outer1 prompt-disjoint validation of HGB i100/l31, PLAIN ARGMAX canonical ---
import json
import time

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.sparse import diags, hstack
from scipy.spatial.distance import squareform
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

baseZ = {k: normz(v) for k, v in BASE.items()}
b0, _ = gate_nm(baseZ)
assert abs(b0 - REF) < 1e-6
RAW = {
    "lo": halley(MIRROR / "assets__inputs__llama8b_centered_loo_oof.npy"),
    "lg": halley(MIRROR / "assets__inputs__llama8b_centered_group_oof.npy"),
}
for m in ["lora14b_e2", "lora14b_p2x_g1", "lora14b_p9"]:
    PP = np.asarray(np.load(f"assets/outputs/{m}_centered_group_oof.npy"), float)
    RAW[m] = PP[:, [HALLEY.index(c) for c in CLASSES]]
PK = np.asarray(np.load("assets/outputs/kokatrn_centered_pref_oof.npy"), float)
RAW["kok"] = np.log(np.clip(PK, 1e-300, None))
SIGS = dict(baseZ)
SIGS.update({n: normz(v) for n, v in RAW.items()})
X = np.concatenate([SIGS[s] for s in SIGS], axis=1)
# HGB OOF predictions (i100/l31)
P = np.zeros((N, K))
for f in range(5):
    tr = np.where(folds != f)[0]
    te = np.where(folds == f)[0]
    mdl = HistGradientBoostingClassifier(
        max_iter=100,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        learning_rate=0.1,
        early_stopping=False,
        random_state=0,
    )
    mdl.fit(X[tr], y[tr])
    P[te] = mdl.predict_proba(X[te])
LP = np.log(np.clip(P, 1e-12, 1))


# sanity 1: TS known signal on full k2 (expect ~0.69)
def k2score(L, ylocal, group_index, offsets, distinct=False):
    accs = []
    for off in offsets:
        rr = []
        for gi in group_index:
            if len(gi) < 2:
                continue
            rng = np.random.default_rng(off + len(rr))
            rr.extend(rng.choice(gi, size=min(2, len(gi)), replace=False).tolist())
        rr = np.array(rr)
        lg = L[rr]
        pred = lg.argmax(1).copy()
        pos = 0
        if distinct:
            for gi in group_index:
                if len(gi) < 2:
                    continue
                m = min(2, len(gi))
                ii = np.arange(pos, pos + m)
                pos += m
                if m == 2 and pred[ii[0]] == pred[ii[1]]:
                    r, c = linear_sum_assignment(-lg[ii])
                    pred[ii[0]], pred[ii[1]] = c[r]
        accs.append(float(balanced_accuracy_score(ylocal[rr], pred)))
    return float(np.mean(accs)), len(accs)


san, _ = k2score(
    baseZ["TS"],
    y,
    [np.where(g == p)[0] for p in dict.fromkeys(g) if len(np.where(g == p)[0]) >= 2],
    list(range(1600, 8000, 16)),
    False,
)
print(f"TS sanity full k2 argmax={san:.6f} (expect ~0.686)", flush=True)
# sanity 2: HGB full k2 argmax on 1600-8000 (expect ~0.7728)
fullg = [np.where(g == p)[0] for p in dict.fromkeys(g) if len(np.where(g == p)[0]) >= 2]
hfull, _ = k2score(LP, y, fullg, list(range(1600, 8000, 16)), False)
print(f"HGB full k2 argmax={hfull:.6f} (expect ~0.7728)", flush=True)
# outer1 rows
z = np.load(
    "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24/outer1/validation_features.npz",
    allow_pickle=True,
)
o1 = np.array([id2row[i] for i in z["ids"].tolist()])
pos1 = {int(r): i for i, r in enumerate(o1)}
print("outer1 rows", len(o1), "prompts", len(set(g[o1])), flush=True)
oracle1 = [np.intersect1d(np.where(g == p)[0], o1) for p in dict.fromkeys(g)]
oracle1 = [x for x in oracle1 if len(x) >= 2]
oracle_local = [np.array([pos1[int(r)] for r in x]) for x in oracle1]
OFF = list(range(0, 320, 16))
FRESH = list(range(8000, 20000, 16))
res = {"sanity_TS": san, "sanity_HGB_full": hfull, "outer1_rows": int(len(o1))}
for tag, offs in [("OFF", OFF), ("FRESH", FRESH)]:
    a_o, _ = k2score(LP[o1], y[o1], oracle_local, offs, False)
    a_od, _ = k2score(LP[o1], y[o1], oracle_local, offs, True)
    res[f"oracle_{tag}_argmax"] = a_o
    res[f"oracle_{tag}_distinct"] = a_od
    print(f"outer1 ORACLE {tag}: argmax={a_o:.6f} distinct={a_od:.6f}", flush=True)
# inferred groups from TF-IDF on outer1 texts only (no prompt_id)
texts1 = [train["text"].astype(str).iloc[r] for r in o1]
vw = TfidfVectorizer(
    analyzer="word", ngram_range=(1, 2), max_features=60000, sublinear_tf=True, min_df=2
)
vc = TfidfVectorizer(
    analyzer="char_wb", ngram_range=(3, 5), max_features=60000, sublinear_tf=True, min_df=2
)
Xw = vw.fit_transform(texts1)
Xc = vc.fit_transform(texts1)
XX = hstack([Xw, Xc]).tocsr().astype(np.float32)
nrm = np.sqrt(np.asarray(XX.multiply(XX).sum(1)).ravel() + 1e-9)
Xn = diags(1.0 / nrm) @ XX
S = (Xn @ Xn.T).toarray()
np.fill_diagonal(S, 0)
D = 1 - S
D = (D + D.T) / 2
np.fill_diagonal(D, 0)
Zl = linkage(squareform(D, checks=False), method="average")
for k in [25, 30, 35, 40]:
    lab = fcluster(Zl, k, criterion="maxclust")
    ig = [np.where(lab == c)[0] for c in np.unique(lab)]
    ig = [x for x in ig if len(x) >= 2]
    m, _ = k2score(LP[o1], y[o1], ig, OFF, False)
    res[f"inferred_k{k}_argmax"] = m
    print(f"outer1 INFERRED k={k} argmax={m:.6f} groups={len(ig)}", flush=True)
atomic(
    "canonical_gate_229_outer1_hgb.json",
    {"baseline": b0, "config": "HGB i100/l31 plain argmax", "results": res},
)
print("DONE", flush=True)
