#!/usr/bin/env python3
"""144 - BLOCKING guard for any candidate signal. Three mandatory filters, in order:
F1 (outer0 accuracy < 0.75) -> HARD REJECT before any gain computation.
F2 (correlation < 0.88 to current gate) -> REJECT.
F3 (direct cross-fit gain > +0.005 over BASE11 0.6965) -> ACCEPT.
This is the reusable gatekeeper: no signal can be celebrated without passing all three.
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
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
K = len(CLASSES)
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
y = np.array([CLASSES.index(m) for m in train["model"]])
g = train["prompt_id"].values
N = len(train)
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}


def normz(A):
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6)


z = np.load(
    ROOT
    / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24/outer0/validation_features.npz",
    allow_pickle=True,
)
o0 = np.array([id2row[i] for i in z["ids"].tolist()])
m0 = np.zeros(N, bool)
m0[o0] = True

# rebuild BASE11 gate (same as exp134 ALL_FULL minus new) and the 0.6985 stack
U = ROOT / "assets/inputs/utkarsh/ntl_lora_v3"
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
C24 = np.full((N, K), np.nan)
for j in range(5):
    zz = np.load(D / (f"job_{j}") / "valid_features.npz", allow_pickle=True)
    ids, F = zz["ids"].tolist(), zz["features"].astype(float)
    r = np.load(D / (f"job_{j}") / "readouts.npz", allow_pickle=True)
    perm = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([train.set_index("id").loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    rr = np.array([id2row[i] for i in ids])
    C24[rr] = (Fc @ r["center_coef"].T + r["center_intercept"])[:, perm]


def load_csv(path):
    d = pd.read_csv(path)
    cols = list(d.columns)
    P = np.full((N, K), np.nan)
    cmap = []
    for c in CLASSES:
        cmap.append(next((x for x in [c, "p_" + c, "pred_" + c] if x in cols), None))
    if any(x is None for x in cmap):
        return None
    vals = d[cmap].values.astype(float)
    ids = d["id"].astype(str).values
    for i in range(len(d)):
        P[id2row[ids[i]]] = vals[i]
    return np.log(np.clip(P, 1e-10, 1)) if np.isfinite(P).all() else None


D1 = ROOT / "assets/inputs/new_oof"
D2 = ROOT / "assets/inputs/new_oof2"
SIG = {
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
}
Z = {k: normz(v) for k, v in SIG.items() if v is not None}
W = {
    "U": 0.021,
    "T": 0.057,
    "C24": 0.203,
    "MIS": 0.140,
    "OLM": 0.023,
    "MB": 0.105,
    "L3": 0.117,
    "Q14": 0.038,
    "Q8": 0.173,
    "TSVM": 0.027,
    "LGB": 0.093,
}
base = sum(w * Z[k] for k, w in W.items())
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


def k2_ba(L, nseed=20):
    a = []
    for sd in range(nseed):
        s = sample(groups, sd)
        a.append(balanced_accuracy_score(y[s], L[s].argmax(1)))
    return float(np.mean(a))


def crossfit_gain(Lnew):
    """Direct cross-fit gain of adding Lnew to base: refit weights on 4 folds, score k=2 on 5th."""
    Zn = {k: normz(v) for k, v in SIG.items() if v is not None}
    Zn["NEW"] = normz(Lnew)
    names = list(Zn.keys())
    res = {}
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        Xtr = np.stack([Zn[k][tr] for k in names], axis=0)

        def loss(w):
            w = np.abs(w)
            w /= w.sum() + 1e-9
            return -balanced_accuracy_score(y[tr], np.tensordot(w, Xtr, axes=1).argmax(1))

        best = None
        bestv = -1
        for seed in range(4):
            r = minimize(
                loss,
                np.random.default_rng(seed).random(len(names)),
                method="Nelder-Mead",
                options={"maxiter": 70},
            )
            if -r.fun > bestv:
                bestv, best = -r.fun, np.abs(r.x) / np.abs(r.x).sum()
        teg = k2_groups(te)
        accs = []
        for sd in range(12):
            s = sample(teg, sd)
            L = np.tensordot(best, np.stack([Zn[k][s] for k in names], axis=0), axes=1)
            accs.append(float(balanced_accuracy_score(y[s], L.argmax(1))))
        res[f] = float(np.mean(accs))
    return float(np.mean(list(res.values())))


def guarded_accept(name, Lnew):
    """BLOCKING guard - returns (accepted, reason, diagnostics)."""
    if Lnew is None or not np.isfinite(Lnew).all():
        return False, "REJECT: nonfinite/missing", {}
    a0 = float((Lnew[m0].argmax(1) == y[m0]).mean())
    if a0 > 0.75:  # HARD REJECT BEFORE ANY GAIN COMPUTATION
        return False, f"REJECT F1: outer0={a0:.4f}>0.75 (contaminated)", {"outer0": a0}
    corr = float(np.corrcoef(normz(Lnew).ravel(), base.ravel())[0, 1])
    if corr >= 0.88:
        return False, f"REJECT F2: corr={corr:.3f}>=0.88 (redundant)", {"outer0": a0, "corr": corr}
    with_new = crossfit_gain(Lnew)
    gain = with_new - 0.6985224100442645  # best verified gate
    if gain <= 0.005:
        return (
            False,
            f"REJECT F3: gain={gain:+.4f}<=+0.005",
            {"outer0": a0, "corr": corr, "gain": gain},
        )
    return (
        True,
        f"ACCEPT: outer0={a0:.4f} corr={corr:.3f} gain={gain:+.4f}",
        {"outer0": a0, "corr": corr, "gain": gain},
    )


# self-test on known contaminated signals -> must REJECT at F1
sd = ROOT / "assets/inputs/new_oof3/ntl_oof"
ref = np.full((N, K), np.nan)
for f in range(5):
    dd = np.load(sd / f"oof_fold_{f}.npz", allow_pickle=True)
    ref[dd["row_id"].astype(int)] = dd["final_logits"]
print("SELFTEST shadowes:", guarded_accept("shadowes", ref))
print("SELFTEST random  :", guarded_accept("random", np.random.default_rng(0).normal(size=(N, K))))
print("GUARD READY - feed candidate logits to guarded_accept()", flush=True)
