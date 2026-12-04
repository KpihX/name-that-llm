#!/usr/bin/env python3
"""136 - FINAL extended k=2 cross-fitted gate: 11 signals + desklib (DK).
Weights fit on FULL argmax of 4 folds, scored k=2 on 5th. Requires gate_k2 >= 0.765.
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
D2 = ROOT / "assets/inputs/new_oof2"
D1 = ROOT / "assets/inputs/new_oof"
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


SIG = {}
U = ROOT / "assets/inputs/utkarsh/ntl_lora_v3"
SIG["U"] = np.load(U / "lora_oof_logits.npy").astype(float)
SIG["T"] = np.load(U / "tfidf_oof_scores.npy").astype(float)
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
C24 = np.full((N, K), np.nan)
for j in range(5):
    z = np.load(D / (f"job_{j}") / "valid_features.npz", allow_pickle=True)
    ids, F = z["ids"].tolist(), z["features"].astype(float)
    r = np.load(D / (f"job_{j}") / "readouts.npz", allow_pickle=True)
    perm = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([train.set_index("id").loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = F.copy()
    for ix in gr:
        Fc[ix] -= F[ix].mean(0)
    rr = np.array([id2row[i] for i in ids])
    C24[rr] = (Fc @ r["center_coef"].T + r["center_intercept"])[:, perm]
SIG["C24"] = C24
SIG["MIS"] = load_csv(D1 / "oof_mistral7b.csv")
SIG["OLM"] = load_csv(D1 / "oof_olmo2_7b.csv")
SIG["MB"] = np.load(OUT / "modernbert_oof_logits.npy").astype(float)
SIG["L3"] = load_csv(D2 / "oof_llama3_8b_lora.csv")
SIG["Q14"] = load_csv(D2 / "oof_qwen3_14b_lora.csv")
SIG["Q8"] = load_csv(D2 / "oof_qwen3_8b_lora.csv")
SIG["TSVM"] = load_csv(D2 / "oof_tfidf_svm.csv")
SIG["LGB"] = load_csv(D2 / "ens3_lgbm_w3_oof_proba.csv")
if (OUT / "desklib_oof_logits.npy").exists():
    SIG["DK"] = np.load(OUT / "desklib_oof_logits.npy").astype(float)
    dkm = json.load(open(OUT / "desklib_extract_meta.json"))
    print(f"DK acc_on_train={dkm['acc_on_train']:.4f}", flush=True)
    if dkm["acc_on_train"] > 0.75:
        print("DK CONTAMINATED - excluded", flush=True)
        SIG.pop("DK")
Z = {k: normz(v) for k, v in SIG.items() if v is not None}
print("signals", list(Z.keys()), flush=True)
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


def gate(names, label):
    detail = {}
    for f in range(5):
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        Xtr = np.stack([Z[k][tr] for k in names], axis=0)

        def loss(w):
            w = np.abs(w)
            w /= w.sum() + 1e-9
            return -balanced_accuracy_score(y[tr], np.tensordot(w, Xtr, axes=1).argmax(1))

        best = None
        bestv = -1
        for seed in range(5):
            r = minimize(
                loss,
                np.random.default_rng(seed).random(len(names)),
                method="Nelder-Mead",
                options={"maxiter": 80},
            )
            if -r.fun > bestv:
                bestv, best = -r.fun, np.abs(r.x) / np.abs(r.x).sum()
        teg = k2_groups(te)
        accs = []
        for sd in range(16):
            s = sample(teg, sd)
            L = np.tensordot(best, np.stack([Z[k][s] for k in names], axis=0), axes=1)
            accs.append(float(balanced_accuracy_score(y[s], L.argmax(1))))
        detail[f] = (
            float(np.mean(accs)),
            bestv,
            {k: round(float(v), 3) for k, v in zip(names, best)},
        )
    avg = float(np.mean([v[0] for v in detail.values()]))
    print(f"\n{label}: gate_k2={avg:.4f} | >=0.765? {avg >= 0.765}", flush=True)
    for f, v in detail.items():
        print(f"  fold{f} held_k2={v[0]:.4f} fitBA={v[1]:.4f} w={v[2]}", flush=True)
    return avg, detail


res = {}
for names, label in [
    (list(Z.keys()), "ALL_EXTENDED"),
    (["C24", "MIS", "MB", "L3", "Q14", "Q8", "DK"], "STRONG+DK")
    if "DK" in Z
    else (["C24", "MIS", "MB", "L3", "Q14", "Q8"], "STRONG"),
]:
    a, d = gate(names, label)
    res[label] = {"gate_k2": a, "folds": d}
meta = {
    "script": "136_gate_final_extended.py",
    "by_subset": res,
    "best": max(v["gate_k2"] for v in res.values()),
    "ge_target": bool(max(v["gate_k2"] for v in res.values()) >= 0.765),
}
(OUT / "k2_gate_final_extended_meta.json").write_text(json.dumps(meta, indent=2))
print("saved", flush=True)
