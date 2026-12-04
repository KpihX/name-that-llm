#!/usr/bin/env python3
"""143 - Score folded-Llama OOF features with PLAIN readout (deployment-safe at k=2).
NO prompt centering (invalid at k=1-3). Apply triple filter: outer0<0.75, corr<0.88,
direct cross-fit gain>+0.005. Add survivor to k=2 gate if it passes all three.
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


folds = np.load(ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy")
# Fold mapping EXACTLY as exp120 extraction (fivefold dataset, 540 rows/fold)
fold_of = np.full(N, -1, int)
FIVED = ROOT / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24"
for k in range(5):
    z = np.load(FIVED / f"outer{k}" / "validation_features.npz", allow_pickle=True)
    fold_of[[id2row[i] for i in z["ids"].tolist()]] = k

# 1) load folded-Llama features (one adapter per fold, held out)
LL = np.full((N, K), np.nan)
for f in range(5):
    p = OUT / f"llama_oof_features_f{f}.npy"
    if not p.exists():
        print(f"MISSING {p.name}", flush=True)
        raise SystemExit(0)
    Z = np.load(p)
    rows = np.where(fold_of == f)[0]
    h = torch_load = None
    import torch

    ad = {0: "f0", 1: "f2", 2: "f4", 3: "f1", 4: "f0"}[f]
    heads = torch.load(
        ROOT / "assets/inputs/dhruv_fold" / f"ll8v5_{ad}" / "heads.pt",
        map_location="cpu",
        weights_only=False,
    )
    W = heads["plain.weight"].numpy().astype(np.float64)
    b = heads["plain.bias"].numpy().astype(np.float64)
    LL[rows] = Z.astype(np.float64) @ W.T + b
    print(f"fold{f} adapter ll8v5_{ad} n={len(rows)}", flush=True)
assert np.isfinite(LL).all()

# 2) triple filter
z = np.load(
    ROOT
    / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24/outer0/validation_features.npz",
    allow_pickle=True,
)
o0 = np.array([id2row[i] for i in z["ids"].tolist()])
m0 = np.zeros(N, bool)
m0[o0] = True
a0 = (LL[m0].argmax(1) == y[m0]).mean()
a1 = (LL[~m0].argmax(1) == y[~m0]).mean()
print(
    f"LLAMA PLAIN full={balanced_accuracy_score(y, LL.argmax(1)):.4f} outer0={a0:.4f} rest={a1:.4f}",
    flush=True,
)
F1 = a0 < 0.75

# 3) current gate base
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
    vals = d[cmap].values.astype(float)
    ids = d["id"].astype(str).values
    for i in range(len(d)):
        P[id2row[ids[i]]] = vals[i]
    return np.log(np.clip(P, 1e-10, 1))


D1 = ROOT / "assets/inputs/new_oof"
D2 = ROOT / "assets/inputs/new_oof2"
SIG = {
    "U": np.load(U / "lora_oof_logits.npy").astype(float),
    "C24": C24,
    "MIS": load_csv(D1 / "oof_mistral7b.csv"),
    "MB": np.load(OUT / "modernbert_oof_logits.npy").astype(float),
    "L3": load_csv(D2 / "oof_llama3_8b_lora.csv"),
    "Q14": load_csv(D2 / "oof_qwen3_14b_lora.csv"),
    "Q8": load_csv(D2 / "oof_qwen3_8b_lora.csv"),
    "LGB": load_csv(D2 / "ens3_lgbm_w3_oof_proba.csv"),
}
W = {
    "U": 0.021,
    "C24": 0.203,
    "MIS": 0.140,
    "MB": 0.105,
    "L3": 0.117,
    "Q14": 0.038,
    "Q8": 0.173,
    "LGB": 0.093,
}
base = sum(w * normz(SIG[k]) for k, w in W.items())
corr = float(np.corrcoef(normz(LL).ravel(), base.ravel())[0, 1])
F2 = corr < 0.88
print(f"corr to gate={corr:.3f} F1={F1} F2={F2}", flush=True)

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
        Xtr = np.stack([Z[tr] for k, Z in names], axis=0)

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
            L = np.tensordot(best, np.stack([Z[s] for k, Z in names], axis=0), axes=1)
            accs.append(float(balanced_accuracy_score(y[s], L.argmax(1))))
        detail[f] = float(np.mean(accs))
    avg = float(np.mean(list(detail.values())))
    print(f"{label}: gate_k2={avg:.4f} | >=0.765? {avg >= 0.765}", flush=True)
    return avg, detail


Zg = {k: normz(v) for k, v in SIG.items()}
Zg["LLP"] = normz(LL)
base_names = list(Zg.keys())[:-1]
a0g, _ = gate([(k, Zg[k]) for k in base_names], "BASE11")
a1g, _ = gate([(k, Zg[k]) for k in base_names + ["LLP"]], "BASE11+LLAMA_PLAIN")
gain = a1g - a0g
F3 = gain > 0.005
print(
    f"DIRECT CROSS-FIT GAIN={gain:+.4f} F3={F3} | ALL THREE={'PASS' if F1 and F2 and F3 else 'FAIL'}",
    flush=True,
)
json.dump(
    {
        "outer0": float(a0),
        "full": float(balanced_accuracy_score(y, LL.argmax(1))),
        "corr": corr,
        "F1": bool(F1),
        "F2": bool(F2),
        "base_gate": a0g,
        "with_llama": a1g,
        "gain": gain,
        "F3": bool(F3),
    },
    open(OUT / "llama_plain_score_meta.json", "w"),
    indent=2,
)
print("saved", flush=True)
