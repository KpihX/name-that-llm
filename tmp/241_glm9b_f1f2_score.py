#!/usr/bin/env python3
"""F1/F2 guard scoring for mathleteutd glm9v3 OOF. CPU-only, local project.
Mirrors tmp/165_guarded_accept_v4.py (normz signals, baseref weights, corr<0.88).
"""

import json, warnings

warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/kpihx/Labs/Pro/Kaggle/name-that-llm")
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
K = 18
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
y = np.array([CLASSES.index(m) for m in train["model"]])
N = len(train)
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}


def normz(X):
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-6)


def load_csv(p):
    d = pd.read_csv(p)
    cols = list(d.columns)
    cmap = [next((x for x in [c, "p_" + c, "pred_" + c] if x in cols), None) for c in CLASSES]
    assert all(x is not None for x in cmap), f"missing cols {p}"
    Q = np.full((N, K), np.nan)
    v = d[cmap].values.astype(float)
    ids = d["id"].astype(str).values
    for i in range(len(d)):
        Q[id2row[ids[i]]] = v[i]
    assert np.isfinite(Q).all(), f"unmapped rows {p}"
    return np.log(np.clip(Q, 1e-10, 1))


U = ROOT / "assets/inputs/utkarsh/ntl_lora_v3"
D1 = ROOT / "assets/inputs/new_oof"
D2 = ROOT / "assets/inputs/new_oof2"
MIR = ROOT / "assets/inputs/oof_mirror"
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
sig = {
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
    "TS": np.load(MIR / "assets__outputs__ts14b_oof_logits.npy").astype(float),
}
Z = {k: normz(v) for k, v in sig.items()}
W = {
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
}
baseref = sum(w * Z[k] for k, w in W.items())
z0 = np.load(
    ROOT
    / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24/outer0/validation_features.npz",
    allow_pickle=True,
)
o0 = np.array([id2row[i] for i in z0["ids"].tolist()])
m0 = np.zeros(N, bool)
m0[o0] = True
res = {}
for name, fn in [
    ("centered", "glm9b_glm9v3_centered_oof.npy"),
    ("plain", "glm9b_glm9v3_plain_oof.npy"),
]:
    p = OUT / fn
    if not p.exists():
        print(name, "MISSING", fn)
        continue
    C = np.load(p).astype(float)
    a0 = float((C[m0].argmax(1) == y[m0]).mean())
    F1 = bool(a0 < 0.75)
    corr = float(np.corrcoef(normz(C).ravel(), baseref.ravel())[0, 1])
    F2 = bool(corr < 0.88)
    res[name] = {
        "F1_outer0": a0,
        "F1_pass": F1,
        "F2_corr": corr,
        "F2_pass": F2,
        "clean_ref": 0.4838,
        "N": int(N),
    }
    print(
        f"{name}: F1 outer0={a0:.6f} {'PASS' if F1 else 'REJECT'} | F2 corr={corr:.6f} {'PASS' if F2 else 'FAIL'}",
        flush=True,
    )
json.dump(res, open(OUT / "glm9b_f1f2_meta.json", "w"), indent=2)
print("saved glm9b_f1f2_meta.json", flush=True)
