#!/usr/bin/env python3
"""145 - Two decision-layer ideas never tested:
(A) Family gate: regroup 18 classes into 6 labs, logsumexp within family, so balanced
    accuracy is decided at family level then sibling level. Group-free, deployable at k=1.
(B) Nonlinear stacker: HistGradientBoosting on the 11 OOF signals (198 features),
    cross-fitted, vs the 0.6985 linear gate.
Both measured on k=2 subsampled BA with 5-fold cross-fitting.
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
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


FAM = np.array(
    [
        "anthropic"
        if c.startswith("claude")
        else "google"
        if c.startswith("gemini")
        else "zhipu"
        if c.startswith("glm")
        else "openai"
        if c.startswith("gpt")
        else "moonshot"
        if c.startswith("kimi")
        else "alibaba"
        for c in CLASSES
    ]
)
families = list(dict.fromkeys(FAM))
fid = np.array([families.index(f) for f in FAM])
F = len(families)

U = ROOT / "assets/inputs/utkarsh/ntl_lora_v3"
D = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
C24 = np.full((N, K), np.nan)
for j in range(5):
    zz = np.load(D / (f"job_{j}") / "valid_features.npz", allow_pickle=True)
    ids, Feat = zz["ids"].tolist(), zz["features"].astype(float)
    r = np.load(D / (f"job_{j}") / "readouts.npz", allow_pickle=True)
    perm = [list(r["classes"]).index(c) for c in CLASSES]
    gg = np.array([train.set_index("id").loc[i, "prompt_id"] for i in ids])
    gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
    Fc = Feat.copy()
    for ix in gr:
        Fc[ix] -= Feat[ix].mean(0)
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
L = sum(w * Z[k] for k, w in W.items())
folds = np.load(U / "folds.npy")
prompts = list(dict.fromkeys(g))
groups = [np.where(g == p)[0] for p in prompts]


def k2_ba(Ls, nseed=20):
    a = []
    for sd in range(nseed):
        rng = np.random.default_rng(sd)
        sel = []
        for idx in groups:
            sel.extend(rng.choice(idx, size=min(2, len(idx)), replace=False).tolist())
        sel = np.array(sel)
        a.append(balanced_accuracy_score(y[sel], Ls[sel].argmax(1)))
    return float(np.mean(a))


print(f"BASE linear gate k2={k2_ba(L):.4f}", flush=True)


# (A) Family gate: logsumexp within family then sibling softmax
def family_gate(Ls, tau=1.0):
    Lf = np.full_like(Ls, -np.inf)
    for fi in range(F):
        cols = np.where(fid == fi)[0]
        mx = Ls[:, cols].max(1, keepdims=True)
        lse = (mx + np.log(np.exp((Ls[:, cols] - mx) / tau).sum(1, keepdims=True)) * tau).ravel()
        # distribute family log-mass equally to siblings (LogSumExp conserved)
        Lf[:, cols] = lse[:, None] / len(cols)
    return Ls + 0.5 * Lf  # blend raw + family signal


for tau in [0.3, 0.6, 1.0, 1.5]:
    print(f"  family_gate tau={tau}: k2={k2_ba(family_gate(L, tau)):.4f}", flush=True)

# (B) Nonlinear HistGradientBoosting stacker, cross-fitted
X = np.hstack([Z[k] for k in Z])  # (N, S*K)
res = {}
for f in range(5):
    tr = np.where(folds != f)[0]
    te = np.where(folds == f)[0]
    m = HistGradientBoostingClassifier(
        max_iter=120,
        max_leaf_nodes=15,
        learning_rate=0.06,
        l2_regularization=1.0,
        random_state=42,
        early_stopping=False,
    )
    m.fit(X[tr], y[tr])
    Pte = m.predict_proba(X[te])
    logp = np.log(np.clip(Pte, 1e-12, 1))
    # align columns (HGB may miss classes)
    full = np.full((len(te), K), -20.0)
    for j, c in enumerate(m.classes_):
        full[:, c] = logp[:, j]
    res[f] = full
Lhgb = np.zeros((N, K))
for f in range(5):
    Lhgb[np.where(folds == f)[0]] = res[f]
print(
    f"HGB stacker k2={k2_ba(Lhgb):.4f} full={balanced_accuracy_score(y, Lhgb.argmax(1)):.4f}",
    flush=True,
)
# blend linear + HGB
for w in [0.2, 0.4, 0.6]:
    print(f"  blend linear+HGB w={w}: k2={k2_ba((1 - w) * L + w * normz(Lhgb)):.4f}", flush=True)
json.dump(
    {
        "base": k2_ba(L),
        "family_gate": {str(t): k2_ba(family_gate(L, t)) for t in [0.3, 0.6, 1.0, 1.5]},
        "hgb": k2_ba(Lhgb),
    },
    open(OUT / "family_gate_stack_meta.json", "w"),
    indent=2,
)
print("saved", flush=True)
