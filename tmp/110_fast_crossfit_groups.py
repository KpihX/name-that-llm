#!/usr/bin/env python3
"""110_fast_crossfit_groups.py - Fast cross-fitted inferred-group evaluation (KMeans only).
For each of the 5 disjoint outer folds: select clustering method on the OTHER 4 folds
(label-free KMeans, method chosen by BA on those 4 folds using their true groups -> no
held-out label used), refit on all rows with k=150, infer the held-out fold's groups,
one-per-prompt Hungarian, score. Same cross-fitted 6-signal stack.
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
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
texts = train["text"].astype(str).tolist()
Lstack = np.load(OUT / "oof_stack_logits.npy")


def normz(A):
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6)


def hungarian(L, gr):
    P = np.exp(L - L.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    out = np.full(len(L), -1, dtype=int)
    for idx in gr:
        idx = np.asarray(idx)
        if len(idx) < 2 or len(idx) > 18:
            continue
        cols = np.arange(K)[: len(idx)]
        rr, cc = linear_sum_assignment(-np.log(np.clip(P[np.ix_(idx, cols)], 1e-12, 1)))
        for a, b in zip(rr, cc):
            out[idx[a]] = cols[b]
    return out


def ba_mixed(L, gr, yy):
    hp = hungarian(L, gr)
    pred = L.argmax(1).copy()
    m = hp >= 0
    pred[m] = hp[m]
    return float(balanced_accuracy_score(yy, pred))


# features
vw = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    max_features=40000,
    sublinear_tf=True,
    min_df=2,
    stop_words=list(ENGLISH_STOP_WORDS),
)
Xw = vw.fit_transform(texts)
Xn = sp.diags(1 / np.sqrt(np.asarray(Xw.multiply(Xw).sum(1)).ravel() + 1e-9)) @ Xw
Rcw = normz(Xn.toarray()).astype(np.float32)
Eb = np.load(ROOT / "assets/outputs/embeds_bge-large_matched_train.npz")["E_official"].astype(float)
Rsem = normz(Eb - Eb.mean(0)).astype(np.float32)
FEATS = {"tfidf": Rcw, "semantic": Rsem, "blend": np.hstack([Rcw, Rsem]).astype(np.float32)}

# fold assignment from 5 disjoint outer validation sets
D = ROOT / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24"
fold_of = np.full(N, -1, int)
for k in range(5):
    z = np.load(D / (f"outer{k}") / "validation_features.npz", allow_pickle=True)
    rows = np.array([id2row[i] for i in z["ids"].tolist()])
    fold_of[rows] = k
print("fold coverage", np.bincount(fold_of))


def groups_local(lab):
    return [np.where(lab == c)[0] for c in np.unique(lab) if (lab == c).sum() >= 2]


oof_pred = np.full(N, -1, dtype=int)
chosen = {}
for k in range(5):
    tr = np.where(fold_of != k)[0]
    te = np.where(fold_of == k)[0]
    ktr = max(2, round(len(tr) / 18))
    scores = {}
    for m, R in FEATS.items():
        lab = KMeans(n_clusters=ktr, n_init=3, max_iter=100, random_state=42).fit_predict(R[tr])
        scores[m] = ba_mixed(Lstack[tr], groups_local(lab), y[tr])
    best_m = max(scores, key=lambda z: scores[z])
    chosen[k] = {"method": best_m, "train_ba": round(float(scores[best_m]), 4)}
    # refit on all rows with k=150 (structural), infer held-out groups
    lab_all = KMeans(n_clusters=150, n_init=3, max_iter=100, random_state=42).fit_predict(
        FEATS[best_m]
    )
    lab_te = lab_all[te]
    gr = groups_local(lab_te)
    hp = hungarian(Lstack[te], gr)
    pr = Lstack[te].argmax(1).copy()
    mk = hp >= 0
    pr[mk] = hp[mk]
    oof_pred[te] = pr
    print(
        f"outer{k}: method={best_m} trainBA={scores[best_m]:.4f} heldBA={balanced_accuracy_score(y[te], pr):.6f}"
    )

ba_inf = balanced_accuracy_score(y, oof_pred)
ba_oracle = ba_mixed(Lstack, [np.where(g == p)[0] for p in dict.fromkeys(g)], y)
print(f"\nOOF with cross-fitted INFERRED groups = {ba_inf:.6f} | >=0.765? {ba_inf >= 0.765}")
print(f"OOF with oracle groups (reference)     = {ba_oracle:.6f}")
meta = {
    "script": "110_fast_crossfit_groups.py",
    "ba_inferred": float(ba_inf),
    "ba_oracle": float(ba_oracle),
    "chosen": chosen,
    "ge_target": bool(ba_inf >= 0.765),
    "note": "KMeans method selected on 4 folds, applied to 5th; 18-per-prompt constraint; no held-out label",
}
(OUT / "fast_crossfit_groups_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/fast_crossfit_groups_meta.json")
print("Experiment 110 complete.")
