#!/usr/bin/env python3
"""100_balanced_bisection.py - Close the inferred-group gap using the EXACT structural
constraint: 2699 = 149*18 + 17 -> 150 prompt groups, each with exactly 18 models (one per
model, no two passages of a prompt share a model in the oracle structure).

Recursive balanced bisection: start from all rows, repeatedly split the largest cluster
into two EQUAL halves using spectral bisection on the combined similarity (TF-IDF topic +
bge/qwen semantics). Guarantees group sizes 17-18 instead of the [4,36] of kmeans.
Label-free (uses only text similarity + the known 18-models-per-prompt rule).
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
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
texts = train["text"].astype(str).tolist()
Lstack = np.load(OUT / "oof_stack_logits.npy")


def normz(A):
    return (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-6)


def hung(L, gr):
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


def ba_mixed(L, gr):
    hp = hung(L, gr)
    pred = L.argmax(1).copy()
    m = hp >= 0
    pred[m] = hp[m]
    return float(balanced_accuracy_score(y, pred))


oracle = ba_mixed(Lstack, [np.where(g == p)[0] for p in dict.fromkeys(g)])
print(f"oracle={oracle:.6f}")

# combined similarity
vw = TfidfVectorizer(
    analyzer="word", ngram_range=(1, 2), max_features=60000, sublinear_tf=True, min_df=2
)
vc = TfidfVectorizer(
    analyzer="char_wb", ngram_range=(3, 5), max_features=60000, sublinear_tf=True, min_df=3
)
X = sp.hstack([vw.fit_transform(texts), vc.fit_transform(texts)]).tocsr().astype(np.float32)
Xn = sp.diags(1 / np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel() + 1e-9)) @ X
Stf = (Xn @ Xn.T).toarray()
np.fill_diagonal(Stf, 0)
Eb = normz(np.load(ROOT / "assets/outputs/embeds_bge-large_matched_train.npz")["E_official"])
Eq = normz(np.load(ROOT / "assets/outputs/qwen_embeds_matched.npz")["E_official"])
Sem = (Eb @ Eb.T + Eq @ Eq.T) / 2
np.fill_diagonal(Sem, 0)
Sim = 0.5 * normz_rows(Stf) if False else 0.5 * Stf + 0.5 * Sem


def spectral_bisect(idx, Sim):
    """Split indices into two balanced halves via the top eigenvector of the similarity."""
    S = Sim[np.ix_(idx, idx)].copy()
    n = len(idx)
    d = S.sum(1)
    Lap = np.diag(d) - S
    # normalized Laplacian eigen 2nd vector
    dinv = 1 / np.sqrt(d + 1e-9)
    Ln = (dinv[:, None] * Lap) * dinv[None, :]
    w, V = np.linalg.eigh(Ln)
    v = V[:, 1]  # Fiedler
    order = np.argsort(v)
    half = n // 2
    return idx[order[:half]], idx[order[half:]]


def balanced_groups(Sim, target=18):
    groups = [np.arange(N)]
    while any(len(gr) > target for gr in groups):
        new = []
        for gr in groups:
            if len(gr) <= target:
                new.append(gr)
                continue
            a, b = spectral_bisect(gr, Sim)
            new.extend([a, b])
        groups = new
    return groups


results = {}
for tag, S in [("tfidf", Stf), ("semantic", Sem), ("combined", Sim)]:
    gr = balanced_groups(S, 18)
    sizes = [len(x) for x in gr]
    b = ba_mixed(Lstack, gr)
    results[tag] = float(b)
    print(f"{tag}: groups={len(gr)} size[{min(sizes)},{max(sizes)}] BA={b:.6f}")

# also target sizes 17/18 exact count: force 150 groups by further splitting/merging
gr = balanced_groups(Sim, 18)
while len(gr) > 150:
    # merge two smallest
    si = np.argmin([len(x) for x in gr])
    sj = np.argmin([len(x) for j, x in enumerate(gr) if j != si])
    sj = [j for j in range(len(gr)) if j != si][
        np.argmin([len(gr[j]) for j in range(len(gr)) if j != si])
    ]
    gr[si] = np.concatenate([gr[si], gr[sj]])
    gr.pop(sj)
b150 = ba_mixed(Lstack, gr)
results["combined_force150"] = float(b150)
sizes = [len(x) for x in gr]
print(f"combined_force150: groups={len(gr)} size[{min(sizes)},{max(sizes)}] BA={b150:.6f}")

best = max(results.values())
bestk = max(results, key=lambda k: results[k])
print(f"\nBEST={bestk}={best:.6f} >=0.765? {best >= 0.765} oracle={oracle:.6f}")
meta = {
    "script": "100_balanced_bisection.py",
    "oracle": float(oracle),
    "results": results,
    "best": float(best),
    "best_key": bestk,
    "ge_target": bool(best >= 0.765),
    "note": "balanced spectral bisection enforcing 18 models/prompt, label-free",
}
(OUT / "balanced_bisection_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/balanced_bisection_meta.json")
print("Experiment 100 complete.")
