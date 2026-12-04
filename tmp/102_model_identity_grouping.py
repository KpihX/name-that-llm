#!/usr/bin/env python3
"""102_model_identity_grouping.py - NEW structural grouping using PREDICTED MODEL IDENTITIES.

The competition has exactly 18 models and one passage per model per prompt. So:
  1. Predict a model label for each of the 2699 rows (argmax of the cross-fitted stack).
  2. For each model m, the ~150 rows predicted m are split into 150 prompt-clusters by
     text similarity (one per prompt).
  3. Align the 18 x 150 clusters ACROSS models by centroid similarity -> 150 prompt groups,
     each containing at most one passage per model.
This is transductive / label-free (uses predicted labels on unlabeled text only), and enforces
the exact one-per-model-per-prompt constraint that pure text clustering cannot.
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

# text similarity for centroid alignment (content tfidf + centred semantics)
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

vw = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    max_features=80000,
    sublinear_tf=True,
    min_df=2,
    stop_words=list(ENGLISH_STOP_WORDS),
)
Xw = vw.fit_transform(texts)
Xn = sp.diags(1 / np.sqrt(np.asarray(Xw.multiply(Xw).sum(1)).ravel() + 1e-9)) @ Xw
Eb = np.load(ROOT / "assets/outputs/embeds_bge-large_matched_train.npz")["E_official"].astype(float)
Ec = Eb - Eb.mean(0)
Ec = normz(Ec)
# combined row embedding for centroid matching
R = np.hstack([normz(Xn.toarray()), Ec]).astype(np.float32)

pred = Lstack.argmax(1)
results = {}
NPROMPT = 150
# per-model clustering into NPROMPT clusters, then align via Hungarian on centroids
per_model = {}
for m in range(K):
    idx = np.where(pred == m)[0]
    if len(idx) == 0:
        continue
    nc = min(NPROMPT, max(1, len(idx) // 18))
    km = KMeans(n_clusters=nc, n_init=10, random_state=42).fit(R[idx])
    per_model[m] = (idx, km.labels_, km.cluster_centers_)

# reference model with most coverage to anchor
anchor = max(per_model, key=lambda m: len(per_model[m][0]))
a_idx, a_lab, a_cen = per_model[anchor]
groups = [a_idx[a_lab == c] for c in range(a_lab.max() + 1)]
print(f"anchor model={CLASSES[anchor]}, {len(groups)} base groups")

# greedily attach each other model's clusters to base groups by centroid similarity
for m in range(K):
    if m == anchor or m not in per_model:
        continue
    idx, lab, cen = per_model[m]
    for c in range(cen.shape[0]):
        ci = np.where(lab == c)[0]
        sims = [
            np.dot(cen[c], np.mean(R[np.where(a_lab == g)[0]], axis=0)) for g in range(len(groups))
        ]
        tgt = int(np.argmax(sims))
        groups[tgt] = np.concatenate([groups[tgt], idx[ci]])
# enforce one per model: for each group, drop duplicate models (keep highest-confidence)
final = []
for gr in groups:
    seen = {}
    keep = []
    for i in gr:
        m = pred[i]
        if m not in seen:
            seen[m] = i
            keep.append(i)
        else:
            if Lstack[i, m] > Lstack[seen[m], m]:
                keep[keep.index(seen[m])] = i
                seen[m] = i
    if len(keep) >= 2:
        final.append(np.array(keep))
b = ba_mixed(Lstack, final)
results["model_identity"] = float(b)
sizes = [len(x) for x in final]
print(f"model-identity grouping: groups={len(final)} size[{min(sizes)},{max(sizes)}] BA={b:.6f}")

# fallback argmax where no group assigned
best = max(results.values())
bestk = max(results, key=lambda k: results[k])
print(f"\nBEST={bestk}={best:.6f} >=0.765? {best >= 0.765} oracle={oracle:.6f}")
meta = {
    "script": "102_model_identity_grouping.py",
    "oracle": float(oracle),
    "results": results,
    "best": float(best),
    "ge_target": bool(best >= 0.765),
    "note": "transductive grouping via predicted model identities + one-per-model-per-prompt constraint",
}
(OUT / "model_identity_grouping_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/model_identity_grouping_meta.json")
print("Experiment 102 complete.")
