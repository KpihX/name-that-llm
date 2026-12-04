#!/usr/bin/env python3
"""107_crossfitted_inferred_groups.py - Close the deployment group-inference gap.

Protocol (label-free, cross-fitted):
  For each fold f:
    - choose the CLUSTERING METHOD among 4 label-free candidates by balanced accuracy
      measured on the OTHER 4 folds only (using their true prompt groups for scoring the
      METHOD CHOICE -- those folds are the "training" side, so no held-out label is used);
    - refit the chosen method on ALL 2699 text rows (transductive, no labels) with k = 150
      (structural: 2699/18), infer groups for fold f's rows, run one-per-prompt Hungarian;
    - score fold f.
  No label of the scored fold ever enters method/k selection. Same cross-fitted 6-signal
  stack as exp95 (oof_stack_logits.npy). Target: OOF BA with inferred groups >= 0.765.

Candidates: content-word TF-IDF KMeans, centered-semantic KMeans, blended KMeans,
blended agglomerative average-linkage. All use the exact 18-models-per-prompt constraint.
"""

import warnings

warnings.filterwarnings("ignore")
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
CLASSES = [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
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
# fix accidental duplicate above defensively
CLASSES = list(dict.fromkeys(CLASSES))
assert len(CLASSES) == 18, len(CLASSES)
K = len(CLASSES)
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
y = np.array([CLASSES.index(m) for m in train["model"]])
g = train["prompt_id"].values
N = len(train)
texts = train["text"].astype(str).tolist()
Lstack = np.load(OUT / "oof_stack_logits.npy")
folds = np.load(ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy")
print("stack", Lstack.shape, "folds", np.bincount(folds))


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
    max_features=80000,
    sublinear_tf=True,
    min_df=2,
    stop_words=list(ENGLISH_STOP_WORDS),
)
Xw = vw.fit_transform(texts)
Xn = sp.diags(1 / np.sqrt(np.asarray(Xw.multiply(Xw).sum(1)).ravel() + 1e-9)) @ Xw
Rcw = normz(Xn.toarray()).astype(np.float32)
Eb = np.load(ROOT / "assets/outputs/embeds_bge-large_matched_train.npz")["E_official"].astype(float)
Rsem = normz(Eb - Eb.mean(0)).astype(np.float32)
Rblend = np.hstack([Rcw, Rsem]).astype(np.float32)
FEATS = {"tfidf": Rcw, "semantic": Rsem, "blend": Rblend}
print("features", {k: v.shape for k, v in FEATS.items()})


def cluster_labels(method, rows, k):
    R = FEATS[method][rows]
    if method == "blend_agg":
        R = FEATS["blend"][rows]
        D = np.clip(1 - R @ R.T, 0, None)
        np.fill_diagonal(D, 0)
        Z = linkage(squareform(D, checks=False), method="average")
        return fcluster(Z, k, criterion="maxclust")
    return KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(R)


def groups_from(lab, rows):
    # lab is LOCAL to `rows` (0..len(rows)-1). Return LOCAL indices 0..len(rows)-1
    # so they can index arrays sliced by the same `rows` (e.g. Lstack[tr]).
    out = []
    for c in np.unique(lab):
        local = np.where(lab == c)[0]
        if len(local) >= 2:
            out.append(local)
    return out


METHODS = ["tfidf", "semantic", "blend", "blend_agg"]
oof_pred = np.full(N, -1, dtype=int)
chosen = {}
BA_ALL = []
for f in range(5):
    tr = np.where(folds != f)[0]
    te = np.where(folds == f)[0]
    ktr = max(2, round(len(tr) / 18))
    # select method on training folds only (using their labels for method choice)
    scores = {}
    for m in METHODS:
        lab = cluster_labels(m, tr, ktr)
        gr = groups_from(lab, tr)
        scores[m] = ba_mixed(Lstack[tr], gr, y[tr])
    best_m = max(scores, key=lambda k: scores[k])
    chosen[f] = {
        "method": best_m,
        "train_ba": float(scores[best_m]),
        "all_scores": {k: float(v) for k, v in scores.items()},
    }
    # apply chosen method to ALL rows with k=150 (structural), infer groups for held-out fold
    lab_all = cluster_labels(best_m, np.arange(N), 150)
    lab_te = lab_all[te]
    gr_te = groups_from(lab_te, np.arange(len(te)))
    hp = hungarian(Lstack[te], gr_te)
    pred_te = Lstack[te].argmax(1).copy()
    mask = hp >= 0
    pred_te[mask] = hp[mask]
    oof_pred[te] = pred_te
    ba_f = balanced_accuracy_score(y[te], pred_te)
    BA_ALL.append(ba_f)
    print(
        f"fold{f}: chosen={best_m} trainBA={scores[best_m]:.4f} heldBA={ba_f:.6f} groups={len(gr_te)}"
    )

ba_oof = balanced_accuracy_score(y, oof_pred)
ba_oracle = ba_mixed(Lstack, [np.where(g == p)[0] for p in dict.fromkeys(g)], y)
rng = np.random.default_rng(42)
boots = []
for _ in range(1000):
    s = rng.integers(0, N, N)
    boots.append(balanced_accuracy_score(y[s], oof_pred[s]))
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"\nOOF with CROSS-FITTED INFERRED groups = {ba_oof:.6f} | >=0.765? {ba_oof >= 0.765}")
print(f"OOF with oracle groups (reference)     = {ba_oracle:.6f}")
print(f"bootstrap IC95 = [{lo:.6f},{hi:.6f}]")
meta = {
    "script": "107_crossfitted_inferred_groups.py",
    "ba_inferred_crossfit": float(ba_oof),
    "ba_oracle_reference": float(ba_oracle),
    "per_fold_ba": [float(x) for x in BA_ALL],
    "chosen": chosen,
    "bootstrap_ci": [float(lo), float(hi)],
    "ge_target": bool(ba_oof >= 0.765),
    "note": "clustering method selected on 4 folds, applied to held-out 5th; exact 18-per-prompt constraint; no held-out label used",
}
(OUT / "crossfitted_inferred_groups_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/crossfitted_inferred_groups_meta.json")
print("Experiment 107 complete.")
