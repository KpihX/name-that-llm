#!/usr/bin/env python3
"""58_group_centred_lexical.py - APEX sparse_group_centre applied to LEXICAL sparse views.

NEW cross never tested locally: exp54 showed prompt-group centring lifts dense embeddings
0.27 -> 0.44. The APEX SOTA applies exactly `sparse_group_centre` to its SPARSE TF-IDF views
before LinearSVC. exp46b tried group centring only on kNN/centroid (0.27) — never on a linear
classifier over the views that actually carry signal (exp40 LinearSVC = 0.480 honest).

Protocol (leak-free, reuses exp46 decontaminated cache):
  TRAIN 212038 rows (official-fit 2160 + open_pool 208939 + external 939, dedup vs holdout+matched)
  HOLDOUT 539 rows / 30 disjoint prompts — never fitted.
  Centring uses unlabeled text only: for each prompt group, subtract group mean from each row.
  LinearSVC(C=0.5, balanced) on centred sparse views; evaluate ABSOLUTE BA on centred holdout.
  Then Hungarian one-per-prompt; then blend with leak-free ensemble if available.
"""

import warnings

warnings.filterwarnings("ignore")

import json
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
d = joblib.load(OUT / "cache_46/data.joblib")
tr_texts, tr_groups, y_tr = d["train_texts"], d["train_groups"], np.asarray(d["y_train"])
ho_texts, ho_groups, y_ho = d["hold_texts"], d["hold_groups"], np.asarray(d["y_hold"])
labels = d["labels"]
print(
    f"TRAIN={len(tr_texts)} HOLDOUT={len(ho_texts)} classes={len(labels)} groups_tr={len(set(tr_groups))} groups_ho={len(set(ho_groups))}"
)

VIEWS = [
    ("char", "char_wb", False, (3, 5), 250000, 1.0),
    ("word", "word", False, (1, 3), 180000, 0.7),
    ("shape", None, False, (2, 6), 60000, 0.5),  # X/x transform
    ("function", None, False, (1, 3), 50000, 0.5),  # function/CONTENT
]
FW = set(
    "a an the and or but if while although because as so than that which who whom whose this these those it its they them their he him his she her we us our you your i me my in on at to from with for of by is are was were be been being have has had do does did can could will would may might must not no all any some each every both either neither other another such only also just very too more most".split()
)


def shape_view(t):
    import re

    return re.sub(r"[^\W\d_]+", lambda m: "X" if m[0].isupper() else "x", t)


def function_view(t):
    import re

    return " ".join(
        w.lower() if (w.lower() in FW or not w.isalnum()) else "CONTENT"
        for w in re.findall(r"\w+|[^\w\s]", t)
    )


def transform(texts, kind):
    if kind == "shape":
        return [shape_view(t) for t in texts]
    if kind == "function":
        return [function_view(t) for t in texts]
    return texts


def group_center_sparse(X, groups, lo=2, hi=20):
    """APEX sparse_group_centre: subtract each group's mean from its rows (CSR)."""
    X = csr_matrix(X, dtype=np.float64)
    _, inv, cnt = np.unique(np.asarray(groups), return_inverse=True, return_counts=True)
    keep = np.flatnonzero((cnt >= lo) & (cnt <= hi))
    if not len(keep):
        return X
    colmap = np.full(len(cnt), -1, dtype=int)
    colmap[keep] = np.arange(len(keep))
    rowsel = np.flatnonzero(colmap[inv] >= 0)
    M = csr_matrix(
        (np.ones(len(rowsel)), (rowsel, colmap[inv][rowsel])), shape=(X.shape[0], len(keep))
    )
    means = (M.T @ X) / np.maximum(np.asarray(cnt[keep], dtype=float)[:, None], 1)
    Xc = X - M @ means
    return csr_matrix(Xc)


def hungarian(P, groups):
    out = np.zeros(P.shape[0], dtype=int)
    C = -np.log(np.clip(P, 1e-12, 1.0))
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        cols = np.arange(len(labels))[: len(idx)]
        r, c = linear_sum_assignment(C[np.ix_(idx, cols)])
        for rr, cc in zip(r, c):
            out[idx[rr]] = cols[cc]
    return out


Xtr_parts, Xho_parts = [], []
for name, analyzer, lower, ngram, maxf, w in VIEWS:
    tt = transform(tr_texts, name)
    ht = transform(ho_texts, name)
    if analyzer:
        v = TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=ngram,
            max_features=maxf,
            sublinear_tf=True,
            lowercase=lower,
            min_df=2,
        )
        A = v.fit_transform(tt)
        B = v.transform(ht)
    else:
        # shape/function: word tokenization on already-transformed strings
        v = TfidfVectorizer(
            analyzer="char" if name == "shape" else "word",
            ngram_range=ngram,
            max_features=maxf,
            sublinear_tf=True,
            min_df=2,
        )
        A = v.fit_transform(tt)
        B = v.transform(ht)
    print(f"  view {name}: train={A.shape} hold={B.shape} nnz={A.nnz}")
    Xtr_parts.append(A * w)
    Xho_parts.append(B * w)

Xtr = hstack(Xtr_parts).tocsr()
Xho = hstack(Xho_parts).tocsr()
print(f"combined train={Xtr.shape} hold={Xho.shape}")

results = {}
for tag, Xa, Xb in [
    ("raw", Xtr, Xho),
    ("group_centred", group_center_sparse(Xtr, tr_groups), group_center_sparse(Xho, ho_groups)),
]:
    clf = LinearSVC(C=0.5, class_weight="balanced", max_iter=5000, dual=True).fit(Xa, y_tr)
    s = clf.decision_function(Xb)
    pred = pd = np.zeros(s.shape, dtype=int) if s.ndim > 1 else None
    if s.ndim == 1:
        pred = (s > 0).astype(int)
    else:
        pred = s.argmax(1)
    ba = balanced_accuracy_score(y_ho, pred)
    # build softmax-ish probs from decision scores for Hungarian
    if s.ndim == 1:
        S = np.column_stack([-s, s])
    else:
        S = s
    E = np.exp(S - S.max(1, keepdims=True))
    P = E / E.sum(1, keepdims=True)
    hp = hungarian(P, ho_groups)
    hba = balanced_accuracy_score(y_ho, hp)
    results[tag] = {"ba": float(ba), "hungarian_ba": float(hba)}
    print(f"  [{tag}] LinearSVC BA={ba:.6f} | Hungarian={hba:.6f}")

pens = OUT / "probs_leakfree_ensemble_holdout.npy"
if pens.exists():
    Pe = np.load(pens)
    if Pe.ndim == 3:
        Pe = Pe[0]
    if Pe.shape == (len(y_ho), len(labels)):
        for w in [0.3, 0.5]:
            Pb = (1 - w) * Pe + w * P
            hp = hungarian(Pb, ho_groups)
            hba = balanced_accuracy_score(y_ho, hp)
            results[f"blend_ens_{w}_hung"] = {"hungarian_ba": float(hba)}
            print(f"  [blend ens w={w}] Hungarian={hba:.6f}")

best = max((v.get("hungarian_ba", v.get("ba", 0)) for v in results.values()), default=0.0)
print(f"\nBEST={best:.6f} | >=0.765? {best >= 0.765} | vs honest 0.595083: {best - 0.595083:+.6f}")
meta = {
    "script": "58_group_centred_lexical.py",
    "results": results,
    "best": float(best),
    "ge_target": bool(best >= 0.765),
    "caveat": "group centring transductive on unlabeled text; faithful apex sparse_group_centre",
}
(OUT / "group_centred_lexical_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/group_centred_lexical_meta.json")
print("Experiment 58 complete.")
