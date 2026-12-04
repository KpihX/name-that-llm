#!/usr/bin/env python3
"""59_official_group_centred.py - APEX sparse_group_centre on the OFFICIAL factorial subset.

exp58 died OOM centring 212k pool rows (47k groups -> 20 GB). This version centres only
the 2160 official-fit rows (120 prompt groups, EXACTLY one passage per model = the apex
shared-prompt structure) + the 539 holdout rows (30 groups). Cheap (<2 GB), faithful to
`sparse_group_centre`, and never tested: exp40 used official+pool UNcentred, exp41 official
UNcentred (0.297), exp54 centred DENSE embeddings (0.443). This is centred SPARSE lexical
views on the clean official factorial — the apex's actual design.
"""

import warnings

warnings.filterwarnings("ignore")

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
HOLD_IDS = [
    "p000",
    "p002",
    "p003",
    "p004",
    "p020",
    "p024",
    "p025",
    "p027",
    "p033",
    "p037",
    "p070",
    "p078",
    "p079",
    "p081",
    "p082",
    "p085",
    "p087",
    "p090",
    "p091",
    "p105",
    "p111",
    "p120",
    "p123",
    "p124",
    "p125",
    "p126",
    "p129",
    "p130",
    "p134",
    "p143",
]

train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
is_hold = train["prompt_id"].isin(HOLD_IDS).values
fit = train[~is_hold].reset_index(drop=True)  # 2160
hold = train[is_hold].reset_index(drop=True)  # 539
labels = np.array(sorted(train["model"].unique()))
cidx = {c: i for i, c in enumerate(labels)}
yfit = np.array([cidx[c] for c in fit["model"]])
yhold = np.array([cidx[c] for c in hold["model"]])
gfit = fit["prompt_id"].values
ghold = hold["prompt_id"].values
print(
    f"fit={len(fit)} ({len(set(gfit))} prompts) holdout={len(hold)} ({len(set(ghold))} prompts) classes={len(labels)}"
)


def group_center_sparse(X, groups):
    """APEX sparse_group_centre: subtract group mean from each row (same prompt)."""
    X = csr_matrix(X, dtype=np.float64)
    _, inv, cnt = np.unique(np.asarray(groups), return_inverse=True, return_counts=True)
    keep = np.flatnonzero(cnt >= 2)
    colmap = np.full(len(cnt), -1, dtype=int)
    colmap[keep] = np.arange(len(keep))
    rowsel = np.flatnonzero(colmap[inv] >= 0)
    M = csr_matrix(
        (np.ones(len(rowsel)), (rowsel, colmap[inv][rowsel])), shape=(X.shape[0], len(keep))
    )
    means = (M.T @ X) / np.asarray(cnt[keep], dtype=float)[:, None]
    return csr_matrix(X - M @ means)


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


def build_views(fit_texts, hold_texts):
    parts_f, parts_h = [], []
    specs = [
        ("char", "char_wb", (3, 5), 250000, 1.0),
        ("word", "word", (1, 3), 180000, 0.7),
        ("shape", "char", (2, 6), 60000, 0.5),
        ("function", "word", (1, 3), 50000, 0.5),
    ]
    import re

    FUNC = set(
        "a an the and or but if while although because as so than that which who whom whose this these those it its they them their he him his she her we us our you your i me my in on at to from with for of by is are was were be been being have has had do does did can could will would may might must not no all any some each every both either neither other another such only also just very too more most".split()
    )

    def sh(t):
        return [re.sub(r"[^\W\d_]+", lambda m: "X" if m[0].isupper() else "x", s) for s in t]

    def fn(t):
        return [
            " ".join(
                w.lower() if (w.lower() in FUNC or not w.isalnum()) else "CONTENT"
                for w in re.findall(r"\w+|[^\w\s]", s)
            )
            for s in t
        ]

    for name, analyzer, ngram, maxf, w in specs:
        ft = (
            sh(fit_texts)
            if name == "shape"
            else (fn(fit_texts) if name == "function" else fit_texts)
        )
        ht = (
            sh(hold_texts)
            if name == "shape"
            else (fn(hold_texts) if name == "function" else hold_texts)
        )
        v = TfidfVectorizer(
            analyzer=analyzer, ngram_range=ngram, max_features=maxf, sublinear_tf=True, min_df=2
        )
        A = v.fit_transform(ft)
        B = v.transform(ht)
        parts_f.append(A * w)
        parts_h.append(B * w)
        print(f"  {name}: {A.shape} nnz={A.nnz}")
    return hstack(parts_f).tocsr(), hstack(parts_h).tocsr()


Xf, Xh = build_views(fit["text"].tolist(), hold["text"].tolist())
results = {}
for tag, use_centre in [("raw", False), ("group_centred", True)]:
    A = group_center_sparse(Xf, gfit) if use_centre else Xf
    B = group_center_sparse(Xh, ghold) if use_centre else Xh
    for cname, clf in [
        ("lsvc_C0.5", LinearSVC(C=0.5, class_weight="balanced", max_iter=5000, dual=True)),
        ("lr_C1", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)),
    ]:
        clf.fit(A, yfit)
        s = clf.decision_function(B)
        if s.ndim == 1:
            P = (
                np.column_stack([-s, s])[:, : len(labels)]
                if len(labels) == 2
                else np.tile(s[:, None], (1, len(labels)))
            )
            pred = (s > 0).astype(int)
        else:
            pred = s.argmax(1)
            E = np.exp(s - s.max(1, keepdims=True))
            P = E / E.sum(1, keepdims=True)
        ba = balanced_accuracy_score(yhold, pred)
        hba = (
            balanced_accuracy_score(
                yhold,
                hungarian(
                    P
                    if s.ndim > 1
                    else np.column_stack(
                        [
                            1 - 1 / (1 + np.exp(np.clip(s, -50, 50))),
                            1 / (1 + np.exp(np.clip(s, -50, 50))),
                        ]
                    )[:, : len(labels)],
                    ghold,
                ),
            )
            if s.ndim == 1
            else balanced_accuracy_score(yhold, hungarian(P, ghold))
        )
        results[f"{tag}/{cname}"] = {"ba": float(ba), "hungarian": float(hba)}
        print(f"  [{tag}/{cname}] BA={ba:.6f} Hungarian={hba:.6f}")

best = max(v["hungarian"] for v in results.values())
print(
    f"\nBEST Hungarian={best:.6f} | >=0.765? {best >= 0.765} | vs 0.595083: {best - 0.595083:+.6f}"
)
meta = {
    "script": "59_official_group_centred.py",
    "results": results,
    "best": float(best),
    "ge_target": bool(best >= 0.765),
    "note": "group centring on official factorial 2160 rows (120 prompts, 18 models each) - memory-safe版 of exp58",
}
(OUT / "official_group_centred_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/official_group_centred_meta.json")
print("Experiment 59 complete.")
