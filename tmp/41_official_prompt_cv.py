#!/usr/bin/env python3
"""41_official_prompt_cv.py - Leakage-free prompt-grouped CV on OFFICIAL train only.

No external pool, no prefit artifact, no matched_clean. 150 prompts x 18 models = 2699 rows.
5 folds of 30 DISJOINT prompts. Every component is fit on the 120 training prompts only.
This is the most defensible local ceiling estimate: it is leak-free by construction.
"""

import warnings

warnings.filterwarnings("ignore")

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
SEED = 42
NCLASS = 18

train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
le = LabelEncoder().fit(train["model"])
y = le.transform(train["model"])
prompts = np.sort(train["prompt_id"].unique())
rng = np.random.default_rng(SEED)
rng.shuffle(prompts)
folds = np.array_split(prompts, 5)
print(f"official rows={len(train)} prompts={len(prompts)} classes={NCLASS}")
print(f"fold sizes={[len(f) for f in folds]}")


def shape_view(t):
    return re.sub(r"[^\W\d_]+", lambda m: "X" if m[0].isupper() else "x", t)


def function_view(t):
    fw = set(
        "a an the and or but if while although because as so than that which who whom whose this these those "
        "it its they them their he him his she her we us our you your i me my in on at to from with for of by "
        "is are was were be been being have has had do does did can could will would may might must not no "
        "all any some each every both either neither other another such only also just very too more most".split()
    )
    return " ".join(
        w.lower() if (w.lower() in fw or not w.isalnum()) else "CONTENT"
        for w in re.findall(r"\w+|[^\w\s]", t)
    )


def stylometric(texts):
    rows = []
    for t in texts:
        words = re.findall(r"\w+", t)
        sents = re.findall(r"[.!?]+", t)
        n = max(len(words), 1)
        rows.append(
            [
                len(t),
                n,
                len(sents),
                len(t) / n,
                n / max(len(sents), 1),
                sum(w[0].isupper() for w in words) / n,
                sum(w.isupper() and len(w) > 1 for w in words) / n,
                sum(len(w) for w in words) / n,
                t.count(",") / n,
                t.count(";") / n,
                t.count(":") / n,
                t.count("(") / n,
                t.count('"') / n,
                t.count("-") / n,
                len(set(w.lower() for w in words)) / n,
            ]
        )
    return np.asarray(rows, dtype=np.float64)


def fit_family(texts_tr, y_tr, texts_te, family):
    if family == "word":
        v = TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=30000
        )
        Xtr = v.fit_transform(texts_tr)
        Xte = v.transform(texts_te)
        clf = LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000, random_state=SEED)
    elif family == "char":
        v = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=50000
        )
        Xtr = v.fit_transform(texts_tr)
        Xte = v.transform(texts_te)
        clf = LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000, random_state=SEED)
    elif family == "wordchar_svc":
        vw = TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=30000
        )
        vc = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=50000
        )
        Xtr = hstack([vw.fit_transform(texts_tr), vc.fit_transform(texts_tr)]).tocsr()
        Xte = hstack([vw.transform(texts_te), vc.transform(texts_te)]).tocsr()
        clf = LinearSVC(C=0.5, class_weight="balanced", max_iter=5000, random_state=SEED)
    elif family == "styl":
        Xtr = stylometric(texts_tr)
        Xte = stylometric(texts_te)
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000, random_state=SEED)
    else:
        raise ValueError(family)
    clf.fit(Xtr, y_tr)
    if hasattr(clf, "predict_proba"):
        p = clf.predict_proba(Xte)
    else:
        s = clf.decision_function(Xte)
        p = np.exp(s - s.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
    return p


FAMILIES = ["word", "char", "wordchar_svc", "styl"]
all_ba = {f: [] for f in FAMILIES}
blend_ba = []
for k, hold_prompts in enumerate(folds):
    te_mask = train["prompt_id"].isin(hold_prompts).values
    tr_mask = ~te_mask
    txt_tr = train.loc[tr_mask, "text"].tolist()
    txt_te = train.loc[te_mask, "text"].tolist()
    ytr, yte = y[tr_mask], y[te_mask]
    ps = {}
    for f in FAMILIES:
        ps[f] = fit_family(txt_tr, ytr, txt_te, f)
        ba = balanced_accuracy_score(yte, ps[f].argmax(1))
        all_ba[f].append(ba)
    # simple equal-weight probability blend
    pblend = np.mean([ps[f] for f in FAMILIES], axis=0)
    blend_ba.append(balanced_accuracy_score(yte, pblend.argmax(1)))
    print(
        f"fold {k}: n_te={te_mask.sum()} "
        + " ".join(f"{f}={all_ba[f][-1]:.4f}" for f in FAMILIES)
        + f" blend={blend_ba[-1]:.4f}"
    )

summary = {
    f: {
        "mean": float(np.mean(all_ba[f])),
        "std": float(np.std(all_ba[f])),
        "folds": [float(x) for x in all_ba[f]],
    }
    for f in FAMILIES
}
summary["blend"] = {
    "mean": float(np.mean(blend_ba)),
    "std": float(np.std(blend_ba)),
    "folds": [float(x) for x in blend_ba],
}
best = max(summary.items(), key=lambda kv: kv[1]["mean"])
print("\n=== PROMPT-GROUPED CV SUMMARY (official only, ZERO external data) ===")
for k, v in summary.items():
    print(f"  {k:16s} BA={v['mean']:.4f} +/- {v['std']:.4f}")
print(f"BEST: {best[0]} BA={best[1]['mean']:.4f} | >=0.765? {best[1]['mean'] >= 0.765}")

meta = {
    "script": "41_official_prompt_cv.py",
    "protocol": "5-fold prompt-grouped CV on official train ONLY; zero external pool, zero prefit artifact, zero matched_clean",
    "seed": SEED,
    "n_rows": len(train),
    "n_prompts": len(prompts),
    "n_folds": 5,
    "summary": summary,
    "best_family": best[0],
    "best_ba": best[1]["mean"],
    "ge_target_0_765": bool(best[1]["mean"] >= 0.765),
    "note": "This is the strongest leakage-free LOCAL estimate. No submission. Proxy only; real LB requires scored submit.",
}
(OUT / "official_prompt_cv_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/official_prompt_cv_meta.json")
print("Experiment 41 complete.")
