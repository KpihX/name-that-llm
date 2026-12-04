#!/usr/bin/env python3
"""61_typography_global.py - Global 163-d typography/function-word classifier on decontaminated pool.

The top-20 repo says FEATURE-SIDE invariants (typography markers + function words) transfer
to LB, unlike structural Hungarian constraints. exp60 tested typography only WITHIN families
(failed on holdout). This tests it GLOBALLY across all 18 classes, trained on the 212k
decontaminated pool (cache_46), evaluated on the 539 leak-free holdout.
"""

import warnings

warnings.filterwarnings("ignore")

import json
import re
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
d = joblib.load(OUT / "cache_46/data.joblib")
tr_texts, y_tr = d["train_texts"], np.asarray(d["y_train"])
ho_texts, y_ho = d["hold_texts"], np.asarray(d["y_hold"])
print(f"train={len(tr_texts)} holdout={len(ho_texts)} classes={len(set(y_tr))}")

MARKERS = [
    ",",
    ".",
    ";",
    ":",
    "!",
    "?",
    "\u2014",
    "\u2013",
    "-",
    "\u2019",
    "\u2018",
    "\u201c",
    "\u201d",
    '"',
    "'",
    "(",
    ")",
    "[",
    "]",
    "{",
    "}",
    "*",
    "`",
    "\u2022",
    "\u2026",
    "/",
    "\\",
    "\n",
    "\n\n",
    "\n- ",
    "\n* ",
    "\n1. ",
    "\n2. ",
    "## ",
    "### ",
    "```",
    "**",
    "> ",
    "\t",
    " = ",
    " e.g.",
    " i.e.",
    "However,",
    "Overall,",
    "In conclusion",
    "Therefore,",
    "Moreover,",
    "First,",
    "Finally,",
    " - ",
    ": ",
    " ; ",
    "  ",
    "|",
    "---",
    "http",
    "def ",
    "class ",
    "import ",
    "return ",
    "console.log",
]
WORDS = [
    "the",
    "and",
    "but",
    "that",
    "which",
    "with",
    "into",
    "from",
    "for",
    "you",
    "your",
    "our",
    "we",
    "I",
    "it",
    "its",
    "they",
    "their",
    "there",
    "this",
    "these",
    "those",
    "however",
    "therefore",
    "moreover",
    "although",
    "because",
    "perhaps",
    "might",
    "would",
    "could",
    "should",
    "like",
    "such",
    "just",
    "very",
    "also",
    "not",
    "if",
    "or",
    "as",
    "so",
    "by",
    "of",
    "to",
    "in",
    "on",
    "at",
    "is",
    "are",
    "be",
    "was",
    "were",
    "have",
    "has",
    "had",
    "may",
    "must",
    "all",
    "any",
    "each",
    "every",
    "many",
    "some",
    "more",
    "most",
    "only",
    "even",
    "still",
    "then",
    "when",
    "where",
    "why",
    "how",
    "what",
    "who",
    "furthermore",
    "additionally",
    "specifically",
    "consequently",
    "essentially",
    "ultimately",
    "namely",
]
WRE = re.compile(r"[A-Za-z]+(?:['\u2019][A-Za-z]+)?")
SRE = re.compile(r"(?<=[.?!])\s+")


@lru_cache(maxsize=30000)
def extract_row(t):
    t = str(t)
    s = WRE.findall(t)
    lo = [z.lower() for z in s]
    n = max(len(s), 1)
    nt = max(len(t), 1)
    lines = t.splitlines()
    ns = max(len(lines), 1)
    lens = np.array([len(z) for z in s] or [0])
    sl = np.array([len(WRE.findall(z)) for z in SRE.split(t) if z.strip()] or [0])
    base = [
        np.log1p(n),
        np.log1p(nt),
        nt / n,
        ns / n,
        len(set(lo)) / n,
        float(np.mean(lens)),
        float(np.std(lens)),
        float(np.mean(sl)),
        float(np.std(sl)),
        float(np.max(sl)),
        float(np.mean(lens >= 8)),
        float(np.mean(lens <= 3)),
        sum(c.isupper() for c in t) / nt,
        sum(c.isdigit() for c in t) / nt,
        sum(ord(c) > 127 for c in t) / nt,
        sum(c.isspace() for c in t) / nt,
        sum(c == "\n" for c in t) / nt,
        sum(len(l.strip()) == 0 for l in lines) / ns,
        float(np.mean([len(l) for l in lines] or [0])),
    ]
    base += [min(t.count(m) / n, 3) for m in MARKERS]
    cnt = {}
    for w in lo:
        cnt[w] = cnt.get(w, 0) + 1
    base += [cnt.get(w, 0) / n for w in WORDS]
    return np.array(base, dtype=np.float32)


def feats(texts):
    return np.stack([extract_row(t) for t in texts])


Xf = feats(tr_texts)
Xh = feats(ho_texts)
print(f"Xf={Xf.shape} Xh={Xh.shape}")

results = {}
for C in [0.1, 1.0, 10.0]:
    clf = make_pipeline(
        StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=1000)
    )
    clf.fit(Xf, y_tr)
    ba = balanced_accuracy_score(y_ho, clf.predict(Xh))
    results[f"lr_C{C}"] = float(ba)
    print(f"  [lr C={C}] holdout BA={ba:.6f}")

# blend with the leak-free ensemble probs
pens = OUT / "probs_leakfree_ensemble_holdout.npy"
if pens.exists():
    Pe = np.load(pens)
    if Pe.ndim == 3:
        Pe = Pe[0]
    clf = make_pipeline(
        StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)
    )
    clf.fit(Xf, y_tr)
    Pt = clf.predict_proba(Xh)
    for w in [0.2, 0.3, 0.5]:
        Pb = (1 - w) * Pe + w * Pt
        ba = balanced_accuracy_score(y_ho, Pb.argmax(1))
        results[f"blend_ens_typo_w{w}"] = float(ba)
        print(f"  [blend ens+typo w={w}] holdout BA={ba:.6f}")

best = max(results.values())
print(f"\nBEST={best:.6f} | >=0.765? {best >= 0.765} | vs 0.595083: {best - 0.595083:+.6f}")
meta = {
    "script": "61_typography_global.py",
    "results": results,
    "best": float(best),
    "ge_target": bool(best >= 0.765),
}
(OUT / "typography_global_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/typography_global_meta.json")
print("Experiment 61 complete.")
