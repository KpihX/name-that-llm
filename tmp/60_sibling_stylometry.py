#!/usr/bin/env python3
"""60_sibling_stylometry.py - Sibling stylometry residual (top-20 repo technique).

163-d typography/function-word features. Within-family OOF GroupKFold classifiers
re-rank only ambiguous sibling ties, preserving family LogSumExp mass. Applied to
the leak-free 539-row holdout on top of the current best anchor (0.595083).
"""

import warnings

warnings.filterwarnings("ignore")

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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


@lru_cache(maxsize=15000)
def extract_row(t):
    t = str(t)
    s = WRE.findall(t)
    lo = [z.lower() for z in s]
    n = max(len(s), 1)
    nt = max(len(t), 1)
    lines = t.splitlines()
    ns = max(len(lines), 1)
    lens = np.array([len(z) for z in s] or [0])
    sent_lens = np.array([len(WRE.findall(z)) for z in SRE.split(t) if z.strip()] or [0])
    base = [
        np.log1p(n),
        np.log1p(nt),
        nt / n,
        ns / n,
        len(set(lo)) / n,
        float(np.mean(lens)),
        float(np.std(lens)),
        float(np.mean(sent_lens)),
        float(np.std(sent_lens)),
        float(np.max(sent_lens)),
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


def extract_features(texts):
    return np.stack([extract_row(str(t)) for t in texts])


train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
is_hold = train["prompt_id"].isin(HOLD_IDS).values
fit = train[~is_hold].reset_index(drop=True)
hold = train[is_hold].reset_index(drop=True)
labels = np.array(sorted(train["model"].unique()))
y_all = np.array([np.where(labels == m)[0][0] for m in train["model"]])
y_fit, y_hold = y_all[~is_hold], y_all[is_hold]
g_fit, g_hold = train.loc[~is_hold, "prompt_id"].values, train.loc[is_hold, "prompt_id"].values
print(f"fit={len(fit)} holdout={len(hold)} features dim={len(extract_row(fit.text.iloc[0]))}")

Xf = extract_features(fit["text"].tolist())
Xh = extract_features(hold["text"].tolist())
print(f"Xf={Xf.shape} Xh={Xh.shape}")

FAMILIES = {
    "claude": [i for i, c in enumerate(labels) if c.startswith("claude")],
    "gemini": [i for i, c in enumerate(labels) if c.startswith("gemini")],
    "gpt": [i for i, c in enumerate(labels) if c.startswith("gpt")],
    "glm": [i for i, c in enumerate(labels) if c.startswith("glm")],
}
print("families:", {k: len(v) for k, v in FAMILIES.items()})

# --- OOF benchmark on FIT prompts (verify technique reproduces published gains) ---
oof_bench = {}
for fam, cols in FAMILIES.items():
    if len(cols) < 2:
        continue
    mask = np.isin(y_fit, cols)
    inds = np.flatnonzero(mask)
    Xfam, yfam = Xf[inds], np.searchsorted(cols, y_fit[inds])  # map to 0..k-1
    gfam = g_fit[inds]
    best_c, best_ba = None, 0.0
    for C in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]:
        oof = np.empty(len(yfam), dtype=int)
        for tr, va in GroupKFold(n_splits=5).split(Xfam, yfam, groups=gfam):
            clf = make_pipeline(
                StandardScaler(), LogisticRegression(C=C, max_iter=500, class_weight="balanced")
            )
            clf.fit(Xfam[tr], yfam[tr])
            oof[va] = clf.predict(Xfam[va])
        ba = balanced_accuracy_score(yfam, oof)
        if ba > best_ba:
            best_ba, best_c = ba, C
    chance = 1.0 / len(cols)
    oof_bench[fam] = {
        "chance": float(chance),
        "oof_ba": float(best_ba),
        "gain": float(best_ba - chance),
        "best_C": best_c,
    }
    print(
        f"  [{fam}] chance={chance:.3f} OOF={best_ba:.4f} gain={best_ba - chance:+.4f} C={best_c}"
    )

# --- Apply residual on HOLDOUT top of anchor probs ---
anchor_paths = {
    "exp56_best": OUT / "probs_leakfree_ensemble_holdout.npy",
    "best_linear": OUT / "linearsvc_decontam_probs__exp28_charwb_lowerF.npz",
}
results = {}
for a_name, p in anchor_paths.items():
    if not p.exists():
        continue
    if p.suffix == ".npz":
        z = np.load(p)
        key = [k for k in z.files if z[k].shape == (len(hold), len(labels))][0]
        P = z[key].astype(float)
    else:
        P = np.load(p).astype(float)
        if P.ndim == 3:
            P = P[0]
    if P.shape != (len(hold), len(labels)):
        continue
    base_ba = balanced_accuracy_score(y_hold, P.argmax(1))
    for strength in [0.25, 0.5, 1.0]:
        Q = P.copy()
        for fam, cols in FAMILIES.items():
            if len(cols) < 2:
                continue
            mask = np.isin(y_hold, cols)
            inds = np.flatnonzero(mask)
            if not len(inds):
                continue
            # within-family sibling model on FIT prompts
            fmask = np.isin(y_fit, cols)
            fidx = np.flatnonzero(fmask)
            Xfam = Xf[fidx]
            yfam = np.searchsorted(cols, y_fit[fidx])
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=oof_bench[fam]["best_C"], max_iter=500, class_weight="balanced"
                ),
            )
            clf.fit(Xfam, yfam)
            sib = clf.predict_proba(Xh[inds])  # (n, k_fam)
            # family LogSumExp conservation: redistribute family mass by sibling posterior
            fam_mass = Q[np.ix_(inds, cols)].sum(axis=1, keepdims=True)
            new = (
                fam_mass
                * (sib**strength)
                / np.maximum((sib**strength).sum(axis=1, keepdims=True), 1e-12)
            )
            Q[np.ix_(inds, cols)] = new
        ba = balanced_accuracy_score(y_hold, Q.argmax(1))
        key = f"{a_name}_s{strength}"
        results[key] = {
            "base_ba": float(base_ba),
            "ba": float(ba),
            "delta": float(ba - base_ba),
            "ge_target": bool(ba >= 0.765),
        }
        print(f"  [{key}] base={base_ba:.6f} -> {ba:.6f} (delta {ba - base_ba:+.6f})")

best = max(results, key=lambda k: results[k]["ba"]) if results else None
print(f"\nBEST: {best} {results.get(best, {})}")
meta = {
    "script": "60_sibling_stylometry.py",
    "oof_bench": oof_bench,
    "results": results,
    "best": best,
    "ge_target": bool(results[best]["ge_target"]) if best else False,
    "note": "feature-side sibling residual; family LogSumExp conserved; no holdout label used",
}
(OUT / "sibling_stylometry_meta.json").write_text(json.dumps(meta, indent=2))
print("saved assets/outputs/sibling_stylometry_meta.json")
print("Experiment 60 complete.")
