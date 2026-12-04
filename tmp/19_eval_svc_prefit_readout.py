#!/usr/bin/env python3
"""19_eval_svc_prefit_readout.py - Evaluate svc_prefit readout (4-view) on matched-clean."""

import warnings

warnings.filterwarnings("ignore")

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
prefit_dir = ROOT / "assets/inputs/svc_prefit"
matched_path = ROOT / "assets/inputs/matched_clean/nlm_matched_clean.parquet"
out_dir = ROOT / "assets/outputs"

# --- transforms (based on apex/SOTA conventions) ---
FUNCTION_WORDS = frozenset(
    "a an the and or but if while although because as so than that which who whom whose "
    "this these those it its they them their theirs he him his she her hers we us our ours "
    "you your yours i me my mine in on at to from with without for of by over under between "
    "through into about is are was were be been being have has had do does did can could will "
    "would shall should may might must not no nor all any some each every both either neither "
    "other another such only also just very too more most less least here there when where "
    "why how what whether then now still yet even much many few little".split()
)


def shape_view(text):
    return re.sub(r"[^\W\d_]+", lambda m: "X" if m[0].isupper() else "x", text)


def function_view(text):
    return " ".join(
        t.lower() if (t.lower() in FUNCTION_WORDS or not t.isalnum()) else "CONTENT"
        for t in re.findall(r"\w+|[^\w\s]", text)
    )


# --- load prefit ---
meta = json.load(open(prefit_dir / "metadata.json"))
z = np.load(prefit_dir / "readout.npz", allow_pickle=True)
coef = z["coef"]  # (18, 540000)
intercept = z["intercept"]  # (18,)
classes = meta["labels"]  # class order for coef rows
print(f"coef {coef.shape} intercept {intercept.shape} classes {len(classes)}")

# load vocabs/idf
vocabs = {}
idfs = {}
for name in ["char", "word", "shape", "small"]:
    vocabs[name] = json.load(open(prefit_dir / f"{name}-vocabulary.json"))
    idfs[name] = np.load(prefit_dir / f"{name}-idf.npy")
    print(f"{name}: vocab={len(vocabs[name])} idf={idfs[name].shape}")

# --- build vectorizers ---
# view specs from meta: (name, ngram_min, ngram_max, max_features, weight)
view_specs = {v[0]: v for v in meta["views"]}


def build_tfidf(view_name):
    spec = view_specs[view_name]
    _, nmin, nmax, maxf, weight = spec
    vocab_list = vocabs[view_name]
    idf = idfs[view_name]
    vocab = {tok: i for i, tok in enumerate(vocab_list)}
    if view_name in ("char", "shape"):
        analyzer = "char_wb"  # common for char ngrams in this style; shape uses char ngrams on transformed text
        vec = TfidfVectorizer(analyzer=analyzer, ngram_range=(nmin, nmax), sublinear_tf=True)
    else:  # word, small
        analyzer = "word"
        vec = TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=(nmin, nmax),
            token_pattern=r"(?u)\b\w\w+\b|[^\w\s]",
            sublinear_tf=True,
        )
    # set fitted state
    vec.vocabulary_ = vocab
    vec.fixed_vocabulary_ = True
    vec.idf_ = idf.astype(np.float64)
    # attach idf transform
    from sklearn.feature_extraction.text import TfidfTransformer

    tfidf = TfidfTransformer(sublinear_tf=True)
    tfidf.idf_ = vec.idf_
    n_features = len(vocab)
    tfidf._idf_diag = sparse.spdiags(vec.idf_, diags=0, m=n_features, n=n_features, format="csr")
    vec._tfidf = tfidf
    return vec, float(weight)


# prepare texts per view
matched = pd.read_parquet(matched_path)
texts = matched["text"].tolist()
y_true_names = matched["model"].tolist()
print(f"matched: {len(matched)} rows")

view_texts = {
    "char": texts,
    "word": texts,
    "shape": [shape_view(t) for t in texts],
    "small": [function_view(t) for t in texts],
}

parts = []
weights = []
total_feats = 0
for name in ["char", "word", "shape", "small"]:
    print(f"transforming view {name}...")
    vec, w = build_tfidf(name)
    X = vec.transform(view_texts[name])
    print(f"  {name}: X {X.shape} nnz={X.nnz}")
    parts.append(X * w)
    weights.append(w)
    total_feats += X.shape[1]

X_all = sparse.hstack(parts).tocsr()
print(f"X_all: {X_all.shape} (expected feats ~540000)")

# predict
scores = X_all @ coef.T + intercept[None, :]
pred_idx = scores.argmax(axis=1)
pred_names = [classes[i] for i in pred_idx]

ba = balanced_accuracy_score(y_true_names, pred_names)
print(f"[svc_prefit readout] matched-clean BA: {ba:.4f}")

# also save probs for blending
probs = np.exp(scores - scores.max(axis=1, keepdims=True))
probs /= probs.sum(axis=1, keepdims=True)
np.save(out_dir / "probs_svc_prefit_matched.npy", probs)
# save label order used
with open(out_dir / "probs_svc_prefit_labels.json", "w") as f:
    json.dump(classes, f)
print("saved probs_svc_prefit_matched.npy and labels")

print("Experiment 19 complete.")
