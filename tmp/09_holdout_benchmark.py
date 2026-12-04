#!/usr/bin/env python3
"""09_holdout_benchmark - prompt-grouped holdout benchmark of feature families"""

import warnings

warnings.filterwarnings("ignore")

from lab.kit import Context

Context.display()

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from sentence_transformers import SentenceTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tqdm import tqdm

device = (
    "xpu"
    if hasattr(torch, "xpu") and torch.xpu.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print(f"Using device: {device}")

data = Path("assets/inputs/name-that-llm")
train = pd.read_csv(data / "train.csv")

pids = sorted(train["prompt_id"].unique())
rng = np.random.default_rng(42)
rng.shuffle(pids)
n_val = 30
val_pids = set(pids[:n_val])
train_pids = set(pids[n_val:])
tr = train[train["prompt_id"].isin(train_pids)].reset_index(drop=True)
va = train[train["prompt_id"].isin(val_pids)].reset_index(drop=True)
print(
    f"train rows {len(tr)} prompts {len(train_pids)} | val rows {len(va)} prompts {len(val_pids)}"
)

le = LabelEncoder()
ytr = le.fit_transform(tr["model"])
yva = le.transform(va["model"])
n_classes = len(le.classes_)
print(f"classes: {n_classes}")

results = {}
probs = {}


def report(name, p):
    acc = balanced_accuracy_score(yva, p.argmax(axis=1))
    results[name] = acc
    probs[name] = p
    print(f"[{name}] balanced acc = {acc:.4f}")


def extract_stylometric(texts):
    feats = []
    for text in tqdm(texts, desc="Stylometric"):
        words = text.split()
        chars = list(text)
        n_words = len(words)
        n_chars = len(chars)
        if n_words == 0:
            feats.append([0] * 60)
            continue
        word_lens = [len(w) for w in words]
        punc = sum(1 for c in chars if c in ".,;:!?")
        caps = sum(1 for c in chars if c.isupper())
        digits = sum(1 for c in chars if c.isdigit())
        code_blocks = text.count("```")
        inline_code = text.count("`") - 3 * code_blocks
        latex_math = text.count("$")
        bullet_points = text.count("\n- ") + text.count("\n* ")
        numbered_list = sum(
            1
            for line in text.split("\n")
            if line.strip() and line.strip()[0].isdigit() and ". " in line[:5]
        )
        sentences = [s.strip() for s in text.split(".") if s.strip()]
        n_sentences = len(sentences)
        sent_lens = [len(s.split()) for s in sentences]
        unique_words = len(set(w.lower() for w in words))
        function_words = {
            "the",
            "a",
            "an",
            "and",
            "or",
            "but",
            "in",
            "on",
            "at",
            "to",
            "for",
            "of",
            "with",
            "by",
            "from",
            "as",
            "is",
            "was",
            "were",
            "be",
            "been",
            "being",
            "have",
            "has",
            "had",
            "do",
            "does",
            "did",
            "will",
            "would",
            "could",
            "should",
            "may",
            "might",
            "must",
            "can",
            "this",
            "that",
            "these",
            "those",
            "it",
            "its",
            "their",
            "them",
            "they",
            "he",
            "she",
            "his",
            "her",
            "we",
            "us",
            "our",
            "you",
            "your",
            "i",
            "me",
            "my",
            "mine",
        }
        func_count = sum(1 for w in words if w.lower() in function_words)
        hedging = sum(
            1
            for w in words
            if w.lower()
            in {
                "perhaps",
                "maybe",
                "possibly",
                "likely",
                "probably",
                "seems",
                "appears",
                "suggests",
                "indicates",
                "might",
                "could",
            }
        )
        transition_words = sum(
            1
            for w in words
            if w.lower()
            in {
                "however",
                "therefore",
                "moreover",
                "furthermore",
                "additionally",
                "consequently",
                "thus",
                "hence",
                "accordingly",
                "nevertheless",
                "nonetheless",
                "meanwhile",
                "subsequently",
            }
        )
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        feat = [
            len(words),
            n_chars,
            np.mean([len(w) for w in words]),
            np.std([len(w) for w in words]),
            min(len(w) for w in words),
            max(len(w) for w in words),
            punc / max(n_chars, 1),
            caps / max(n_chars, 1),
            digits / max(n_chars, 1),
            code_blocks,
            inline_code,
            latex_math,
            bullet_points,
            numbered_list,
            n_sentences,
            n_words / max(n_sentences, 1),
            np.std(sent_lens) if sent_lens else 0,
            len(paragraphs),
            unique_words / max(n_words, 1),
            func_count / max(n_words, 1),
            hedging / max(n_words, 1),
            transition_words / max(n_words, 1),
            text.count(",") / max(n_chars, 1),
            text.count(";") / max(n_chars, 1),
            text.count(":") / max(n_chars, 1),
            (text.count("(") + text.count(")")) / max(n_chars, 1),
            (text.count('"') + text.count("'")) / max(n_chars, 1),
        ]
        feat += [0] * (60 - len(feat))
        feats.append(feat[:60])
    return np.array(feats)


print("\n=== A) char ngram TF-IDF + LR ===")
char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
Xtr_char = char_vec.fit_transform(tr["text"])
Xva_char = char_vec.transform(va["text"])
print(f"char features: {Xtr_char.shape[1]}")
lr_char = LogisticRegression(max_iter=1500, C=3.0, n_jobs=-1)
lr_char.fit(Xtr_char, ytr)
report("char_lr", lr_char.predict_proba(Xva_char))

print("\n=== B) word ngram TF-IDF + LR ===")
word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
Xtr_word = word_vec.fit_transform(tr["text"])
Xva_word = word_vec.transform(va["text"])
print(f"word features: {Xtr_word.shape[1]}")
lr_word = LogisticRegression(max_iter=1500, C=3.0, n_jobs=-1)
lr_word.fit(Xtr_word, ytr)
report("word_lr", lr_word.predict_proba(Xva_word))

print("\n=== C) stylometric + HGB / CatBoost ===")
tr_stylo = extract_stylometric(tr["text"].tolist())
va_stylo = extract_stylometric(va["text"].tolist())
sc = StandardScaler()
Xtr_stylo = sc.fit_transform(tr_stylo)
Xva_stylo = sc.transform(va_stylo)
hgb_stylo = HistGradientBoostingClassifier(
    max_iter=300, learning_rate=0.05, max_depth=6, random_state=42
)
hgb_stylo.fit(Xtr_stylo, ytr)
report("stylo_hgb", hgb_stylo.predict_proba(Xva_stylo))
cat_stylo = CatBoostClassifier(
    iterations=400,
    learning_rate=0.05,
    depth=6,
    loss_function="MultiClass",
    verbose=0,
    random_state=42,
    thread_count=-1,
)
cat_stylo.fit(Xtr_stylo, ytr)
report("stylo_cat", cat_stylo.predict_proba(Xva_stylo))

print("\n=== D) sentence embeddings + LR / HGB / CatBoost ===")
emb_names = ["BAAI/bge-small-en-v1.5", "intfloat/e5-small-v2"]
emb_parts_tr = []
emb_parts_va = []
for mname in emb_names:
    print(f"encoding {mname}...")
    m = SentenceTransformer(mname, device=device)
    e_tr = m.encode(
        tr["text"].tolist(), batch_size=64, show_progress_bar=False, convert_to_numpy=True
    )
    e_va = m.encode(
        va["text"].tolist(), batch_size=64, show_progress_bar=False, convert_to_numpy=True
    )
    emb_parts_tr.append(e_tr)
    emb_parts_va.append(e_va)
Xtr_emb = np.hstack(emb_parts_tr)
Xva_emb = np.hstack(emb_parts_va)
print(f"embed features: {Xtr_emb.shape[1]}")
esc = StandardScaler()
Xtr_emb_s = esc.fit_transform(Xtr_emb)
Xva_emb_s = esc.transform(Xva_emb)
lr_emb = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1)
lr_emb.fit(Xtr_emb_s, ytr)
report("emb_lr", lr_emb.predict_proba(Xva_emb_s))
hgb_emb = HistGradientBoostingClassifier(
    max_iter=300, learning_rate=0.05, max_depth=6, random_state=42
)
hgb_emb.fit(Xtr_emb_s, ytr)
report("emb_hgb", hgb_emb.predict_proba(Xva_emb_s))
cat_emb = CatBoostClassifier(
    iterations=400,
    learning_rate=0.05,
    depth=6,
    loss_function="MultiClass",
    verbose=0,
    random_state=42,
    thread_count=-1,
)
cat_emb.fit(Xtr_emb_s, ytr)
report("emb_cat", cat_emb.predict_proba(Xva_emb_s))

print("\n=== E) ensembles of probabilities ===")


def avg(*names):
    ps = [probs[n] for n in names]
    p = np.mean(ps, axis=0)
    return p


combos = [
    ("char+word", ["char_lr", "word_lr"]),
    ("char+word+emb_lr", ["char_lr", "word_lr", "emb_lr"]),
    ("char+word+emb_lr+emb_hgb", ["char_lr", "word_lr", "emb_lr", "emb_hgb"]),
    ("all", ["char_lr", "word_lr", "stylo_hgb", "stylo_cat", "emb_lr", "emb_hgb", "emb_cat"]),
    ("char+word+emb_lr+emb_cat", ["char_lr", "word_lr", "emb_lr", "emb_cat"]),
]
for name, keys in combos:
    report(f"ens_{name}", avg(*keys))

print("\n=== FINAL RANKING ===")
for k, v in sorted(results.items(), key=lambda kv: -kv[1]):
    print(f"  {v:.4f}  {k}")

best = max(results, key=results.get)
print(f"\nBEST: {best} = {results[best]:.4f}")
np.save("assets/outputs/probs_09_best.npy", probs[best])
print("Saved best probs to assets/outputs/probs_09_best.npy")
print("\n=== Done ===")
