#!/usr/bin/env python3
"""11_lexical_signatures.py - Lexical & Typographic Contrastive Signatures.

Discovers exact micro-signatures distinguishing 18 LLM families:
- Specific Unicode punctuation (curly quotes, em-dashes, mathematical symbols)
- Markdown structural habits (bullet styles, header capitalization, code fences)
- Lexical markers & discourse connectives
"""

import warnings

warnings.filterwarnings("ignore")

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

data_dir = Path("assets/inputs/name-that-llm")
train = pd.read_csv(data_dir / "train.csv")

# Disjoint prompt split (120 train / 30 val)
pids = sorted(train["prompt_id"].unique())
rng = np.random.default_rng(42)
rng.shuffle(pids)
n_val = 30
val_pids = set(pids[:n_val])
train_pids = set(pids[n_val:])

tr = train[train["prompt_id"].isin(train_pids)].reset_index(drop=True)
va = train[train["prompt_id"].isin(val_pids)].reset_index(drop=True)

le = LabelEncoder()
y_train = le.fit_transform(tr["model"])
y_val = le.transform(va["model"])
classes = le.classes_
n_classes = len(classes)

print(f"Dataset loaded: {len(tr)} train rows, {len(va)} val rows, {n_classes} target models.")


def extract_fine_grained_signatures(texts):
    features = []

    # Exact discourse markers & model fingerprints
    discourse_words = [
        "furthermore",
        "moreover",
        "consequently",
        "subsequently",
        "nevertheless",
        "nonetheless",
        "however",
        "therefore",
        "crucially",
        "notably",
        "intriguingly",
        "fascinatingly",
        "fundamentally",
        "essentially",
        "ultimately",
        "specifically",
        "conversely",
        "indeed",
        "perhaps",
        "certainly",
        "arguably",
        "importantly",
    ]

    # Specific phrasing patterns
    phrases = [
        "in conclusion",
        "it is worth noting",
        "serves as a",
        "plays a crucial role",
        "a testament to",
        "delve into",
        "tapestry",
        "beacon",
        "pivotal",
        "not only",
        "in essence",
        "on the other hand",
        "in terms of",
    ]

    for t in texts:
        t_lower = t.lower()
        chars = list(t)
        n_chars = max(len(chars), 1)
        words = t.split()
        n_words = max(len(words), 1)

        row = []

        # 1. Punctuation & Typographic Invariants
        row.append(t.count("—") / n_words)  # Em-dash (Claude / GLM signature)
        row.append(t.count("–") / n_words)  # En-dash
        row.append(t.count("...") / n_words)  # Ellipsis
        row.append(t.count("…") / n_words)  # Unicode single-char ellipsis
        row.append(t.count("“") / n_words)  # Left double curly quote
        row.append(t.count("”") / n_words)  # Right double curly quote
        row.append(t.count('"') / n_words)  # ASCII straight double quote
        row.append(t.count("’") / n_words)  # Curly apostrophe
        row.append(t.count("'") / n_words)  # ASCII straight apostrophe
        row.append(t.count(";") / n_words)  # Semicolon
        row.append(t.count(":") / n_words)  # Colon
        row.append(t.count("(") / n_words)  # Parentheses
        row.append(t.count("!") / n_words)  # Exclamation
        row.append(t.count("?") / n_words)  # Question mark
        row.append(t.count("/") / n_words)  # Slash
        row.append(t.count("-") / n_words)  # Standard hyphen

        # 2. Markdown & Code formatting
        row.append(t.count("```") / n_words)  # Code fences
        row.append(t.count("`") / n_words)  # Inline backticks
        row.append(t.count("**") / n_words)  # Bold markdown
        row.append(t.count("*") / n_words)  # Italic markdown
        row.append(t.count("#") / n_words)  # Header marks
        row.append(t.count("\n\n") / n_words)  # Paragraph density
        row.append(t.count("\n- ") / n_words)  # Hyphen bullet points
        row.append(t.count("\n* ") / n_words)  # Asterisk bullet points
        row.append(t.count("$") / n_words)  # LaTeX math symbols

        # 3. Capitalization and Character Distributions
        row.append(sum(1 for c in chars if c.isupper()) / n_chars)
        row.append(sum(1 for c in chars if c.isdigit()) / n_chars)
        row.append(sum(1 for c in chars if c.isspace()) / n_chars)
        row.append(np.mean([len(w) for w in words]))
        row.append(np.std([len(w) for w in words]))
        row.append(len(set(w.lower() for w in words)) / n_words)  # Type-Word Ratio

        # 4. Sentence Level Metrics
        sentences = [s.strip() for s in re.split(r"[.!?]+", t) if s.strip()]
        n_sent = max(len(sentences), 1)
        row.append(n_words / n_sent)  # Average sentence length in words
        sent_lens = [len(s.split()) for s in sentences]
        row.append(np.std(sent_lens) if sent_lens else 0.0)

        # 5. Discourse Frequency Counts
        for dw in discourse_words:
            row.append(t_lower.count(dw) / n_words)

        # 6. Stylistic Phrasing Counts
        for ph in phrases:
            row.append(t_lower.count(ph) / n_words)

        features.append(row)

    return np.array(features, dtype=np.float32)


print("Extracting micro-stylometric signatures...")
X_tr_stylo = extract_fine_grained_signatures(tr["text"])
X_va_stylo = extract_fine_grained_signatures(va["text"])
print(f"Signatures shape: {X_tr_stylo.shape[1]} handcrafted features.")

scaler = StandardScaler()
X_tr_stylo_s = scaler.fit_transform(X_tr_stylo)
X_va_stylo_s = scaler.transform(X_va_stylo)

# Classifier 1: Fine-grained signatures only with HistGradientBoosting
hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.03, max_depth=6, random_state=42)
hgb.fit(X_tr_stylo_s, y_train)
p_hgb = hgb.predict_proba(X_va_stylo_s)
acc_hgb = balanced_accuracy_score(y_val, p_hgb.argmax(axis=1))
print(f"--> [Fine-Grained Signatures HGB] Balanced Acc: {acc_hgb:.4f}")

# Classifier 2: Logistic Regression on Signatures
lr_stylo = LogisticRegression(C=1.5, max_iter=2000, solver="lbfgs")
lr_stylo.fit(X_tr_stylo_s, y_train)
p_lr = lr_stylo.predict_proba(X_va_stylo_s)
acc_lr = balanced_accuracy_score(y_val, p_lr.argmax(axis=1))
print(f"--> [Fine-Grained Signatures LR] Balanced Acc: {acc_lr:.4f}")

# Extract Char & Word TF-IDF
char_vec = TfidfVectorizer(
    analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=35000, sublinear_tf=True
)
word_vec = TfidfVectorizer(
    analyzer="word", ngram_range=(1, 2), min_df=2, max_features=25000, sublinear_tf=True
)

X_tr_text = hstack([char_vec.fit_transform(tr["text"]), word_vec.fit_transform(tr["text"])]).tocsr()
X_va_text = hstack([char_vec.transform(va["text"]), word_vec.transform(va["text"])]).tocsr()

lr_text = LogisticRegression(C=2.5, max_iter=1500, solver="lbfgs", n_jobs=-1)
lr_text.fit(X_tr_text, y_train)
p_text = lr_text.predict_proba(X_va_text)
acc_text = balanced_accuracy_score(y_val, p_text.argmax(axis=1))
print(f"--> [Text N-gram LR baseline] Balanced Acc: {acc_text:.4f}")

# Weighted Fusion
for w in [0.05, 0.1, 0.15, 0.2, 0.25]:
    p_fused = (1 - w) * p_text + w * p_hgb
    acc_fused = balanced_accuracy_score(y_val, p_fused.argmax(axis=1))
    print(
        f"    Fused (Text + {int(w * 100)}% Stylo-HGB) Balanced Acc: {acc_fused:.4f} (delta: {acc_fused - acc_text:+.4f})"
    )

print("\n=== Experiment 11 Finished ===")
