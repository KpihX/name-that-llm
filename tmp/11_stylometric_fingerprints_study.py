#!/usr/bin/env python3
"""11_stylometric_fingerprints_study.py
Extracts deep typographic, structural and lexical invariants (em-dashes, quotation mark styles,
special unicode punctuation, code fences, markdown structures, hedging, lexical ratios).
Evaluates if sparse stylistic invariants alone or fused with n-grams break through the 0.30 barrier.
"""

import warnings

warnings.filterwarnings("ignore")

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

data_dir = Path("assets/inputs/name-that-llm")
train = pd.read_csv(data_dir / "train.csv")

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


def extract_fine_grained_fingerprints(texts):
    features = []
    for t in texts:
        n_chars = max(len(t), 1)
        words = t.split()
        n_words = max(len(words), 1)

        # 1. Typographic & Specific Unicode markers
        em_dash_spaced = t.count(" — ")
        em_dash_tight = t.count("—") - em_dash_spaced
        en_dash = t.count("–")
        curly_single_quote = t.count("’") + t.count("‘")
        curly_double_quote = t.count("“") + t.count("”")
        straight_single_quote = t.count("'")
        straight_double_quote = t.count('"')
        ellipsis_char = t.count("…")
        ellipsis_dots = t.count("...")

        # 2. Markdown, Formatting & Layout
        code_blocks = t.count("```")
        inline_code = t.count("`") - 3 * code_blocks
        asterisks = t.count("*")
        double_asterisks = t.count("**")
        bullet_dash = len(re.findall(r"^\s*-\s+", t, re.M))
        bullet_star = len(re.findall(r"^\s*\*\s+", t, re.M))
        numbered_lists = len(re.findall(r"^\s*\d+\.\s+", t, re.M))
        colons = t.count(":")
        semicolons = t.count(";")
        parentheses = t.count("(") + t.count(")")
        exclamations = t.count("!")
        questions = t.count("?")

        # 3. Lexical ratios & structural statistics
        avg_word_len = sum(len(w) for w in words) / n_words
        paragraphs = t.split("\n\n")
        n_paragraphs = len(paragraphs)
        avg_paragraph_len = n_words / max(n_paragraphs, 1)

        caps_count = sum(1 for c in t if c.isupper())
        digits_count = sum(1 for c in t if c.isdigit())

        row = [
            em_dash_spaced / n_chars * 1000,
            em_dash_tight / n_chars * 1000,
            en_dash / n_chars * 1000,
            curly_single_quote / n_chars * 1000,
            curly_double_quote / n_chars * 1000,
            straight_single_quote / n_chars * 1000,
            straight_double_quote / n_chars * 1000,
            ellipsis_char / n_chars * 1000,
            ellipsis_dots / n_chars * 1000,
            code_blocks,
            inline_code,
            asterisks / n_chars * 1000,
            double_asterisks / n_chars * 1000,
            bullet_dash,
            bullet_star,
            numbered_lists,
            colons / n_chars * 1000,
            semicolons / n_chars * 1000,
            parentheses / n_chars * 1000,
            exclamations / n_chars * 1000,
            questions / n_chars * 1000,
            avg_word_len,
            n_paragraphs,
            avg_paragraph_len,
            caps_count / n_chars,
            digits_count / n_chars,
            n_words,
            n_chars,
        ]
        features.append(row)
    return np.array(features, dtype=np.float32)


print("Extracting typographic features...")
F_tr = extract_fine_grained_fingerprints(tr["text"])
F_va = extract_fine_grained_fingerprints(va["text"])

scaler = StandardScaler()
F_tr_scaled = scaler.fit_transform(F_tr)
F_va_scaled = scaler.transform(F_va)

# Train pure stylometric classifier
clf_stylo = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
clf_stylo.fit(F_tr_scaled, y_train)
p_stylo = clf_stylo.predict_proba(F_va_scaled)
acc_stylo = balanced_accuracy_score(y_val, p_stylo.argmax(axis=1))
print(f"--> [Pure Stylometric Fingerprints LR] Balanced Acc: {acc_stylo:.4f}")

# Extract standard TF-IDF (char + word)
char_vec = TfidfVectorizer(
    analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=35000, sublinear_tf=True
)
word_vec = TfidfVectorizer(
    analyzer="word", ngram_range=(1, 2), min_df=2, max_features=25000, sublinear_tf=True
)

X_tr_char = char_vec.fit_transform(tr["text"])
X_va_char = char_vec.transform(va["text"])

X_tr_word = word_vec.fit_transform(tr["text"])
X_va_word = word_vec.transform(va["text"])

# Evaluate individual TF-IDF models with LogisticRegression (well-calibrated log-odds)
clf_char = LogisticRegression(C=2.8, max_iter=1500, solver="lbfgs", n_jobs=-1)
clf_char.fit(X_tr_char, y_train)
p_char = clf_char.predict_proba(X_va_char)
print(
    f"--> [Char TF-IDF LR] Balanced Acc: {balanced_accuracy_score(y_val, p_char.argmax(axis=1)):.4f}"
)

clf_word = LogisticRegression(C=2.8, max_iter=1500, solver="lbfgs", n_jobs=-1)
clf_word.fit(X_tr_word, y_train)
p_word = clf_word.predict_proba(X_va_word)
print(
    f"--> [Word TF-IDF LR] Balanced Acc: {balanced_accuracy_score(y_val, p_word.argmax(axis=1)):.4f}"
)

# Feature concatenation (Char + Word + Stylometric)
X_tr_all = hstack([X_tr_char, X_tr_word, csr_matrix(F_tr_scaled)]).tocsr()
X_va_all = hstack([X_va_char, X_va_word, csr_matrix(F_va_scaled)]).tocsr()

clf_all = LogisticRegression(C=3.0, max_iter=1500, n_jobs=-1)
clf_all.fit(X_tr_all, y_train)
p_all = clf_all.predict_proba(X_va_all)
print(
    f"--> [Fused Char + Word + Fingerprints LR] Balanced Acc: {balanced_accuracy_score(y_val, p_all.argmax(axis=1)):.4f}"
)

# Soft probability ensembling & Grid Optimization
best_score = 0.0
best_params = None

for w_char in [0.4, 0.5, 0.6, 0.7]:
    for w_word in [0.2, 0.3, 0.4]:
        for w_s in [0.05, 0.10, 0.15, 0.20]:
            p_tot = w_char * p_char + w_word * p_word + w_s * p_stylo
            p_norm = p_tot / p_tot.sum(axis=1, keepdims=True)
            acc = balanced_accuracy_score(y_val, p_norm.argmax(axis=1))
            if acc > best_score:
                best_score = acc
                best_params = (w_char, w_word, w_s)

print(
    f"--> [BEST BLEND] Balanced Acc: {best_score:.4f} with weights (Char={best_params[0]}, Word={best_params[1]}, Stylo={best_params[2]})"
)

# Calibration exponent / temperature scaling
best_p = best_params[0] * p_char + best_params[1] * p_word + best_params[2] * p_stylo
for temp in [0.7, 0.8, 0.9, 1.0, 1.1, 1.2]:
    p_temp = np.power(best_p, 1.0 / temp)
    p_temp /= p_temp.sum(axis=1, keepdims=True)
    acc_temp = balanced_accuracy_score(y_val, p_temp.argmax(axis=1))
    if acc_temp > best_score:
        print(f"    Temperature {temp:.1f} improves Balanced Acc -> {acc_temp:.4f}")

print("\nExperiment 11 complete.")
