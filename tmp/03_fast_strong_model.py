#!/usr/bin/env python3
"""03_fast_strong_model - faster strong model with fewer estimators"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lab.kit import Context
from sentence_transformers import SentenceTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tqdm import tqdm

warnings.filterwarnings("ignore")

Context.display()

# Device detection: XPU (local Intel Arc) -> CUDA (remote NVIDIA) -> CPU
if hasattr(torch, "xpu") and torch.xpu.is_available():
    device = "xpu"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
print(f"Using device: {device}")

# Load data
data_dir = Path("assets/inputs/name-that-llm")
train = pd.read_csv(data_dir / "train.csv")
test = pd.read_csv(data_dir / "test.csv")

# ============================================================
# 1. MULTIPLE EMBEDDING MODELS
# ============================================================
embedding_models = [
    "BAAI/bge-small-en-v1.5",  # 384 dim, fast
    "BAAI/bge-base-en-v1.5",  # 768 dim, better
    "intfloat/e5-small-v2",  # 384 dim, different architecture
]

all_train_embeds = []
all_test_embeds = []

for model_name in embedding_models:
    print(f"\n=== Loading {model_name} ===")
    model = SentenceTransformer(model_name, device=device)

    print(f"Extracting train embeddings...")
    train_embeds = model.encode(
        train["text"].tolist(), batch_size=32, show_progress_bar=True, convert_to_numpy=True
    )
    all_train_embeds.append(train_embeds)
    print(f"  Shape: {train_embeds.shape}")

    print(f"Extracting test embeddings...")
    test_embeds = model.encode(
        test["text"].tolist(), batch_size=32, show_progress_bar=True, convert_to_numpy=True
    )
    all_test_embeds.append(test_embeds)
    print(f"  Shape: {test_embeds.shape}")

# Concatenate all embeddings
X_train_embeds = np.hstack(all_train_embeds)
X_test_embeds = np.hstack(all_test_embeds)
print(f"\n=== Combined embeddings shape: {X_train_embeds.shape} ===")


# ============================================================
# 2. STYLOMETRIC FEATURES
# ============================================================
def extract_stylometric(texts):
    """Extract stylometric features from texts"""
    feats = []
    for text in tqdm(texts, desc="Stylometric"):
        words = text.split()
        chars = list(text)
        n_words = len(words)
        n_chars = len(chars)

        if n_words == 0:
            feats.append([0] * 30)
            continue

        # Word-level
        word_lens = [len(w) for w in words]
        avg_word_len = np.mean(word_lens)
        std_word_len = np.std(word_lens)

        # Character-level
        char_freq = {}
        for c in chars:
            char_freq[c] = char_freq.get(c, 0) + 1

        # Punctuation ratios
        punc = sum(1 for c in chars if c in ".,;:!?")
        punc_ratio = punc / max(n_chars, 1)

        # Capitalization
        caps = sum(1 for c in chars if c.isupper())
        caps_ratio = caps / max(n_chars, 1)

        # Digits
        digits = sum(1 for c in chars if c.isdigit())
        digit_ratio = digits / max(n_chars, 1)

        # Special tokens common in LLM outputs
        code_blocks = text.count("```")
        inline_code = text.count("`") - 3 * code_blocks
        latex_math = text.count("$")
        bullet_points = text.count("\n- ") + text.count("\n* ")
        numbered_list = sum(
            1
            for line in text.split("\n")
            if line.strip() and line.strip()[0].isdigit() and ". " in line[:5]
        )

        # Sentence structure
        sentences = text.split(". ")
        n_sentences = len(sentences)
        avg_sent_len = n_words / max(n_sentences, 1)

        # Vocabulary richness (type-token ratio)
        unique_words = len(set(w.lower() for w in words))
        ttr = unique_words / max(n_words, 1)

        # Function words ratio (rough proxy)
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
        func_ratio = func_count / max(n_words, 1)

        feat = [
            n_words,
            n_chars,
            avg_word_len,
            std_word_len,
            punc_ratio,
            caps_ratio,
            digit_ratio,
            code_blocks,
            inline_code,
            latex_math,
            bullet_points,
            numbered_list,
            n_sentences,
            avg_sent_len,
            ttr,
            func_ratio,
        ]
        feat += [0] * (30 - len(feat))
        feats.append(feat[:30])
    return np.array(feats)


print("\n=== Extracting stylometric features ===")
train_stylo = extract_stylometric(train["text"].tolist())
test_stylo = extract_stylometric(test["text"].tolist())
print(f"Train stylometric: {train_stylo.shape}")
print(f"Test stylometric: {test_stylo.shape}")

# Scale stylometric features
scaler = StandardScaler()
train_stylo_scaled = scaler.fit_transform(train_stylo)
test_stylo_scaled = scaler.transform(test_stylo)

# ============================================================
# 3. COMBINE ALL FEATURES
# ============================================================
X_train = np.hstack([X_train_embeds, train_stylo_scaled])
X_test = np.hstack([X_test_embeds, test_stylo_scaled])
print(f"\n=== Final feature shapes: {X_train.shape}, {X_test.shape} ===")

# Labels
le = LabelEncoder()
y = le.fit_transform(train["model"])
print(f"Classes: {le.classes_}")

# ============================================================
# 4. SIMPLE ENSEMBLE (fewer estimators, faster)
# ============================================================
print("\n=== Building fast ensemble ===")

# Just 2 strong classifiers
clf1 = LogisticRegression(max_iter=2000, C=1.0, random_state=42, solver="lbfgs")
clf2 = HistGradientBoostingClassifier(
    max_iter=300, learning_rate=0.05, max_depth=6, random_state=42
)

ensemble = VotingClassifier(estimators=[("lr", clf1), ("hgb", clf2)], voting="soft")

print("Training ensemble on ALL data...")
ensemble.fit(X_train, y)

# Also train a second ensemble with different C
clf3 = LogisticRegression(max_iter=2000, C=0.5, random_state=42, solver="lbfgs")
clf4 = HistGradientBoostingClassifier(
    max_iter=300, learning_rate=0.03, max_depth=8, random_state=42
)
ensemble2 = VotingClassifier(estimators=[("lr", clf3), ("hgb", clf4)], voting="soft")
print("Training ensemble2 on ALL data...")
ensemble2.fit(X_train, y)

# ============================================================
# 5. PREDICT AND AVERAGE
# ============================================================
print("\n=== Predicting on test ===")
probs1 = ensemble.predict_proba(X_test)
probs2 = ensemble2.predict_proba(X_test)

# Average probabilities
probs_avg = (probs1 + probs2) / 2
pred_indices = probs_avg.argmax(axis=1)
pred_labels = le.inverse_transform(pred_indices)

# Create submission
submission = pd.DataFrame({"id": test["id"], "model": pred_labels})
submission.to_parquet("assets/outputs/submission_fast_strong.parquet", index=False)
print(f"\nSubmission saved to assets/outputs/submission_fast_strong.parquet")
print(submission)

# Save probabilities
np.save("assets/outputs/probs_ensemble1.npy", probs1)
np.save("assets/outputs/probs_ensemble2.npy", probs2)
np.save("assets/outputs/probs_avg.npy", probs_avg)
print("Probabilities saved.")

# Quick train accuracy check
train_pred = ensemble.predict(X_train)
train_acc = balanced_accuracy_score(y, train_pred)
print(f"\nTrain balanced accuracy (overfit check): {train_acc:.4f}")

print("\n=== Done ===")
