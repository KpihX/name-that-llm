#!/usr/bin/env python3
"""07_large_embeddings - large embeddings (bge-large, e5-large, instructor-xl) + CatBoost stacking"""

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

try:
    from catboost import CatBoostClassifier

    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("CatBoost not available, will install...")

Context.display()

# Device detection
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
# 1. LARGE EMBEDDING MODELS (6 total)
# ============================================================
embedding_models = [
    "BAAI/bge-small-en-v1.5",  # 384
    "BAAI/bge-base-en-v1.5",  # 768
    "BAAI/bge-large-en-v1.5",  # 1024
    "intfloat/e5-small-v2",  # 384
    "intfloat/e5-base-v2",  # 768
    "intfloat/e5-large-v2",  # 1024
]

all_train_embeds = []
all_test_embeds = []

for model_name in embedding_models:
    print(f"\n=== Loading {model_name} ===")
    model = SentenceTransformer(model_name, device=device)

    print(f"Extracting train embeddings...")
    train_embeds = model.encode(
        train["text"].tolist(), batch_size=16, show_progress_bar=True, convert_to_numpy=True
    )
    all_train_embeds.append(train_embeds)
    print(f"  Shape: {train_embeds.shape}")

    print(f"Extracting test embeddings...")
    test_embeds = model.encode(
        test["text"].tolist(), batch_size=16, show_progress_bar=True, convert_to_numpy=True
    )
    all_test_embeds.append(test_embeds)
    print(f"  Shape: {test_embeds.shape}")

X_train_embeds = np.hstack(all_train_embeds)
X_test_embeds = np.hstack(all_test_embeds)
print(f"\n=== Combined embeddings shape: {X_train_embeds.shape} ===")


# ============================================================
# 2. RICH STYLOMETRIC FEATURES
# ============================================================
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
        avg_word_len = np.mean(word_lens)
        std_word_len = np.std(word_lens)
        min_word_len = np.min(word_lens)
        max_word_len = np.max(word_lens)

        punc = sum(1 for c in chars if c in ".,;:!?")
        punc_ratio = punc / max(n_chars, 1)

        caps = sum(1 for c in chars if c.isupper())
        caps_ratio = caps / max(n_chars, 1)

        digits = sum(1 for c in chars if c.isdigit())
        digit_ratio = digits / max(n_chars, 1)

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
        avg_sent_len = n_words / max(n_sentences, 1)
        sent_lens = [len(s.split()) for s in sentences]
        std_sent_len = np.std(sent_lens) if sent_lens else 0

        unique_words = len(set(w.lower() for w in words))
        ttr = unique_words / max(n_words, 1)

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
        hedging_ratio = hedging / max(n_words, 1)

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
        transition_ratio = transition_words / max(n_words, 1)

        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        n_paragraphs = len(paragraphs)

        comma_ratio = text.count(",") / max(n_chars, 1)
        semicolon_ratio = text.count(";") / max(n_chars, 1)
        colon_ratio = text.count(":") / max(n_chars, 1)
        paren_ratio = (text.count("(") + text.count(")")) / max(n_chars, 1)
        quote_ratio = (text.count('"') + text.count("'")) / max(n_chars, 1)

        feat = [
            n_words,
            n_chars,
            avg_word_len,
            std_word_len,
            min_word_len,
            max_word_len,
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
            std_sent_len,
            n_paragraphs,
            ttr,
            func_ratio,
            hedging_ratio,
            transition_ratio,
            comma_ratio,
            semicolon_ratio,
            colon_ratio,
            paren_ratio,
            quote_ratio,
        ]
        feat += [0] * (60 - len(feat))
        feats.append(feat[:60])
    return np.array(feats)


print("\n=== Extracting stylometric features ===")
train_stylo = extract_stylometric(train["text"].tolist())
test_stylo = extract_stylometric(test["text"].tolist())
print(f"Train stylometric: {train_stylo.shape}")
print(f"Test stylometric: {test_stylo.shape}")

scaler = StandardScaler()
train_stylo_scaled = scaler.fit_transform(train_stylo)
test_stylo_scaled = scaler.transform(test_stylo)

# ============================================================
# 3. COMBINE ALL FEATURES
# ============================================================
X_train = np.hstack([X_train_embeds, train_stylo_scaled])
X_test = np.hstack([X_test_embeds, test_stylo_scaled])
print(f"\n=== Final feature shapes: {X_train.shape}, {X_test.shape} ===")

le = LabelEncoder()
y = le.fit_transform(train["model"])
print(f"Classes: {le.classes_}")

# ============================================================
# 4. ENSEMBLE WITH CATBOOST
# ============================================================
print("\n=== Building ensemble with CatBoost ===")

# Base classifiers
clf_lr = LogisticRegression(max_iter=2000, C=1.0, random_state=42, solver="lbfgs")
clf_hgb = HistGradientBoostingClassifier(
    max_iter=300, learning_rate=0.05, max_depth=6, random_state=42
)

voting = VotingClassifier(estimators=[("lr", clf_lr), ("hgb", clf_hgb)], voting="soft")

print("Training voting ensemble...")
voting.fit(X_train, y)

# CatBoost (if available)
if CATBOOST_AVAILABLE:
    print("Training CatBoost...")
    catboost = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        loss_function="MultiClass",
        verbose=100,
        random_state=42,
        thread_count=-1,
    )
    catboost.fit(X_train, y)

    # Stacking: average voting + catboost probs
    probs_voting = voting.predict_proba(X_test)
    probs_cat = catboost.predict_proba(X_test)
    probs_avg = 0.5 * probs_voting + 0.5 * probs_cat
else:
    # Second voting ensemble with different params
    clf_lr2 = LogisticRegression(max_iter=2000, C=0.5, random_state=42, solver="lbfgs")
    clf_hgb2 = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.03, max_depth=8, random_state=42
    )
    voting2 = VotingClassifier(estimators=[("lr", clf_lr2), ("hgb", clf_hgb2)], voting="soft")
    print("Training voting2 ensemble...")
    voting2.fit(X_train, y)

    probs_voting = voting.predict_proba(X_test)
    probs_voting2 = voting2.predict_proba(X_test)
    probs_avg = 0.5 * probs_voting + 0.5 * probs_voting2

pred_indices = probs_avg.argmax(axis=1)
pred_labels = le.inverse_transform(pred_indices)

# Create submission
submission = pd.DataFrame({"id": test["id"], "model": pred_labels})
submission.to_parquet("assets/outputs/submission_large.parquet", index=False)
print(f"\nSubmission saved to assets/outputs/submission_large.parquet")

# Save probabilities
np.save("assets/outputs/probs_voting.npy", probs_voting)
if CATBOOST_AVAILABLE:
    np.save("assets/outputs/probs_catboost.npy", probs_cat)
else:
    np.save("assets/outputs/probs_voting2.npy", probs_voting2)
np.save("assets/outputs/probs_avg.npy", probs_avg)
print("Probabilities saved.")

# Train accuracy check
for name, model in [("voting", voting)] + (
    [("catboost", catboost)] if CATBOOST_AVAILABLE else [("voting2", voting2)]
):
    train_pred = model.predict(X_train)
    train_acc = balanced_accuracy_score(y, train_pred)
    print(f"Train balanced accuracy - {name}: {train_acc:.4f}")

print("\n=== Done ===")
