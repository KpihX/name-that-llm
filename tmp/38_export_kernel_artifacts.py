#!/usr/bin/env python3
"""38_export_kernel_artifacts.py - Build the private Kaggle artifact dataset for the calibrated kernel.

Exports exact, version-stable components:
  - frozen calibrator coef/intercept (exp37, C=0.1)
  - SGD pool+external bundle (exp17/18): TF-IDF vectorizers + fitted classifier
  - Qwen-HGB bundle (exp16): fitted StandardScaler + HistGradientBoostingClassifier
  - svc_prefit label order
  - Qwen3-Embedding-0.6B model files (verbatim copy of assets/models/qwen3-embedding-0.6b)
All outputs staged under /tmp/ntl_calib_dataset for `kaggle datasets create`.
"""

from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, vstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
STAGE = Path("/tmp/ntl_calib_dataset")
STAGE.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
le = LabelEncoder().fit(train["model"])
canon = list(le.classes_)

# ------------------------------------------------------------------ frozen calibrator
for name in [
    "calibrator_coef.npy",
    "calibrator_intercept.npy",
    "calibrator_frozen_manifest.json",
    "probs_svc_prefit_labels.json",
    "probs_best_blend_matched.npy",
    "probs_best_calibrated_matched.npy",
]:
    src = ROOT / "assets/outputs" / name
    shutil.copy(src, STAGE / name)
    print("copied", name, src.stat().st_size)

# ------------------------------------------------------------------ SGD bundle (exp17/18)
pool = pd.read_parquet(ROOT / "assets/inputs/open_pool/ntl_open_pool.parquet")
pool = pool[~pool["flag_train_prompt_regen"].astype(bool)]
if len(pool) > 50000:
    pool = pool.groupby("model", group_keys=False).sample(frac=50000 / len(pool), random_state=42)
ext1 = pd.read_csv(ROOT / "assets/inputs/external/ntl_extra_passages_claude.csv")[["text", "model"]]
ext2 = pd.read_csv(ROOT / "assets/inputs/external/passages.csv").rename(
    columns={"served_model": "model"}
)[["text", "model"]]
ext3 = pd.read_csv(ROOT / "assets/inputs/external/ntl_gpt_passages.csv")[["text", "model"]]
external = pd.concat([ext1, ext2, ext3], ignore_index=True)
name_map = {
    "openai/gpt-5.5": "gpt-5.5",
    "openai/gpt-5.6-luna": "gpt-5.6-luna",
    "openai/gpt-5.6-sol": "gpt-5.6-sol",
    "openai/gpt-5.6-terra": "gpt-5.6-terra",
    "openai/gpt-6-astra": "gpt-6-astra",
    "google/gemini-3.1-pro-preview": "gemini-3.1-pro-preview",
    "google/gemini-3.6-flash": "gemini-3.6-flash",
    "google/gemini-3.7-flash": "gemini-3.7-flash",
    "google/gemini-3.8-flash": "gemini-3.8-flash",
    "z-ai/glm-5.3": "glm-5.3",
    "z-ai/glm-5.3-flash": "glm-5.3-flash",
    "moonshotai/kimi-k3": "kimi-k3",
    "qwen/qwen3.8-max": "qwen3.8-max",
    "qwen/qwen3.8-max-prime": "qwen3.8-max",
    "qwen/qwen3.8-max-0902": "qwen3.8-max",
}
external["model"] = external["model"].map(name_map).fillna(external["model"])

char_vec = TfidfVectorizer(
    analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=20000, sublinear_tf=True
)
word_vec = TfidfVectorizer(
    analyzer="word", ngram_range=(1, 2), min_df=2, max_features=15000, sublinear_tf=True
)
X_off = hstack(
    [char_vec.fit_transform(train["text"]), word_vec.fit_transform(train["text"])]
).tocsr()
X_pool = hstack([char_vec.transform(pool["text"]), word_vec.transform(pool["text"])]).tocsr()
X_ext = hstack([char_vec.transform(external["text"]), word_vec.transform(external["text"])]).tocsr()
X_train = vstack([X_off, X_pool, X_ext]).tocsr()
y_train = np.concatenate(
    [le.transform(train["model"]), le.transform(pool["model"]), le.transform(external["model"])]
)
sgd = SGDClassifier(
    loss="modified_huber", alpha=1e-4, max_iter=10, tol=1e-3, random_state=42, n_jobs=-1
)
sgd.fit(X_train, y_train)
assert list(sgd.classes_) == list(range(18))
joblib.dump(
    {"char_vec": char_vec, "word_vec": word_vec, "clf": sgd, "canon_labels": canon},
    STAGE / "sgd_pool_ext_bundle.joblib",
    compress=3,
)
print("saved sgd_pool_ext_bundle.joblib", (STAGE / "sgd_pool_ext_bundle.joblib").stat().st_size)

# ------------------------------------------------------------------ Qwen-HGB bundle (exp16)
zq = np.load(ROOT / "assets/outputs/qwen_embeds_matched.npz")
E_off, E_pool = zq["E_official"], zq["E_pool"]
pool_full = pd.read_parquet(ROOT / "assets/inputs/open_pool/ntl_open_pool.parquet")
pool_full = pool_full[~pool_full["flag_train_prompt_regen"].astype(bool)]
pool_qwen = pool_full.groupby("model", group_keys=False).sample(
    frac=30000 / len(pool_full), random_state=42
)
assert len(E_pool) == len(pool_qwen)
scaler = StandardScaler().fit(E_off)
X_tr = np.vstack([scaler.transform(E_off), scaler.transform(E_pool)])
y_tr = np.concatenate([le.transform(train["model"]), le.transform(pool_qwen["model"])])
hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=6, random_state=42)
hgb.fit(X_tr, y_tr)
assert list(hgb.classes_) == list(range(18))
joblib.dump(
    {
        "scaler": scaler,
        "clf": hgb,
        "canon_labels": canon,
        "instruction": "Instruct: Identify the language model that generated the text based on its writing style.\nQuery: ",
        "max_length": 512,
        "batch_size": 8,
    },
    STAGE / "qwen_hgb_bundle.joblib",
    compress=3,
)
print("saved qwen_hgb_bundle.joblib", (STAGE / "qwen_hgb_bundle.joblib").stat().st_size)

# ------------------------------------------------------------------ Qwen model
src_model = ROOT / "assets/models/qwen3-embedding-0.6b"
dst_model = STAGE / "qwen3-embedding-0.6b"
if dst_model.exists():
    shutil.rmtree(dst_model)
# only files actually needed to load with transformers (skip .cache/.gitattributes/README)
for p in src_model.iterdir():
    if p.is_file() and p.name not in {".gitattributes", "README.md"}:
        shutil.copy2(p, dst_model / p.name)
    elif p.is_dir() and p.name == "1_Pooling":
        shutil.copytree(p, dst_model / p.name)
print("copied qwen model ->", dst_model)

manifest = {
    "purpose": "private artifacts for the calibrated Name That LLM verification kernel",
    "canonical_labels": canon,
    "components": {
        "svc_prefit": "recomputed in-kernel from attached nuridudak/ntl-svc-prefit-pool-v4n readout",
        "bank": "recomputed in-kernel from attached amanatar/ntl-198k-prefit-svc-bank bundle",
        "sgd": "prefit exp17/18 bundle (train+50k pool+17.7k external)",
        "qwen_hgb": "prefit exp16 HGB on Qwen3-Embedding-0.6B features",
    },
    "calibrator": "frozen C=0.1 exp37 coef/intercept; apply log(p+1e-12) @ W.T + b0",
    "proxy_ba": {"base_full": 0.752711, "cal_full": 0.847966, "cal_clean": 0.834754},
    "caveat": "PRE-FIT POOLS UNVERIFIABLE; ALL BA ARE CONTAMINATED-PROXY UPPER BOUNDS, NOT LB ESTIMATES",
}
(STAGE / "artifacts_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
print("\nSTAGED FILES:")
for p in sorted(STAGE.rglob("*")):
    if p.is_file():
        print(f"  {p.relative_to(STAGE)}  {p.stat().st_size}")
