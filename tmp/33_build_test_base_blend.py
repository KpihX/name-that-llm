#!/usr/bin/env python3
"""33_build_test_base_blend.py - Compute the canonical exp20 base blend on the REAL Kaggle test rows.

Reproduces, exactly, the four components used for the verified exp24 calibrated pipeline:
  svc_prefit (0.67), sgd (0.01), bank (0.25), qwen_hgb (0.07)
using the same assets / seeds / code paths as exps 16-19. Output is in canonical
LabelEncoder(train.model) column order and is the artifact the Kaggle calibration
notebook consumes.
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.sparse import hstack, vstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
COMP = ROOT / "assets/inputs/name-that-llm"
REAL_TEST = Path("/tmp/ntl_comp/test.csv")
WEIGHTS = {"svc_prefit": 0.67, "sgd": 0.01, "bank": 0.25, "qwen_hgb": 0.07}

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


def prepare(texts, name):
    if name == "shape":
        return [shape_view(t) for t in texts]
    if name == "function":
        return [function_view(t) for t in texts]
    return list(texts)


def softmax(scores):
    e = np.exp(scores - scores.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def reorder(probs, src_labels, canon, name):
    src = {lab: i for i, lab in enumerate(src_labels)}
    missing = [lab for lab in canon if lab not in src]
    assert not missing, f"{name}: missing labels {missing}"
    perm = [src[lab] for lab in canon]
    print(f"  {name} meta->canonical perm: {perm}")
    return probs[:, np.array(perm, dtype=int)]


# ----------------------------------------------------------------------------- data
official = pd.read_csv(COMP / "train.csv")
test = pd.read_csv(REAL_TEST)
pool = pd.read_parquet(ROOT / "assets/inputs/open_pool/ntl_open_pool.parquet")
pool = pool[~pool["flag_train_prompt_regen"].astype(bool)]
if len(pool) > 50000:
    pool = pool.groupby("model", group_keys=False).sample(frac=50000 / len(pool), random_state=42)

ext1 = pd.read_csv("assets/inputs/external/ntl_extra_passages_claude.csv")[["text", "model"]]
ext2 = pd.read_csv("assets/inputs/external/passages.csv").rename(columns={"served_model": "model"})[
    ["text", "model"]
]
ext3 = pd.read_csv("assets/inputs/external/ntl_gpt_passages.csv")[["text", "model"]]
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

le = LabelEncoder().fit(official["model"])
canon = list(le.classes_)
nclass = len(canon)
test_texts = test["text"].fillna("").astype(str).tolist()
print(f"official={len(official)} pool={len(pool)} ext={len(external)} test={len(test)} K={nclass}")

# ----------------------------------------------------------------------------- SGD (exp17/18)
char_vec = TfidfVectorizer(
    analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=20000, sublinear_tf=True
)
word_vec = TfidfVectorizer(
    analyzer="word", ngram_range=(1, 2), min_df=2, max_features=15000, sublinear_tf=True
)
X_off = hstack(
    [char_vec.fit_transform(official["text"]), word_vec.fit_transform(official["text"])]
).tocsr()
X_pool = hstack([char_vec.transform(pool["text"]), word_vec.transform(pool["text"])]).tocsr()
X_ext = hstack([char_vec.transform(external["text"]), word_vec.transform(external["text"])]).tocsr()
X_test = hstack([char_vec.transform(test_texts), word_vec.transform(test_texts)]).tocsr()
X_train = vstack([X_off, X_pool, X_ext]).tocsr()
y_train = np.concatenate(
    [le.transform(official["model"]), le.transform(pool["model"]), le.transform(external["model"])]
)
sgd = SGDClassifier(
    loss="modified_huber", alpha=1e-4, max_iter=10, tol=1e-3, random_state=42, n_jobs=-1
)
sgd.fit(X_train, y_train)
p_sgd = sgd.predict_proba(X_test)
assert list(sgd.classes_) == list(range(nclass)), list(sgd.classes_)  # canonical integer indices
print("sgd done", p_sgd.shape)

# ----------------------------------------------------------------------------- bank (exp17/18)
b = joblib.load(ROOT / "assets/inputs/svc_bank/prefit_198k_svc_bundle.joblib")
parts = [vec.transform(prepare(test_texts, name)) * w for name, vec, w in b["views"]]
scores = sparse.hstack(parts).tocsr() @ b["coef"].T + b["intercept"][None, :]
p_bank = reorder(softmax(scores), list(b["labels"]), canon, "bank")
print("bank done", p_bank.shape)

# ----------------------------------------------------------------------------- svc_prefit (exp19)
pre_dir = ROOT / "assets/inputs/svc_prefit"
meta = json.load(open(pre_dir / "metadata.json"))
z = np.load(pre_dir / "readout.npz", allow_pickle=True)
coef, intercept, classes = z["coef"], z["intercept"], meta["labels"]
vocabs = {
    n: json.load(open(pre_dir / f"{n}-vocabulary.json")) for n in ["char", "word", "shape", "small"]
}
idfs = {n: np.load(pre_dir / f"{n}-idf.npy") for n in ["char", "word", "shape", "small"]}
spec = {v[0]: v for v in meta["views"]}
parts = []
for n in ["char", "word", "shape", "small"]:
    _, nmin, nmax, _maxf, w = spec[n]
    vocab = {tok: i for i, tok in enumerate(vocabs[n])}
    is_char = n in ("char", "shape")
    vec = TfidfVectorizer(
        analyzer="char_wb" if is_char else "word",
        ngram_range=(nmin, nmax),
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w\w+\b" if is_char else r"(?u)\b\w\w+\b|[^\w\s]",
    )
    vec.vocabulary_ = vocab
    vec.fixed_vocabulary_ = True
    vec.idf_ = idfs[n].astype(float)
    tfidf = TfidfTransformer(sublinear_tf=True)
    tfidf.idf_ = vec.idf_
    tfidf._idf_diag = sparse.spdiags(vec.idf_, 0, len(vocab), len(vocab), format="csr")
    vec._tfidf = tfidf
    parts.append(vec.transform(prepare(test_texts, n)) * w)
scores = sparse.hstack(parts).tocsr() @ coef.T + intercept[None, :]
p_svc = reorder(softmax(scores), classes, canon, "svc_prefit")
print("svc_prefit done", p_svc.shape)

# ----------------------------------------------------------------------------- qwen_hgb (exp16)
zq = np.load(OUT / "qwen_embeds_matched.npz")
E_off, E_pool = zq["E_official"], zq["E_pool"]
# exp16 used a SEPARATE 30k group-wise pool sample (not exp17's 50k) for the cached embeddings.
pool_full = pd.read_parquet(ROOT / "assets/inputs/open_pool/ntl_open_pool.parquet")
pool_full = pool_full[~pool_full["flag_train_prompt_regen"].astype(bool)]
pool_qwen = pool_full.groupby("model", group_keys=False).sample(
    frac=30000 / len(pool_full), random_state=42
)
assert len(E_pool) == len(pool_qwen), (E_pool.shape, len(pool_qwen))
scaler = StandardScaler().fit(E_off)
X_tr = np.vstack([scaler.transform(E_off), scaler.transform(E_pool)])
y_tr = np.concatenate([le.transform(official["model"]), le.transform(pool_qwen["model"])])
hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=6, random_state=42)
hgb.fit(X_tr, y_tr)

device = (
    "xpu"
    if hasattr(torch, "xpu") and torch.xpu.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
MODEL_NAME = str(ROOT / "assets/models/qwen3-embedding-0.6b")
INSTRUCTION = "Instruct: Identify the language model that generated the text based on its writing style.\nQuery: "
print("loading qwen on", device, MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModel.from_pretrained(
    MODEL_NAME, trust_remote_code=True, torch_dtype=torch.bfloat16
).to(device)
model.eval()
embs = []
for i in range(0, len(test_texts), 8):
    batch = [INSTRUCTION + t for t in test_texts[i : i + 8]]
    inputs = tokenizer(
        batch, padding=True, truncation=True, max_length=512, return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        out = model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1)
        embs.append(((out * mask).sum(1) / mask.sum(1).clamp(min=1)).float().cpu().numpy())
E_test = np.vstack(embs)
p_qwen = hgb.predict_proba(scaler.transform(E_test))
assert list(hgb.classes_) == list(range(nclass))
print("qwen_hgb done", p_qwen.shape)

# ----------------------------------------------------------------------------- blend + save
comps = {"svc_prefit": p_svc, "sgd": p_sgd, "bank": p_bank, "qwen_hgb": p_qwen}
for name, arr in comps.items():
    assert arr.shape == (len(test), nclass), (name, arr.shape)
    assert np.isfinite(arr).all() and np.allclose(arr.sum(1), 1.0, atol=1e-5), name
blend = sum(WEIGHTS[k] * comps[k] for k in WEIGHTS)
assert blend.shape == (len(test), nclass)
np.save(OUT / "probs_test_base_blend.npy", blend)
meta_out = {
    "source": "canonical exp20 4-component blend on real Kaggle test rows",
    "test_rows": len(test),
    "canonical_labels": canon,
    "weights": WEIGHTS,
    "components": {k: list(v.shape) for k, v in comps.items()},
    "row_sum_min": float(blend.sum(1).min()),
    "row_sum_max": float(blend.sum(1).max()),
    "argmax": [canon[i] for i in blend.argmax(1)],
}
(OUT / "probs_test_base_blend_meta.json").write_text(json.dumps(meta_out, indent=1))
print("\nSaved", OUT / "probs_test_base_blend.npy")
print(json.dumps(meta_out, indent=1))
