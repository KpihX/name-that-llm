#!/usr/bin/env python3
"""Build tmp/Name_That_LLM_calibrated_draft.ipynb (DRAFT offline Kaggle notebook).

Generator kept in tmp/ so the notebook JSON is produced without shell redirection / escaping bugs.
The notebook itself implements ONLY the current canonical calibrated pipeline - nothing more.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "Name_That_LLM_calibrated_draft.ipynb"


def md(src: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": src.rstrip("\n").splitlines(keepends=True),
    }


def code(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.rstrip("\n").splitlines(keepends=True),
    }


cells = [
    md(r"""
# Name That LLM — Calibrated pipeline (**DRAFT**)

> ## ⚠️ DRAFT — NOT PUSHED, NOT SUBMITTED — REQUIRES KπX EXPLICIT GREEN LIGHT
>
> This is an **offline draft** reproducing the current canonical calibration pipeline. It is **not** a kernel to
> push and **not** a submission to make. **Any Kaggle push/submission requires KπX's explicit green light.**
>
> **Caveats (read before trusting any number produced here):**
> - `svc_prefit` and `svc_bank` were **prefit on unreachable pools** (`pool_v4n.parquet` / 198k pool). Exact/near
>   overlap of the proxy set with those pools is **unverifiable** (raw pool text absent from the attached zip).
> - All matched-clean / clean-subset BAs are **proxy upper bounds**, not leak-free leaderboard estimates.
> - The clean-subset filter removes **exact / whitespace-normalized overlap only** to *observable* sources —
>   **no near-duplicate / fuzzy filter** is applied (exp31: 71.04% observable overlap; inflation ≤ +0.0123).
> - Calibration uses a **UNIFORM prior** — no empirical-prior subtraction (that hurt 0.848 → 0.831, exp26).
"""),
    md(r"""
## Pipeline (canonical, nothing more)

`base blend probs (4 components) → log(p + 1e-12) → balanced LogisticRegression (C chosen by inner 3-fold CV
on the fitting half) → calibrated test probs → submission.parquet`

- Component / class **column order = `LabelEncoder(train.model)` canonical order** (18 classes).
- `svc_prefit` meta → canonical column permutation: `[13, 9, 10, 11, 12, 5, 6, 7, 8, 15, 16, 0, 1, 2, 3, 4, 17, 14]`.
- Base blend weights (exp20, proxy BA 0.752711): `svc_prefit 0.67 · sgd 0.01 · bank 0.25 · qwen_hgb 0.07`.
- Deployed calibrator = fit on matched-clean **A half** (seed 42, C = 0.1 from inner CV); full-set BA 0.847966.
- Calibrator is fit on **matched-clean labels only** — never on official train.
"""),
    code(r"""
# --- Isolated, OPTIONAL dependency install cell — uv ONLY (never pip). ---
# Raw magic form (documentation): !uv pip install -P 'kpihx-lab' 'kpihx-lab'
# Default OFF so the notebook stays offline-compatible; flip only if kpihx-lab is missing
# AND you have a local wheel cache. This cell is the ONLY install site in the notebook.
ENABLE_INSTALL = False
if ENABLE_INSTALL:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "uv", "pip", "install", "-P", "kpihx-lab", "kpihx-lab"])
"""),
    code(r"""
from __future__ import annotations
import json, re, warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

# --- fixed configuration (canonical) ---
SEED = 42
np.random.seed(SEED)
EPS = 1e-12
NCLASS = 18
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
WEIGHTS = {"svc_prefit": 0.67, "sgd": 0.01, "bank": 0.25, "qwen_hgb": 0.07}
SVC_PREFIT_PERM = [13, 9, 10, 11, 12, 5, 6, 7, 8, 15, 16, 0, 1, 2, 3, 4, 17, 14]
SVC_PREFIT_META_LABELS = [
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "claude-fable-5",
    "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3",
]

# --- input roots: Kaggle dataset mounts first, local project tree as fallback ---
LOCAL = Path("/home/kpihx/Labs/Pro/Kaggle/name-that-llm")  # local fallback only (absent on Kaggle)

def first_existing(paths):
    for p in paths:
        if p.exists():
            return p
    return None

# EDIT THESE SLUGS if your attached Kaggle datasets are named differently.
comp_dir = first_existing([Path("/kaggle/input/name-that-llm"), LOCAL / "assets/inputs/name-that-llm"])
art_dir = first_existing([Path("/kaggle/input/ntl-calibration-artifacts"), LOCAL / "assets"])
matched_path = first_existing([
    Path("/kaggle/input/ntl-calibration-artifacts/nlm_matched_clean.parquet"),
    LOCAL / "assets/inputs/matched_clean/nlm_matched_clean.parquet",
])

def find_artifact(name: str):
    # Find an attached artifact by basename, anywhere under art_dir.
    hits = sorted(art_dir.rglob(name)) if art_dir is not None else []
    return hits[0] if hits else None

print("comp_dir:", comp_dir)
print("art_dir :", art_dir)
print("matched :", matched_path)
"""),
    code(r"""
# --- official data + canonical encoder ---
train = pd.read_csv(comp_dir / "train.csv")
test = pd.read_csv(comp_dir / "test.csv")
sample = pd.read_parquet(comp_dir / "sample_submission.parquet")

le = LabelEncoder().fit(train["model"])
canon_labels = list(le.classes_)
assert len(canon_labels) == NCLASS, canon_labels
print("canonical labels:", canon_labels)

# Verify the hard-coded svc_prefit meta->canonical permutation against the attached label json if present.
svc_labels_path = find_artifact("probs_svc_prefit_labels.json")
svc_labels = json.load(open(svc_labels_path)) if svc_labels_path else SVC_PREFIT_META_LABELS
assert set(svc_labels) == set(canon_labels) and len(svc_labels) == NCLASS
_src = {lab: i for i, lab in enumerate(svc_labels)}
_perm = [_src[lab] for lab in canon_labels]
assert _perm == SVC_PREFIT_PERM, (_perm, SVC_PREFIT_PERM)
print("svc_prefit meta->canonical perm verified:", _perm)
print("test rows:", len(test), "| sample cols:", list(sample.columns))
"""),
    md(r"""
## Artifact contract — what to attach, and how

Attach a Kaggle dataset (slug `ntl-calibration-artifacts` below; edit `art_dir` if different) containing:

**Required to fit the calibrator (matched-clean proxy only):**
- `nlm_matched_clean.parquet` — matched-clean rows with columns `text`, `model` (24,443 rows).
- `probs_best_blend_matched.npy` — base 4-component blend on matched-clean, shape `(24443, 18)`, canonical order
  (proxy BA 0.752711). Generated locally by `tmp/20_blend_svc_prefit.py` (seed 42).

**Required to score test — choose ONE strategy (checked in this order):**
1. `probs_test_base_blend.npy` — base blend on test, shape `(n_test, 18)`, canonical order. **Preferred.**
   Generate it locally with the same 4 models, blend weights and fixed seed 42 as exp20, then attach it.
2. Or the four per-component test probs `probs_test_svc_prefit.npy`, `probs_test_sgd.npy`,
   `probs_test_bank.npy`, `probs_test_qwen_hgb.npy` — the notebook re-blends them with the canonical weights
   (applying the `svc_prefit` meta→canonical permutation).
3. Or a hybrid: attach `probs_test_sgd.npy` + `probs_test_qwen_hgb.npy` **and** the `svc_prefit/` + `svc_bank/`
   prefit asset dirs; the notebook recomputes the two deterministic prefit readouts in-notebook (fixed seed).

**Optional sanity artifact:** `probs_best_calibrated_matched.npy` (deployed, 0.847966) to check the refit.

Attach via *Add Data* in the Kaggle notebook. All reads go through `find_artifact`/`first_existing`, so the same
notebook also runs from the local project tree (no internet required).
"""),
    code(r"""
# --- calibrator training data: matched-clean ONLY ---
matched = pd.read_parquet(matched_path)
y_matched = le.transform(matched["model"].tolist())

base_matched_path = find_artifact("probs_best_blend_matched.npy")
assert base_matched_path is not None, "attach probs_best_blend_matched.npy (see Artifact contract)"
base_matched = np.load(base_matched_path).astype(np.float64)
assert base_matched.shape == (len(matched), NCLASS), base_matched.shape
print("matched base blend:", base_matched.shape,
      "row-sum min/max:", round(base_matched.sum(1).min(), 6), round(base_matched.sum(1).max(), 6))

def fast_ba(y, pred):
    cm = np.bincount(y * NCLASS + pred, minlength=NCLASS * NCLASS).reshape(NCLASS, NCLASS)
    c = cm.diagonal().astype(float); s = cm.sum(1).astype(float)
    r = np.divide(c, s, out=np.zeros(NCLASS), where=s > 0)
    return float(r[s > 0].mean())

def balanced_split(y, seed):
    rng = np.random.default_rng(seed)
    A, B = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]; rng.shuffle(idx)
        n = int(round(len(idx) * 0.5))
        A.extend(idx[:n]); B.extend(idx[n:])
    return np.array(A), np.array(B)

def inner_cv_C(L, y, fit_idx):
    # Select C by INNER 3-fold stratified CV on the fitting half only (no held-out leakage).
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    scores = {}
    for C in C_GRID:
        fold_scores = []
        for tr, va in skf.split(L[fit_idx], y[fit_idx]):
            clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
            clf.fit(L[fit_idx][tr], y[fit_idx][tr])
            fold_scores.append(fast_ba(y[fit_idx][va], clf.predict_proba(L[fit_idx][va]).argmax(1)))
        scores[C] = float(np.mean(fold_scores))
    return max(scores, key=scores.get), scores
"""),
    code(r"""
# --- FROZEN deployed calibrator (exp37): apply exported coef/intercept, NO inner CV at inference ---
L_matched = np.log(np.clip(base_matched, EPS, 1.0))
# The deployed C=0.1 was selected by inner CV under sklearn 1.8.0. Re-running that CV under a
# different sklearn version flips C (1.9.1 -> 1.0) and shifts BA. To make inference version-proof,
# load the FROZEN weights exported by tmp/37_freeze_calibrator.py (C=0.1, fit on matched-clean A half).
coef_path = find_artifact("calibrator_coef.npy")
intercept_path = find_artifact("calibrator_intercept.npy")
if coef_path and intercept_path:
    W = np.load(coef_path).astype(np.float64)          # (18, 18)
    b0 = np.load(intercept_path).astype(np.float64)    # (18,)
    assert W.shape == (NCLASS, NCLASS) and b0.shape == (NCLASS,)
    def apply_cal(L):
        S = L @ W.T + b0[None, :]
        S -= S.max(axis=1, keepdims=True)
        E = np.exp(S)
        return E / E.sum(axis=1, keepdims=True)
    print("using FROZEN calibrator weights (C=0.1, sklearn-independent)")
else:
    # Fallback only if frozen artifacts were not attached: re-fit with PINNED C=0.1 (no inner CV).
    print("WARNING: frozen weights not attached; re-fitting with PINNED C=0.1 (sklearn drift possible)")
    W = b0 = None
    _cal = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced", random_state=SEED)
    _cal.fit(L_matched[A], y_matched[A]); W, b0 = _cal.coef_, _cal.intercept_
    def apply_cal(L):
        S = L @ W.T + b0[None, :]
        S -= S.max(axis=1, keepdims=True)
        E = np.exp(S)
        return E / E.sum(axis=1, keepdims=True)

full_cal = apply_cal(L_matched)
full_ba = fast_ba(y_matched, full_cal.argmax(1))
bB = fast_ba(y_matched[B], base_matched[B].argmax(1))
calB = fast_ba(y_matched[B], full_cal[B].argmax(1))
print(f"deployed calibrator: full matched-clean BA={full_ba:.6f} (expect ~0.8479) | "
      f"held-out A->B={calB:.6f} vs base {bB:.6f}")

# UNIFORM PRIOR: probabilities are used AS IS. We deliberately do NOT subtract an empirical
# matched-clean class prior (exp26: uniform 0.847966 -> empirical-prior 0.831236; subtracting hurt).
"""),
    code(r"""
# --- deterministic helpers for recomputing the two PREFIT readouts on test (exp19 / exp14) ---
def softmax_probs(scores):
    e = np.exp(scores - scores.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def reorder_to_canonical(probs, src_labels, name):
    src = {lab: i for i, lab in enumerate(src_labels)}
    missing = [lab for lab in canon_labels if lab not in src]
    if missing:
        raise ValueError(f"{name}: missing labels {missing}")
    return probs[:, np.array([src[lab] for lab in canon_labels], dtype=int)]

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

def recompute_svc_prefit(texts):
    rp = find_artifact("readout.npz")
    pre_dir = rp.parent if rp else (LOCAL / "assets/inputs/svc_prefit")
    meta = json.load(open(pre_dir / "metadata.json"))
    z = np.load(pre_dir / "readout.npz", allow_pickle=True)
    coef, intercept, classes = z["coef"], z["intercept"], meta["labels"]
    vocabs = {n: json.load(open(pre_dir / f"{n}-vocabulary.json")) for n in ["char", "word", "shape", "small"]}
    idfs = {n: np.load(pre_dir / f"{n}-idf.npy") for n in ["char", "word", "shape", "small"]}
    spec = {v[0]: v for v in meta["views"]}
    parts = []
    for n in ["char", "word", "shape", "small"]:
        _, nmin, nmax, _maxf, w = spec[n]
        vocab = {tok: i for i, tok in enumerate(vocabs[n])}
        is_char = n in ("char", "shape")
        vec = TfidfVectorizer(
            analyzer="char_wb" if is_char else "word",
            ngram_range=(nmin, nmax), sublinear_tf=True,
            token_pattern=r"(?u)\b\w\w+\b" if is_char else r"(?u)\b\w\w+\b|[^\w\s]",
        )
        vec.vocabulary_ = vocab
        vec.fixed_vocabulary_ = True
        vec.idf_ = idfs[n].astype(float)
        tfidf = TfidfTransformer(sublinear_tf=True)
        tfidf.idf_ = vec.idf_
        tfidf._idf_diag = sparse.spdiags(vec.idf_, 0, len(vocab), len(vocab), format="csr")
        vec._tfidf = tfidf
        parts.append(vec.transform(prepare(texts, n)) * w)
    scores = sparse.hstack(parts).tocsr() @ coef.T + intercept[None, :]
    return reorder_to_canonical(softmax_probs(scores), classes, "svc_prefit")

def recompute_bank(texts):
    bp = find_artifact("prefit_198k_svc_bundle.joblib")
    bundle_path = bp if bp else (LOCAL / "assets/inputs/svc_bank/prefit_198k_svc_bundle.joblib")
    b = joblib.load(bundle_path)
    parts = [vec.transform(prepare(texts, name)) * w for name, vec, w in b["views"]]
    scores = sparse.hstack(parts).tocsr() @ b["coef"].T + b["intercept"][None, :]
    return reorder_to_canonical(softmax_probs(scores), list(b["labels"]), "bank")
"""),
    code(r"""
# --- obtain the BASE blend probs on test (strategy priority documented above) ---
texts_test = test["text"].tolist()
test_base = None
strategy = None

pre_blend = find_artifact("probs_test_base_blend.npy")
if pre_blend is not None:
    test_base = np.load(pre_blend).astype(np.float64)
    strategy = "precomputed probs_test_base_blend.npy"

if test_base is None:
    comp_files = {k: find_artifact(f"probs_test_{k}.npy") for k in WEIGHTS}
    if all(v is not None for v in comp_files.values()):
        comps = {}
        for k, path in comp_files.items():
            arr = np.load(path).astype(np.float64)
            if k == "svc_prefit":
                arr = reorder_to_canonical(arr, svc_labels, "svc_prefit")
            comps[k] = arr
        test_base = sum(WEIGHTS[k] * comps[k] for k in WEIGHTS)
        strategy = "recompose from 4 attached per-component test probs"

if test_base is None:
    sgd_p = find_artifact("probs_test_sgd.npy")
    qwen_p = find_artifact("probs_test_qwen_hgb.npy")
    if sgd_p is not None and qwen_p is not None:
        comps = {
            "svc_prefit": recompute_svc_prefit(texts_test),
            "bank": recompute_bank(texts_test),
            "sgd": np.load(sgd_p).astype(np.float64),
            "qwen_hgb": np.load(qwen_p).astype(np.float64),
        }
        test_base = sum(WEIGHTS[k] * comps[k] for k in WEIGHTS)
        strategy = "hybrid recompute (prefit readouts in-notebook + attached sgd/qwen probs)"

assert test_base is not None, (
    "Attach probs_test_base_blend.npy, OR the four probs_test_<component>.npy, OR "
    "probs_test_sgd.npy + probs_test_qwen_hgb.npy plus the svc_prefit/ and svc_bank/ prefit assets. "
    "See the 'Artifact contract' cell."
)
assert test_base.shape == (len(test), NCLASS), test_base.shape
print("test base-blend strategy:", strategy)
print("test base blend:", test_base.shape,
      "row-sum min/max:", round(test_base.sum(1).min(), 6), round(test_base.sum(1).max(), 6))
"""),
    code(r"""
# --- apply the deployed calibrator to test; produce submission.parquet ---
L_test = np.log(np.clip(test_base, EPS, 1.0))
test_cal = apply_cal(L_test)                           # FROZEN weights; UNIFORM prior, no empirical subtraction
test_cal = test_cal / test_cal.sum(axis=1, keepdims=True)

pred_idx = test_cal.argmax(axis=1)
pred_labels = le.inverse_transform(pred_idx)

# Official schema is exactly ['id', 'model'] with 'model' = hard label STRING
# (verified from assets/inputs/name-that-llm/sample_submission.parquet: shape (3,2)).
# Balanced accuracy is computed on these hard labels — do NOT emit 18 probability columns.
sub = pd.DataFrame({"id": test["id"].astype(str), "model": pred_labels})
sub = sub[["id", "model"]]

# Validate id set/order AND schema against the official sample submission.
assert list(sub.columns) == list(sample.columns), f"schema mismatch: {list(sub.columns)} vs {list(sample.columns)}"
assert sub["model"].dtype == sample["model"].dtype, "model dtype mismatch vs sample_submission"
assert set(sub["model"].unique()).issubset(set(le.classes_)), "predicted label outside canonical classes"
assert sub["id"].tolist() == sample["id"].astype(str).tolist(), "id order mismatch vs sample_submission"

out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
out_path = out_dir / "submission.parquet"
sub.to_parquet(out_path, index=False)
print("wrote:", out_path, "| shape:", sub.shape)
print("columns:", list(sub.columns))
print(sub.head(3).to_string())
"""),
    md(r"""
## Remaining gates before ANY Kaggle action

This notebook is a **DRAFT only** — not pushed, not submitted.

1. **KπX explicit green light** is mandatory before any push or submission.
2. **Prefit contamination** of `svc_prefit` / `svc_bank` is unverifiable (`pool_v4n.parquet` absent) → every BA here
   is a **proxy upper bound**, not a leak-free LB estimate.
3. **Only exact / normalized overlap** was filtered — **no near-duplicate / fuzzy filter** (exp31: 71.04% observable
   overlap, inflation ≤ +0.0123).
4. Submission schema VERIFIED against `sample_submission.parquet`: exactly `['id', 'model']`, model = hard label
   STRING (18 canonical classes). This draft now emits that exact schema (fixed 2026-11-18). Kaggle push itself
   remains gated by item 1.
5. Attach the required artifacts per the **Artifact contract** cell; verify the printed sanity BA on matched-clean
   is ≈ 0.847966 before trusting the test output.
"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print(f"Wrote {OUT} ({len(cells)} cells)")
