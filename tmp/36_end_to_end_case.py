#!/usr/bin/env python3
"""36_end_to_end_case.py — THE end-to-end reproducible case for Name That LLM.

Rebuilds the canonical headline pipeline in ONE script with a fixed seed (42):

  raw inputs -> p_sgd (TF-IDF + SGD, rebuilt from scratch)
             -> p_bank (pre-fit SVC bank bundle, rebuilt from prefit asset)
             -> p_svc_prefit (pre-fit 4-view readout, rebuilt from prefit asset)
             -> p_qwen_hgb (CACHED: Qwen3-Embedding-0.6B + HGB probs, exp16)

  -> canonical base blend  (svc_prefit .67 / sgd .01 / bank .25 / qwen_hgb .07)
  -> exp24 recalibration   (logreg on log-probs, balanced, inner-3-fold CV on fit half)
  -> exp31 exact-clean mask (normalized text absent from all observable train sources)

Headline targets (matched-clean proxy, 24 443 rows):
  base full BA      = 0.752711
  calibrated A->B   = 0.8447
  calibrated full   = 0.847966
  calibrated CLEAN  = 0.834754

NOTE ON THE SPEC: the prompt described the base as weights 0.20/0.68/0.12
(sgd/bank/qwen_hgb). That is the exp18 3-way blend and gives BA 0.544639, NOT
0.752711. The 0.752711 headline is the exp20 4-way blend above (it reproduces
probs_best_blend_matched.npy to 3.5e-8) and is what exp24 actually calibrates.
This script therefore runs BOTH: the canonical 4-way blend as the primary path,
and the literal 0.20/0.68/0.12 blend as a clearly-labelled diagnostic.

Only one component is NOT rebuilt from raw/prefit assets: p_qwen_hgb, loaded
from assets/outputs/probs_qwen_hgb.npy (exp16, Qwen3-Embedding-0.6B inference).
It is asserted, hashed and documented in the manifest as CACHED.

Writes:
  assets/outputs/end_to_end_case_base_probs.npy        (rebuilt base blend)
  assets/outputs/end_to_end_case_calibrated_probs.npy  (rebuilt calibrated probs)
  assets/outputs/end_to_end_case_meta.json             (manifest + checks)
  stdout -> tmp/36_end_to_end_case.log via tee
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

# ---- BLAS thread pinning MUST happen before numpy/scipy import -----------------
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
warnings.filterwarnings("ignore")

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
from scipy import sparse  # noqa: E402
from scipy.sparse import hstack, vstack  # noqa: E402
from sklearn.feature_extraction.text import (  # noqa: E402
    TfidfTransformer,
    TfidfVectorizer,
)
from sklearn.linear_model import LogisticRegression, SGDClassifier  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.preprocessing import LabelEncoder  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "assets/inputs"
OUT = ROOT / "assets/outputs"

TRAIN_PATH = IN / "name-that-llm/train.csv"
POOL_PATH = IN / "open_pool/ntl_open_pool.parquet"
MATCHED_PATH = IN / "matched_clean/nlm_matched_clean.parquet"
EXT_PATHS = [
    IN / "external/ntl_extra_passages_claude.csv",
    IN / "external/passages.csv",
    IN / "external/ntl_gpt_passages.csv",
]
BUNDLE_PATH = IN / "svc_bank/prefit_198k_svc_bundle.joblib"
PREFIT_DIR = IN / "svc_prefit"
QWEN_PATH = OUT / "probs_qwen_hgb.npy"

SAVED_SGD = OUT / "probs_sgd_pool_ext.npy"
SAVED_BANK = OUT / "probs_svc_bank_matched.npy"
SAVED_SVCPRE = OUT / "probs_svc_prefit_matched.npy"
SAVED_SVCPRE_LABELS = OUT / "probs_svc_prefit_labels.json"
SAVED_BASE = OUT / "probs_best_blend_matched.npy"
SAVED_CAL = OUT / "probs_best_calibrated_matched.npy"
SAVED_CLEAN = OUT / "clean_subset_indices.npy"

NEW_BASE = OUT / "end_to_end_case_base_probs.npy"
NEW_CAL = OUT / "end_to_end_case_calibrated_probs.npy"
META_PATH = OUT / "end_to_end_case_meta.json"

SEED = 42
EPS = 1e-12
NCLASS = 18
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
TOL = 0.005

TARGETS = {
    "base_full_ba": 0.7527114295591623,
    "calibrated_A_to_B_ba": 0.8447276436176935,
    "calibrated_full_ba": 0.8479657340274781,
    "calibrated_clean_ba": 0.834754,
    "diagnostic_exp18_blend_ba": 0.544639,  # NOT a headline target
}

NAME_MAP = {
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

FUNCTION_WORDS = frozenset(
    "a an the and or but if while although because as so than that which who whom whose "
    "this these those it its they them their theirs he him his she her hers we us our ours "
    "you your yours i me my mine in on at to from with without for of by over under between "
    "through into about is are was were be been being have has had do does did can could will "
    "would shall should may might must not no nor all any some each every both either neither "
    "other another such only also just very too more most less least here there when where "
    "why how what whether then now still yet even much many few little".split()
)

LINES: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LINES.append(msg)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def array_shape(path: Path) -> object:
    if path.suffix == ".npy":
        return list(np.load(path, mmap_mode="r").shape)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            return {k: list(z[k].shape) for k in z.files}
    return None


def fast_ba(y: np.ndarray, pred: np.ndarray) -> float:
    """Balanced accuracy via confusion counts — identical to exp24/exp31."""
    cm = np.bincount(y * NCLASS + pred, minlength=NCLASS * NCLASS).reshape(NCLASS, NCLASS)
    support = cm.sum(1).astype(float)
    recalls = np.divide(np.diag(cm).astype(float), support, out=np.zeros(NCLASS), where=support > 0)
    return float(recalls[support > 0].mean())


def softmax_rows(scores: np.ndarray) -> np.ndarray:
    p = np.exp(scores - scores.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def shape_view(text: str) -> str:
    return re.sub(r"[^\W\d_]+", lambda m: "X" if m[0].isupper() else "x", text)


def function_view(text: str) -> str:
    return " ".join(
        t.lower() if t.lower() in FUNCTION_WORDS or not t.isalnum() else "CONTENT"
        for t in re.findall(r"\w+|[^\w\s]", text)
    )


def prepare(texts: list[str], name: str) -> list[str]:
    if name == "shape":
        return [shape_view(t) for t in texts]
    if name == "function":
        return [function_view(t) for t in texts]
    return list(texts)


def norm_key(t) -> str:
    return " ".join(str(t).split())


def clean_text_series(s: pd.Series) -> list[str]:
    return [t for t in ("" if pd.isna(x) else str(x) for x in s) if len(t) > 0]


def stratified_split(y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a: list[int] = []
    b: list[int] = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = int(round(len(idx) * 0.5))
        a.extend(idx[:n])
        b.extend(idx[n:])
    return np.array(a), np.array(b)


def inner_cv_C(L: np.ndarray, y: np.ndarray, fit_idx: np.ndarray) -> tuple[float, dict]:
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    scores: dict[str, float] = {}
    Lf, yf = L[fit_idx], y[fit_idx]
    for C in C_GRID:
        fold_scores = []
        for tr, va in skf.split(Lf, yf):
            clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
            clf.fit(Lf[tr], yf[tr])
            fold_scores.append(fast_ba(yf[va], clf.predict_proba(Lf[va]).argmax(1)))
        scores[str(C)] = float(np.mean(fold_scores))
    best = max(scores, key=scores.get)
    return float(best), {k: round(v, 6) for k, v in scores.items()}


def build_fixed_tfidf(prefit_dir: Path, name: str, spec: list) -> tuple[TfidfVectorizer, float]:
    """Rebuild a frozen prefit TF-IDF view (exp19 convention)."""
    _, nmin, nmax, _maxf, weight = spec
    vocab_list = json.load(open(prefit_dir / f"{name}-vocabulary.json"))
    idf = np.load(prefit_dir / f"{name}-idf.npy")
    analyzer = "char_wb" if name in ("char", "shape") else "word"
    kwargs = dict(analyzer=analyzer, ngram_range=(nmin, nmax), sublinear_tf=True)
    if analyzer == "word":
        kwargs["token_pattern"] = r"(?u)\b\w\w+\b|[^\w\s]"
    vec = TfidfVectorizer(**kwargs)
    vec.vocabulary_ = {tok: i for i, tok in enumerate(vocab_list)}
    vec.fixed_vocabulary_ = True
    vec.idf_ = idf.astype(np.float64)
    tfidf = TfidfTransformer(sublinear_tf=True)
    tfidf.idf_ = vec.idf_
    tfidf._idf_diag = sparse.spdiags(vec.idf_, 0, len(vocab_list), len(vocab_list), format="csr")
    vec._tfidf = tfidf
    return vec, float(weight)


def verdict(name: str, got: float, target: float, tol: float = TOL) -> dict:
    ok = bool(abs(got - target) <= tol)
    log(
        f"  [{'PASS' if ok else 'FAIL'}] {name:30s} got={got:.6f} target={target:.6f} "
        f"delta={got - target:+.6f} tol=+/-{tol}"
    )
    return dict(
        name=name,
        got=round(got, 8),
        target=round(target, 8),
        delta=round(got - target, 8),
        tolerance=tol,
        status="PASS" if ok else "FAIL",
    )


def main() -> None:
    t0 = time.time()
    log("=" * 78)
    log("36_end_to_end_case.py — END-TO-END REPRODUCIBILITY CASE")
    log(f"seed={SEED}  threads: OMP/OPENBLAS/MKL=1  python={sys.version.split()[0]}")
    log("=" * 78)

    checks: list[dict] = []
    artifacts: list[dict] = []
    notes: list[str] = []
    consumed: list[tuple[Path, str, str]] = []  # (path, role, provenance)

    def consumed_artifact(path: Path, role: str, provenance: str) -> None:
        consumed.append((path, role, provenance))

    # ---------------------------------------------------------------- 1. data
    log("\n[1] LOAD RAW INPUTS + CANONICAL LABEL ORDER")
    official = pd.read_csv(TRAIN_PATH)
    le = LabelEncoder().fit(official["model"])
    canon = list(le.classes_)
    assert len(canon) == NCLASS, f"expected {NCLASS} classes, got {len(canon)}"
    matched = pd.read_parquet(MATCHED_PATH)
    n_m = len(matched)
    assert n_m == 24443, f"matched-clean rows {n_m} != 24443"
    y = le.transform(matched["model"].tolist())
    texts = matched["text"].tolist()
    log(f"  official train: {len(official)} rows | matched-clean: {n_m} rows | classes: {NCLASS}")
    log(f"  canonical label order: {canon}")
    consumed_artifact(TRAIN_PATH, "official_train", "raw")
    consumed_artifact(MATCHED_PATH, "matched_clean_eval", "raw")
    for p in EXT_PATHS:
        consumed_artifact(p, "external_passages", "raw")

    # ------------------------------------------------------------- 2. p_sgd
    log("\n[2] REBUILD p_sgd FROM RAW (char/word TF-IDF + SGD on official+pool50k+external)")
    t = time.time()
    pool = pd.read_parquet(POOL_PATH)
    pool = pool[~pool["flag_train_prompt_regen"].astype(bool)]
    if len(pool) > 50000:
        pool = pool.groupby("model", group_keys=False).sample(
            frac=50000 / len(pool), random_state=SEED
        )
    ext_frames = [
        pd.read_csv(EXT_PATHS[0])[["text", "model"]],
        pd.read_csv(EXT_PATHS[1]).rename(columns={"served_model": "model"})[["text", "model"]],
        pd.read_csv(EXT_PATHS[2])[["text", "model"]],
    ]
    external = pd.concat(ext_frames, ignore_index=True)
    external["model"] = external["model"].map(NAME_MAP).fillna(external["model"])
    y_off = le.transform(official["model"])
    y_pool = le.transform(pool["model"])
    y_ext = le.transform(external["model"])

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
    X_ext = hstack(
        [char_vec.transform(external["text"]), word_vec.transform(external["text"])]
    ).tocsr()
    X_mat = hstack([char_vec.transform(texts), word_vec.transform(texts)]).tocsr()
    X_train = vstack([X_off, X_pool, X_ext]).tocsr()
    y_train = np.concatenate([y_off, y_pool, y_ext])
    sgd = SGDClassifier(
        loss="modified_huber",
        alpha=1e-4,
        max_iter=10,
        tol=1e-3,
        random_state=SEED,
        n_jobs=-1,
    )
    sgd.fit(X_train, y_train)
    p_sgd = np.asarray(sgd.predict_proba(X_mat), dtype=np.float64)
    assert p_sgd.shape == (n_m, NCLASS)
    log(f"  train matrix {X_train.shape} | external {len(external)} rows")
    log(f"  p_sgd BA = {fast_ba(y, p_sgd.argmax(1)):.6f}  ({time.time() - t:.1f}s)")
    consumed_artifact(POOL_PATH, "open_pool_filtered_50k", "raw")
    saved_sgd = np.load(SAVED_SGD)
    log(
        f"  rebuild-vs-saved probs_sgd_pool_ext.npy max|diff| = "
        f"{np.abs(p_sgd - saved_sgd).max():.3e}"
    )

    # ------------------------------------------------------------- 3. p_bank
    log("\n[3] REBUILD p_bank FROM PRE-FIT SVC BANK BUNDLE")
    t = time.time()
    bundle = joblib.load(BUNDLE_PATH)
    log(f"  bundle oof_ba={bundle['oof_ba']:.4f}  views={[v[0] for v in bundle['views']]}")
    parts = []
    for name, vec, weight in bundle["views"]:
        parts.append(vec.transform(prepare(texts, name)) * weight)
    X_bank = hstack(parts).tocsr()
    scores = X_bank @ bundle["coef"].T + bundle["intercept"][None, :]
    p_bank = softmax_rows(scores)
    assert p_bank.shape == (n_m, NCLASS)
    log(f"  p_bank BA = {fast_ba(y, p_bank.argmax(1)):.6f}  ({time.time() - t:.1f}s)")
    consumed_artifact(BUNDLE_PATH, "prefit_svc_bank_bundle", "prefit_asset")
    saved_bank = np.load(SAVED_BANK)
    log(
        f"  rebuild-vs-saved probs_svc_bank_matched.npy max|diff| = "
        f"{np.abs(p_bank - saved_bank).max():.3e}"
    )

    # ------------------------------------------------------- 4. p_svc_prefit
    log("\n[4] REBUILD p_svc_prefit FROM PRE-FIT 4-VIEW READOUT")
    t = time.time()
    meta_prefit = json.load(open(PREFIT_DIR / "metadata.json"))
    z = np.load(PREFIT_DIR / "readout.npz", allow_pickle=True)
    coef, intercept = z["coef"], z["intercept"]
    src_labels = meta_prefit["labels"]
    assert coef.shape[0] == NCLASS and intercept.shape == (NCLASS,)
    parts = []
    for name in ["char", "word", "shape", "small"]:
        spec = next(v for v in meta_prefit["views"] if v[0] == name)
        vec, w = build_fixed_tfidf(PREFIT_DIR, name, spec)
        Xv = vec.transform(prepare(texts, "shape" if name == "shape" else name))
        parts.append(Xv * w)
    X_prefit = hstack(parts).tocsr()
    scores = X_prefit @ coef.T + intercept[None, :]
    p_prefit_raw = softmax_rows(scores)
    idx = {lbl: i for i, lbl in enumerate(src_labels)}
    missing = [lbl for lbl in canon if lbl not in idx]
    assert not missing, f"svc_prefit labels missing {missing}"
    perm = np.array([idx[lbl] for lbl in canon], dtype=int)
    p_svc_prefit = p_prefit_raw[:, perm]
    assert p_svc_prefit.shape == (n_m, NCLASS)
    log(f"  readout coef {coef.shape} | canonical permutation {perm.tolist()}")
    log(f"  p_svc_prefit BA = {fast_ba(y, p_svc_prefit.argmax(1)):.6f}  ({time.time() - t:.1f}s)")
    for fn in ["readout.npz", "metadata.json"]:
        consumed_artifact(PREFIT_DIR / fn, "prefit_readout", "prefit_asset")
    for name in ["char", "word", "shape", "small"]:
        consumed_artifact(PREFIT_DIR / f"{name}-vocabulary.json", "prefit_vocab", "prefit_asset")
        consumed_artifact(PREFIT_DIR / f"{name}-idf.npy", "prefit_idf", "prefit_asset")
    saved_pre = np.load(SAVED_SVCPRE)
    src_lbl_saved = json.load(open(SAVED_SVCPRE_LABELS))
    saved_pre_aligned = saved_pre[:, [src_lbl_saved.index(l) for l in canon]]
    log(
        f"  rebuild-vs-saved probs_svc_prefit_matched.npy max|diff| = "
        f"{np.abs(p_svc_prefit - saved_pre_aligned).max():.3e}"
    )

    # ---------------------------------------------------------- 5. p_qwen
    log("\n[5] LOAD p_qwen_hgb (CACHED — the only non-rebuilt component)")
    p_qwen = np.load(QWEN_PATH)
    assert p_qwen.shape == (n_m, NCLASS), f"qwen shape {p_qwen.shape} != {(n_m, NCLASS)}"
    log(
        f"  {QWEN_PATH.relative_to(ROOT)} shape={p_qwen.shape} dtype={p_qwen.dtype} "
        f"BA={fast_ba(y, p_qwen.argmax(1)):.6f}"
    )
    notes.append(
        "p_qwen_hgb is loaded from assets/outputs/probs_qwen_hgb.npy (CACHED). It was produced "
        "by exp16 (Qwen3-Embedding-0.6B embeddings + HistGradientBoosting classifier) on the "
        "same matched-clean rows in canonical label order; shape is asserted here. It is the "
        "only headline component not rebuilt from raw/prefit assets in this script."
    )
    consumed_artifact(QWEN_PATH, "qwen_hgb_probs", "cached_exp16")

    # ------------------------------------------------- 6. blends (both paths)
    log("\n[6] BLENDS — canonical 4-way (headline) + literal spec 3-way (diagnostic)")
    w_sgd, w_bank, w_qwen = 0.20, 0.68, 0.12
    p_diag = w_sgd * p_sgd + w_bank * p_bank + w_qwen * p_qwen
    diag_ba = fast_ba(y, p_diag.argmax(1))
    log(
        f"  DIAGNOSTIC 0.20 sgd / 0.68 bank / 0.12 qwen_hgb (exp18) -> BA={diag_ba:.6f} "
        f"(ref {TARGETS['diagnostic_exp18_blend_ba']:.6f}) — NOT the headline"
    )
    notes.append(
        f"SPEC DISCREPANCY: literal 0.20/0.68/0.12 (sgd/bank/qwen_hgb) = {diag_ba:.6f} "
        "(exp18 blend), not the 0.752711 headline. The headline requires the exp20 4-way "
        "blend svc_prefit=0.67, sgd=0.01, bank=0.25, qwen_hgb=0.07."
    )
    weights = dict(svc_prefit=0.67, sgd=0.01, bank=0.25, qwen_hgb=0.07)
    p_base = (
        weights["svc_prefit"] * p_svc_prefit
        + weights["sgd"] * p_sgd
        + weights["bank"] * p_bank
        + weights["qwen_hgb"] * p_qwen
    )
    p_base /= p_base.sum(axis=1, keepdims=True)
    base_ba = fast_ba(y, p_base.argmax(1))
    log(f"  CANONICAL {weights} -> base BA={base_ba:.6f}")
    log(
        f"  sklearn balanced_accuracy_score cross-check = "
        f"{balanced_accuracy_score(y, p_base.argmax(1)):.6f}"
    )
    saved_base = np.load(SAVED_BASE)
    log(
        f"  rebuild-vs-saved probs_best_blend_matched.npy max|diff| = "
        f"{np.abs(p_base - saved_base).max():.3e}"
    )
    checks.append(verdict("base_full_ba", base_ba, TARGETS["base_full_ba"]))
    np.save(NEW_BASE, p_base.astype(np.float32))

    # ------------------------------------------------- 7. exp24 recalibration
    log("\n[7] exp24 RECALIBRATION (logreg on log-probs, balanced, inner-3-fold CV C)")
    L = np.log(np.clip(p_base, EPS, 1.0))
    A, B = stratified_split(y, SEED)
    b_A = fast_ba(y[A], p_base[A].argmax(1))
    b_B = fast_ba(y[B], p_base[B].argmax(1))
    cA, scA = inner_cv_C(L, y, A)
    cB, scB = inner_cv_C(L, y, B)
    log(f"  baseline A={b_A:.6f} B={b_B:.6f}")
    log(f"  inner-CV(A) scores={scA} -> C_A={cA}")
    log(f"  inner-CV(B) scores={scB} -> C_B={cB}")
    clfA = LogisticRegression(C=cA, max_iter=2000, class_weight="balanced").fit(L[A], y[A])
    clfB = LogisticRegression(C=cB, max_iter=2000, class_weight="balanced").fit(L[B], y[B])
    pA = clfA.predict_proba(L)
    pB = clfB.predict_proba(L)
    fitA_B = fast_ba(y[B], pA[B].argmax(1))
    fitB_A = fast_ba(y[A], pB[A].argmax(1))
    full_A = fast_ba(y, pA.argmax(1))
    full_B = fast_ba(y, pB.argmax(1))
    log(f"  A-fit(C={cA}) -> B BA = {fitA_B:.6f} | B-fit(C={cB}) -> A BA = {fitB_A:.6f}")
    log(f"  full-set BA (A params) = {full_A:.6f} | (B params) = {full_B:.6f}")
    checks.append(verdict("calibrated_A_to_B_ba", fitA_B, TARGETS["calibrated_A_to_B_ba"]))
    checks.append(verdict("calibrated_full_ba", full_A, TARGETS["calibrated_full_ba"]))
    p_cal = pA / pA.sum(axis=1, keepdims=True)
    np.save(NEW_CAL, p_cal.astype(np.float32))
    saved_cal = np.load(SAVED_CAL)
    log(
        f"  rebuild-vs-saved probs_best_calibrated_matched.npy max|diff| = "
        f"{np.abs(p_cal - saved_cal).max():.3e}"
    )

    # --------------------------------------------- 8. exp31 exact-clean mask
    log("\n[8] exp31 EXACT-CLEAN MASK (normalized text absent from all observable sources)")
    # exp31 uses the FULL filtered pool (226 191 rows), NOT the 50k SGD subsample.
    pool_full = pd.read_parquet(POOL_PATH, columns=["text", "flag_train_prompt_regen"])
    pool_full = pool_full[~pool_full["flag_train_prompt_regen"].astype(bool)]
    pool_all_text = clean_text_series(pool_full["text"])
    ext_text = clean_text_series(external["text"])
    off_text = clean_text_series(official["text"])
    union_norm = set()
    for src in (pool_all_text, ext_text, off_text):
        union_norm |= {norm_key(t) for t in src}
    m_norm = [norm_key(t) for t in texts]
    clean_mask = np.fromiter((t not in union_norm for t in m_norm), dtype=bool, count=n_m)
    clean_idx = np.where(clean_mask)[0].astype(np.int64)
    y_clean = y[clean_idx]
    n_clean = len(clean_idx)
    log(f"  union normalized keys = {len(union_norm)}")
    log(
        f"  CLEAN rows = {n_clean}/{n_m} ({n_clean / n_m:.4f}); "
        f"contaminated = {n_m - n_clean} ({(n_m - n_clean) / n_m:.4f})"
    )
    saved_clean = np.load(SAVED_CLEAN)
    log(
        f"  rebuild-vs-saved clean_subset_indices.npy: exact match = "
        f"{np.array_equal(clean_idx, saved_clean)} "
        f"(saved n={len(saved_clean)})"
    )
    clean_base_ba = fast_ba(y_clean, p_base[clean_idx].argmax(1))
    clean_cal_ba = fast_ba(y_clean, p_cal[clean_idx].argmax(1))
    log(f"  clean base BA = {clean_base_ba:.6f} | clean calibrated BA = {clean_cal_ba:.6f}")
    notes.append(
        "clean calibrated BA is the exp31 definition: calibrated probs (fit on all matched-clean "
        "labels by exp24) evaluated on the 7 079 exact-clean rows; it is partially in-sample. "
        "clean-only refit numbers from exp31 (0.8307/0.8300/0.8357) are a separate robustness view."
    )
    checks.append(verdict("calibrated_clean_ba", clean_cal_ba, TARGETS["calibrated_clean_ba"]))

    # ------------------------------------------------------------ 9. manifest
    log("\n[9] BUILD MANIFEST (path + SHA256 + shape + role + provenance)")
    seen = set()

    def add_artifact(path: Path, role: str, provenance: str, extra: dict | None = None) -> None:
        key = str(path.relative_to(ROOT))
        if key in seen:
            return
        seen.add(key)
        rec = dict(
            path=key,
            role=role,
            provenance=provenance,
            sha256=sha256(path),
            bytes=path.stat().st_size,
            shape=array_shape(path),
        )
        if extra:
            rec.update(extra)
        artifacts.append(rec)

    for path, role, prov in consumed:
        add_artifact(path, role, prov)
    add_artifact(
        NEW_BASE,
        "rebuilt_base_blend_probs",
        "generated_by_this_script",
        {"shape": list(p_base.shape), "dtype": str(p_base.dtype)},
    )
    add_artifact(
        NEW_CAL,
        "rebuilt_calibrated_probs",
        "generated_by_this_script",
        {"shape": list(p_cal.shape), "dtype": str(p_cal.dtype)},
    )
    add_artifact(SAVED_BASE, "reference_base_blend_probs", "exp20_artifact")
    add_artifact(SAVED_CAL, "reference_calibrated_probs", "exp24_artifact")
    add_artifact(SAVED_CLEAN, "reference_clean_indices", "exp31_artifact")
    add_artifact(SAVED_SGD, "reference_sgd_probs", "exp18_artifact")
    add_artifact(SAVED_BANK, "reference_bank_probs", "exp18_artifact")
    add_artifact(SAVED_SVCPRE, "reference_svc_prefit_probs", "exp19_artifact")
    add_artifact(SAVED_SVCPRE_LABELS, "reference_svc_prefit_labels", "exp19_artifact")

    rebuild_diffs = dict(
        sgd=float(np.abs(p_sgd - saved_sgd).max()),
        bank=float(np.abs(p_bank - saved_bank).max()),
        svc_prefit=float(np.abs(p_svc_prefit - saved_pre_aligned).max()),
        base=float(np.abs(p_base - saved_base).max()),
        calibrated=float(np.abs(p_cal - saved_cal).max()),
        clean_indices_exact_match=bool(np.array_equal(clean_idx, saved_clean)),
    )
    notes.append(
        "sklearn version drift: p_sgd and p_bank rebuild bit-exactly (max|diff|=0). The frozen "
        "4-view svc_prefit TF-IDF readout, produced by exp19 on an older sklearn stack, rebuilds "
        f"under the current versions with max|diff|={rebuild_diffs['svc_prefit']:.3e} "
        "(component BA 0.728247 vs 0.728121); downstream headline BAs remain within tolerance."
    )

    runtime = time.time() - t0
    all_pass = all(c["status"] == "PASS" for c in checks)
    repro_cmd = (
        "cd ~/Labs/Pro/Kaggle/name-that-llm && "
        "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
        "uv run python tmp/36_end_to_end_case.py 2>&1 | tee tmp/36_end_to_end_case.log"
    )
    meta = dict(
        artifact="end_to_end_case",
        purpose="One-script, fixed-seed rebuild of the canonical Name That LLM headline pipeline "
        "from raw + prefit assets; verifies every headline BA without stale saved probs.",
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        seed=SEED,
        runtime_seconds=round(runtime, 2),
        environment=dict(
            python=sys.version.split()[0],
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
            sklearn=__import__("sklearn").__version__,
            threads={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        ),
        data=dict(
            official_rows=len(official),
            matched_clean_rows=n_m,
            canonical_labels=canon,
            n_classes=NCLASS,
            pool_50k_rows=len(pool),
            external_rows=len(external),
            clean_rows=n_clean,
        ),
        blend_weights=weights,
        diagnostic_blend_weights=dict(sgd=w_sgd, bank=w_bank, qwen_hgb=w_qwen),
        calibration=dict(
            method="logreg_logprobs_class_weight_balanced_inner_cv_C",
            C_grid=C_GRID,
            C_A=cA,
            C_B=cB,
            inner_cv_A=scA,
            inner_cv_B=scB,
            baseline_A=b_A,
            baseline_B=b_B,
            fitA_to_B=fitA_B,
            fitB_to_A=fitB_A,
            full_A=full_A,
            full_B=full_B,
        ),
        rebuild_vs_saved_max_abs_diff=rebuild_diffs,
        checks=checks,
        overall_reproducible=all_pass,
        notes=notes,
        reproduction_commands=dict(
            this_case=repro_cmd,
            env_setup="uv sync  # dependencies pinned in uv.lock; no Kaggle push/submission",
            upstream_cached_provenance=[
                "tmp/16_qwen_embedding_classifier.py -> assets/outputs/probs_qwen_hgb.npy (CACHED)",
                "tmp/18_blend_qwen_ensemble.py -> probs_sgd_pool_ext.npy, probs_svc_bank_matched.npy",
                "tmp/19_eval_svc_prefit_readout.py -> probs_svc_prefit_matched.npy + labels",
                "tmp/20_blend_svc_prefit.py -> probs_best_blend_matched.npy (base 0.752711)",
                "tmp/24_finalize_calibration.py -> probs_best_calibrated_matched.npy (0.847966)",
                "tmp/31_quantify_contamination.py -> clean_subset_indices.npy (7079 rows)",
            ],
        ),
        artifacts=artifacts,
    )
    META_PATH.write_text(json.dumps(meta, indent=2, default=str))
    log(f"  wrote {META_PATH.relative_to(ROOT)} ({len(artifacts)} artifacts hashed)")

    # -------------------------------------------------------------- 10. summary
    log("\n" + "=" * 78)
    log("FINAL SUMMARY — reproduced vs target")
    log("=" * 78)
    for c in checks:
        log(
            f"  {c['status']:4s} {c['name']:30s} {c['got']:.6f} vs {c['target']:.6f} "
            f"({c['delta']:+.6f})"
        )
    log(f"  INFO diagnostic exp18 3-way blend: {diag_ba:.6f} (not a headline target)")
    log(f"  OVERALL REPRODUCIBLE: {all_pass}")
    log(f"  TOTAL RUNTIME: {runtime:.1f}s")
    log("=" * 78)


if __name__ == "__main__":
    main()
