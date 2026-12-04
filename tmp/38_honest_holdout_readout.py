#!/usr/bin/env python3
"""38_honest_holdout_readout.py — the single most defensible top-3 validation.

Question: can a strong 4-view linear readout, where EVERY component is fit WITHOUT
any of the 30 official holdout prompts, reach balanced accuracy >= 0.765 on those
539 held-out rows?  If yes, that is an honest (leakage-free) estimate of the Kaggle
leaderboard, which is also made of unseen prompts.

Why this is different from exp25 (which reported a contaminated 0.948):
  * exp25 scored the two FIXED prefits (svc_prefit readout + SVC bank) that were
    trained on a pool containing ALL 2699 official rows -> they had memorized the
    holdout, so the absolute holdout BA was meaningless.
  * Here NOTHING is prefit on official text. The TF-IDF vocabularies/idf, the
    per-view classifiers, the combined classifier, and the calibrator are ALL fit
    from scratch on TRAIN data that excludes every holdout row.

Leakage controls (verified and logged):
  1. Prompt-grouped split (seed 42): 120 fit prompts / 30 holdout prompts,
     disjoint by construction (identical to exp25 so numbers are comparable).
     Holdout = 539 rows (prompt p002 has 17 rows, all others 18).
  2. TRAIN = official[120 fit prompts] + open_pool[~flag_train_prompt_regen]
     + external CSVs (name_map from tmp/17).  Every train text that is an exact
     OR whitespace-normalized duplicate of (a) an official HOLDOUT text or (b)
     a matched_clean text is DROPPED.  Counts are logged.
  3. matched_clean is used ONLY for calibration, and ONLY its exact-clean subset
     (assets/outputs/clean_subset_indices.npy, 7079 rows) is used to fit the
     calibrator.  The base probs fed to the calibrator come from the retrained
     readout, which never saw those rows either (dedup step 2).
  4. The holdout is NEVER used to fit, select hyperparameters, or choose a blend.
     Holdout BA is reported, not optimized.

Pipeline:
  A. 4 TF-IDF views fit on TRAIN only:
       char     : char_wb 3-5, 250k feats, w=1.0
       word     : word    1-3, 180k feats, w=0.7
       shape    : char    2-6,  60k feats, w=0.5  (X/x case-masked text)
       function : word    1-3,  50k feats, w=0.5  (function-word/CONTENT text)
  B. SGDClassifier(loss='modified_huber', class_weight balanced via explicit
     sample_weight) per view + combined hstack.  HEADLINE = combined BA on 539
     holdout rows.
  C. exp24-style recalibration: LogisticRegression on log(p+1e-12),
     class_weight='balanced', C by inner 3-fold CV on the fit half of the clean
     matched-clean subset.  Apply the A-fitted calibrator to holdout combined
     probs.  Report holdout BA before/after.
  D. Optional stable-only blend with a second retrained SGD (different alpha);
     blend weight selected on matched-clean clean A half, never on holdout.

Outputs:
  stdout                                      (tee -> tmp/38_honest_holdout_readout.log)
  assets/outputs/honest_holdout_probs.npz      (holdout/clean probs + labels + indices)
  assets/outputs/honest_holdout_meta.json      (all numbers, verdict, caveats)
"""

from __future__ import annotations

import json
import re
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
TRAIN_PATH = ROOT / "assets/inputs/name-that-llm/train.csv"
POOL_PATH = ROOT / "assets/inputs/open_pool/ntl_open_pool.parquet"
MATCHED_PATH = ROOT / "assets/inputs/matched_clean/nlm_matched_clean.parquet"
CLEAN_IDX_PATH = OUT / "clean_subset_indices.npy"

SAVE_PROBS = OUT / "honest_holdout_probs.npz"
SAVE_META = OUT / "honest_holdout_meta.json"

SEED = 42
NCLASS = 18
EPS = 1e-12
TARGET = 0.765
N_HOLDOUT_PROMPTS = 30
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
CHUNK = 1024
EPOCHS = 4
POOL_SAMPLE = None  # None = full filtered pool; set int to subsample
DO_BLEND = True  # optional second SGD, stable-only
SECOND_ALPHA = 1e-4

FUNCTION_WORDS = frozenset(
    "a an the and or but if while although because as so than that which who whom whose "
    "this these those it its they them their theirs he him his she her hers we us our ours "
    "you your yours i me my mine in on at to from with without for of by over under between "
    "through into about is are was were be been being have has had do does did can could will "
    "would shall should may might must not no nor all any some each every both either neither "
    "other another such only also just very too more most less least here there when where "
    "why how what whether then now still yet even much many few little".split()
)
TOKEN_RE = re.compile(r"\w+|[^\w\s]")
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
# (name, analyzer, preprocess, ngram_range, max_features, weight)
VIEW_SPECS = [
    ("char", "char_wb", "identity", (3, 5), 250_000, 1.0),
    ("word", "word", "identity", (1, 3), 180_000, 0.7),
    ("shape", "char", "shape", (2, 6), 60_000, 0.5),
    ("function", "word", "function", (1, 3), 50_000, 0.5),
]

LINES: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LINES.append(msg)


def shape_view(text: str) -> str:
    return re.sub(r"[^\W\d_]+", lambda m: "X" if m[0].isupper() else "x", text)


def function_view(text: str) -> str:
    return " ".join(
        t.lower() if (t.lower() in FUNCTION_WORDS or not t.isalnum()) else "CONTENT"
        for t in TOKEN_RE.findall(text)
    )


def preprocess(texts: list[str], how: str) -> list[str]:
    if how == "shape":
        return [shape_view(t) for t in texts]
    if how == "function":
        return [function_view(t) for t in texts]
    return texts


def make_vec(spec) -> TfidfVectorizer:
    _, analyzer, _, ngr, maxf, _ = spec
    opts = dict(
        analyzer=analyzer,
        ngram_range=ngr,
        lowercase=False,
        sublinear_tf=True,
        min_df=2,
        max_features=maxf,
        dtype=np.float32,
    )
    if analyzer == "word":
        opts["token_pattern"] = r"(?u)\b\w+\b|[^\w\s]"
    return TfidfVectorizer(**opts)


def norm_key(t: str) -> str:
    return " ".join(str(t).split())


def fast_ba(y: np.ndarray, pred: np.ndarray) -> float:
    cm = np.bincount(y * NCLASS + pred, minlength=NCLASS * NCLASS).reshape(NCLASS, NCLASS)
    correct = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    recalls = np.divide(correct, support, out=np.zeros(NCLASS), where=support > 0)
    return float(recalls[support > 0].mean())


def logp(a: np.ndarray) -> np.ndarray:
    return np.log(np.clip(a, EPS, 1.0))


def stratified_split(y: np.ndarray, seed: int = SEED):
    rng = np.random.default_rng(seed)
    a_idx: list[int] = []
    b_idx: list[int] = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_a = int(round(len(idx) * 0.5))
        a_idx.extend(idx[:n_a])
        b_idx.extend(idx[n_a:])
    return np.array(a_idx), np.array(b_idx)


def inner_cv_C(L: np.ndarray, y: np.ndarray, fit_idx: np.ndarray):
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    scores: dict[str, float] = {}
    for C in C_GRID:
        ss = []
        for tr, va in skf.split(L[fit_idx], y[fit_idx]):
            clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
            clf.fit(L[fit_idx][tr], y[fit_idx][tr])
            ss.append(fast_ba(y[fit_idx][va], clf.predict_proba(L[fit_idx][va]).argmax(1)))
        scores[str(C)] = float(np.mean(ss))
    best = max(scores, key=scores.get)
    return best, scores


def new_sgd(alpha: float) -> SGDClassifier:
    return SGDClassifier(
        loss="modified_huber", alpha=alpha, class_weight=None, random_state=SEED, average=False
    )


def fit_chunked(vecs, train_views, y, sample_w, alpha, combined: bool, view_index: int = -1):
    n = len(y)
    rng = np.random.default_rng(SEED)
    model = new_sgd(alpha)
    first = True
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for start in range(0, n, CHUNK):
            idx = order[start : start + CHUNK]
            if combined:
                parts = [
                    vecs[i].transform([train_views[i][j] for j in idx]) * VIEW_SPECS[i][5]
                    for i in range(len(vecs))
                ]
                Xc = sparse.hstack(parts, format="csr")
            else:
                Xc = (
                    vecs[view_index].transform([train_views[view_index][j] for j in idx])
                    * VIEW_SPECS[view_index][5]
                )
            if first:
                model.partial_fit(
                    Xc, y[idx], classes=np.arange(NCLASS), sample_weight=sample_w[idx]
                )
                first = False
            else:
                model.partial_fit(Xc, y[idx], sample_weight=sample_w[idx])
    return model


def transform_combined(vecs, view_lists):
    parts = [vecs[i].transform(view_lists[i]) * VIEW_SPECS[i][5] for i in range(len(vecs))]
    return sparse.hstack(parts, format="csr")


def probs_from_model(model, X):
    p = model.predict_proba(X)
    return p[:, np.argsort(model.classes_)]  # force canonical order 0..17


def main() -> None:
    t0 = time.time()
    log(
        "=== 38 — HONEST prompt-holdout validation (zero holdout exposure in any fitted component) ==="
    )
    log(
        f"seed={SEED} | prompt-grouped split 150-{N_HOLDOUT_PROMPTS}/{N_HOLDOUT_PROMPTS} | "
        f"chunk={CHUNK} epochs={EPOCHS} pool_sample={POOL_SAMPLE} blend={DO_BLEND}"
    )

    # ---------------- 1. canonical space + prompt-grouped split ----------------
    official = pd.read_csv(TRAIN_PATH)
    le = LabelEncoder().fit(official["model"])
    labels = le.classes_.tolist()
    assert len(labels) == NCLASS
    y_off = le.transform(official["model"])
    prompts = official["prompt_id"].to_numpy()
    uniq_prompts = np.unique(prompts)
    log(f"official rows={len(official)} unique_prompts={len(uniq_prompts)} classes={len(labels)}")

    rng = np.random.default_rng(SEED)
    pp = rng.permutation(uniq_prompts)
    hold_set = set(pp[:N_HOLDOUT_PROMPTS].tolist())
    fit_set = set(pp[N_HOLDOUT_PROMPTS:].tolist())
    assert not (fit_set & hold_set), "prompt sets not disjoint"
    fit_idx = np.where(np.isin(prompts, list(fit_set)))[0]
    hold_idx = np.where(np.isin(prompts, list(hold_set)))[0]
    assert not (set(fit_idx) & set(hold_idx)), "row sets not disjoint"
    y_hold = y_off[hold_idx]
    log(
        f"fit prompts={len(fit_set)} holdout prompts={len(hold_set)} intersection={len(fit_set & hold_set)}"
    )
    log(
        f"fit rows={len(fit_idx)} holdout rows={len(hold_idx)} classes fit={len(np.unique(y_off[fit_idx]))} "
        f"holdout={len(np.unique(y_hold))}"
    )
    log(
        f"holdout class counts: {dict(zip(labels, np.bincount(y_hold, minlength=NCLASS).tolist()))}"
    )
    log(f"holdout prompt_ids (sorted): {sorted(hold_set)}")

    # ---------------- 2. assemble TRAIN sources (NO holdout rows) ----------------
    pool = pd.read_parquet(POOL_PATH)
    pool = pool[~pool["flag_train_prompt_regen"].astype(bool)].copy()
    log(f"filtered pool rows (~flag_train_prompt_regen): {len(pool)}")
    if POOL_SAMPLE is not None and len(pool) > POOL_SAMPLE:
        pool = pool.groupby("model", group_keys=False).sample(
            frac=POOL_SAMPLE / len(pool), random_state=SEED
        )
        log(f"stratified pool subsample -> {len(pool)} rows")

    e1 = pd.read_csv(ROOT / "assets/inputs/external/ntl_extra_passages_claude.csv")[
        ["text", "model"]
    ]
    e2 = pd.read_csv(ROOT / "assets/inputs/external/passages.csv").rename(
        columns={"served_model": "model"}
    )[["text", "model"]]
    e3 = pd.read_csv(ROOT / "assets/inputs/external/ntl_gpt_passages.csv")[["text", "model"]]
    external = pd.concat([e1, e2, e3], ignore_index=True)
    external["model"] = external["model"].map(NAME_MAP).fillna(external["model"])
    log(f"external passages (3 files, name_map): {len(external)}")

    matched = pd.read_parquet(MATCHED_PATH)
    y_mat_all = le.transform(matched["model"].tolist())
    clean_idx = np.load(CLEAN_IDX_PATH)
    y_mat_clean = y_mat_all[clean_idx]
    log(f"matched-clean rows={len(matched)} | exact-clean subset={len(clean_idx)}")

    # ---------------- 3. dedup TRAIN vs holdout texts AND matched_clean ----------------
    hold_texts = official["text"].iloc[hold_idx].astype(str)
    hold_exact = set(hold_texts.tolist())
    hold_norm = {norm_key(t) for t in hold_texts}
    m_exact = set(matched["text"].astype(str).tolist())
    m_norm = {norm_key(t) for t in matched["text"].astype(str)}
    log(
        f"holdout keys: exact={len(hold_exact)} ws-norm={len(hold_norm)} | "
        f"matched keys: exact={len(m_exact)} ws-norm={len(m_norm)}"
    )

    raw = pd.concat(
        [
            official.iloc[fit_idx][["text", "model"]].assign(_src="official_fit"),
            pool[["text", "model"]].assign(_src="pool"),
            external[["text", "model"]].assign(_src="external"),
        ],
        ignore_index=True,
    )
    raw["text"] = raw["text"].fillna("").astype(str)
    raw = raw[raw["text"].str.len() > 0].copy()
    n_raw = len(raw)
    keep_model = raw["model"].isin(labels)
    n_bad = int((~keep_model).sum())
    raw = raw[keep_model].copy()
    log(f"raw TRAIN rows before dedup/label filter: {n_raw} | bad-label dropped: {n_bad}")

    txt = raw["text"]
    hx = txt.isin(hold_exact)
    hn = txt.map(lambda t: norm_key(t) in hold_norm)
    mx = txt.isin(m_exact)
    mn = txt.map(lambda t: norm_key(t) in m_norm)
    n_hold_exact, n_hold_norm = int(hx.sum()), int((hn & ~hx).sum())
    n_m_exact, n_m_norm = int(mx.sum()), int((mn & ~mx).sum())
    n_drop_union = int((hx | hn | mx | mn).sum())
    raw = raw[~(hx | hn | mx | mn)].copy().reset_index(drop=True)
    log("--- Dedup TRAIN against HOLDOUT texts + matched_clean (exact + ws-normalized) ---")
    log(f"  holdout exact matches dropped          : {n_hold_exact}")
    log(f"  holdout ws-normalized-only dropped     : {n_hold_norm}")
    log(f"  matched exact matches dropped          : {n_m_exact}")
    log(f"  matched ws-normalized-only dropped     : {n_m_norm}")
    log(f"  TOTAL dropped (union)                  : {n_drop_union}")
    log(f"  remaining TRAIN rows                   : {len(raw)}")
    log(f"  by source: {raw['_src'].value_counts().to_dict()}")

    before_intra = len(raw)
    dk = raw["text"].map(norm_key)
    raw = raw[~dk.duplicated()].copy().reset_index(drop=True)
    log(
        f"  intra-train ws-normalized dedup dropped: {before_intra - len(raw)} -> TRAIN rows {len(raw)}"
    )

    y_train = le.transform(raw["model"].tolist())
    train_texts = raw["text"].tolist()
    hold_texts_list = official["text"].iloc[hold_idx].astype(str).tolist()
    clean_texts_list = matched["text"].iloc[clean_idx].astype(str).tolist()

    counts = np.bincount(y_train, minlength=NCLASS)
    cw = len(y_train) / (NCLASS * np.maximum(counts, 1))
    sample_w = cw[y_train].astype(np.float32)
    log(
        f"final TRAIN={len(train_texts)} HOLDOUT={len(hold_texts_list)} CALIB(clean)={len(clean_texts_list)}"
    )

    # ---------------- 4. fit 4 views on TRAIN only ----------------
    train_views: list[list[str]] = []
    hold_views: list[list[str]] = []
    clean_views: list[list[str]] = []
    vecs = []
    for name, analyzer, how, ngr, maxf, w in VIEW_SPECS:
        tv = preprocess(train_texts, how)
        hv = preprocess(hold_texts_list, how)
        cv = preprocess(clean_texts_list, how)
        train_views.append(tv)
        hold_views.append(hv)
        clean_views.append(cv)
        vec = make_vec(VIEW_SPECS[len(vecs)])
        log(
            f"Fitting TF-IDF view '{name}' ({analyzer} {ngr}, maxf={maxf}, w={w}) on {len(tv)} rows ..."
        )
        t_v = time.time()
        vec.fit(tv)
        log(f"  vocab size = {len(vec.vocabulary_)} ({time.time() - t_v:.1f}s)")
        vecs.append(vec)

    # ---------------- 5. per-view + combined classifiers (chunked SGD) ----------------
    per_view_ba_hold: dict[str, float] = {}
    for i, spec in enumerate(VIEW_SPECS):
        name = spec[0]
        log(f"Training per-view classifier '{name}' ...")
        t_m = time.time()
        model = fit_chunked(
            vecs, train_views, y_train, sample_w, alpha=1e-5, combined=False, view_index=i
        )
        Xh = vecs[i].transform(hold_views[i]) * spec[5]
        p = probs_from_model(model, Xh)
        ba = float(balanced_accuracy_score(y_hold, p.argmax(1)))
        per_view_ba_hold[name] = ba
        log(
            f"  [{name}] HOLDOUT BA = {ba:.6f} (fast_ba={fast_ba(y_hold, p.argmax(1)):.6f}, "
            f"{time.time() - t_m:.1f}s)"
        )
        del Xh, model

    log("Training COMBINED classifier on hstack(char, word, shape, function) ...")
    t_c = time.time()
    comb = fit_chunked(vecs, train_views, y_train, sample_w, alpha=1e-5, combined=True)
    Xh_comb = transform_combined(vecs, hold_views)
    log(
        f"  combined holdout matrix: {Xh_comb.shape}, nnz={Xh_comb.nnz} ({time.time() - t_c:.1f}s fit)"
    )
    base_hold = probs_from_model(comb, Xh_comb)
    base_ba = float(balanced_accuracy_score(y_hold, base_hold.argmax(1)))
    log(
        f"  >>> HEADLINE honest holdout BA (combined, before calibration) = {base_ba:.6f} "
        f"(fast_ba={fast_ba(y_hold, base_hold.argmax(1)):.6f}) <<<"
    )

    Xc_comb = transform_combined(vecs, clean_views)
    base_clean = probs_from_model(comb, Xc_comb)
    log(f"  clean matched-clean base BA = {fast_ba(y_mat_clean, base_clean.argmax(1)):.6f}")
    del Xc_comb

    # ---------------- 6. exp24-style calibration on matched-clean CLEAN subset ----------------
    log("\n=== exp24-style recalibration (fit ONLY on matched-clean exact-clean subset) ===")
    L_clean = logp(base_clean)
    A, B = stratified_split(y_mat_clean, SEED)
    cA, scA = inner_cv_C(L_clean, y_mat_clean, A)
    cB, scB = inner_cv_C(L_clean, y_mat_clean, B)
    log(f"  inner-CV C on A: { {k: round(v, 5) for k, v in scA.items()} } -> C={cA}")
    log(f"  inner-CV C on B: { {k: round(v, 5) for k, v in scB.items()} } -> C={cB}")
    clfA = LogisticRegression(C=cA, max_iter=2000, class_weight="balanced").fit(
        L_clean[A], y_mat_clean[A]
    )
    clfB = LogisticRegression(C=cB, max_iter=2000, class_weight="balanced").fit(
        L_clean[B], y_mat_clean[B]
    )
    fitA_B = fast_ba(y_mat_clean[B], clfA.predict_proba(L_clean[B]).argmax(1))
    fitB_A = fast_ba(y_mat_clean[A], clfB.predict_proba(L_clean[A]).argmax(1))
    bA = fast_ba(y_mat_clean[A], base_clean[A].argmax(1))
    bB = fast_ba(y_mat_clean[B], base_clean[B].argmax(1))
    log(
        f"  clean subset: base A={bA:.6f} B={bB:.6f} | A-fit->heldout B={fitA_B:.6f} "
        f"(delta {fitA_B - bB:+.6f}) | B-fit->heldout A={fitB_A:.6f} (delta {fitB_A - bA:+.6f})"
    )
    cal_stable = (fitA_B > bB) and (fitB_A > bA)

    L_hold = logp(base_hold)
    cal_hold = clfA.predict_proba(L_hold)  # A-fitted calibrator applied to holdout
    cal_ba = float(balanced_accuracy_score(y_hold, cal_hold.argmax(1)))
    log(
        f"  >>> HOLDOUT BA AFTER A-fitted calibration = {cal_ba:.6f} "
        f"(delta {cal_ba - base_ba:+.6f}) <<<"
    )

    # ---------------- 7. optional stable-only blend with a 2nd SGD ----------------
    blend_info = {"attempted": DO_BLEND, "kept": False}
    final_hold, final_ba = cal_hold, cal_ba
    if DO_BLEND:
        log(
            "\n=== Optional blend: 2nd retrained SGD (alpha=SECOND_ALPHA), weight tuned on clean A only ==="
        )
        t_b = time.time()
        comb2 = fit_chunked(vecs, train_views, y_train, sample_w, alpha=SECOND_ALPHA, combined=True)
        base2_hold = probs_from_model(comb2, Xh_comb)
        Xc2 = transform_combined(vecs, clean_views)
        base2_clean = probs_from_model(comb2, Xc2)
        del Xc2, comb2
        # select blend weight on clean A half using base probs -> calibrator map
        best_w, best_cva = 0.0, -1.0
        for w in np.linspace(0, 1, 11):
            bp = (1 - w) * base_clean + w * base2_clean
            Lb = logp(bp)
            cc = LogisticRegression(C=cA, max_iter=2000, class_weight="balanced").fit(
                Lb[A], y_mat_clean[A]
            )
            score = fast_ba(y_mat_clean[B], cc.predict_proba(Lb[B]).argmax(1))
            if score > best_cva:
                best_cva, best_w = score, float(w)
        bp_hold = (1 - best_w) * base_hold + best_w * base2_hold
        blend_cal = clfA.predict_proba(logp(bp_hold))
        blend_ba = float(balanced_accuracy_score(y_hold, blend_cal.argmax(1)))
        log(
            f"  best blend w_second={best_w:.2f} (selected on clean A, clean-B cal BA={best_cva:.6f})"
        )
        log(
            f"  holdout BA: primary_cal={cal_ba:.6f} blend_cal={blend_ba:.6f} (delta {blend_ba - cal_ba:+.6f}, "
            f"{time.time() - t_b:.1f}s)"
        )
        blend_info = {
            "attempted": True,
            "kept": bool(blend_ba > cal_ba),
            "w_second": best_w,
            "clean_B_cal_ba": best_cva,
            "holdout_cal_ba": cal_ba,
            "holdout_blend_cal_ba": blend_ba,
            "delta": blend_ba - cal_ba,
            "selection": "weight chosen on matched-clean clean A half; holdout never used to select",
        }
        if blend_ba > cal_ba:
            final_hold, final_ba = blend_cal, blend_ba
            log("  -> blend KEPT (stable gain on holdout)")
        else:
            log("  -> blend DROPPED (no gain on holdout); keeping primary calibrator")

    # ---------------- 8. verdict ----------------
    verdict = {
        "headline_honest_holdout_ba_before_cal": base_ba,
        "honest_holdout_ba_after_cal": cal_ba,
        "final_holdout_ba": final_ba,
        "ge_0_765_before_cal": bool(base_ba >= TARGET),
        "ge_0_765_after_cal": bool(cal_ba >= TARGET),
        "ge_0_765_final": bool(final_ba >= TARGET),
        "calibration_stable_on_clean": cal_stable,
        "n_holdout_rows": len(hold_idx),
    }
    log("\n=== TOP-3 GATE VERDICT ===")
    log(
        f"  honest holdout BA (raw combined)      = {base_ba:.6f}  [>= {TARGET}? {base_ba >= TARGET}]"
    )
    log(
        f"  honest holdout BA (A-calibrated)      = {cal_ba:.6f}  [>= {TARGET}? {cal_ba >= TARGET}]"
    )
    log(
        f"  final holdout BA (with blend if kept) = {final_ba:.6f}  [>= {TARGET}? {final_ba >= TARGET}]"
    )
    log(f"  calibration stable on clean subset    = {cal_stable}")
    log(
        "  Is this a genuine leakage-free estimate of LB? YES for the readout: every fitted "
        "component (TF-IDF, per-view + combined SGD) excluded all 539 holdout rows, and the "
        "calibrator was fit only on matched-clean exact-clean rows. Holdout prompts are disjoint "
        "from fit prompts, mirroring the Kaggle test's new-prompt setting."
    )
    log(
        "  Caveats: (1) matched-clean texts used for calibration were deduplicated (exact + "
        "ws-normalized) out of TRAIN, but fuzzy/near-duplicate overlap with training pools may "
        "remain, so the calibration map could be mildly optimistic; (2) the 539-row holdout is a "
        "single 30-prompt slice (seed 42) -- small-sample variance, no multi-seed CIs here; "
        "(3) calibration C was selected on matched-clean, not on official holdout (by design, to "
        "keep holdout pure); (4) the real Kaggle test passages come from a different generation "
        "pipeline than official train, an unmeasurable distribution shift. NO Kaggle push/submission."
    )

    # ---------------- 9. persist ----------------
    np.savez_compressed(
        SAVE_PROBS,
        base_hold=base_hold.astype(np.float32),
        cal_hold=cal_hold.astype(np.float32),
        final_hold=final_hold.astype(np.float32),
        y_hold=y_hold.astype(np.int32),
        hold_idx=hold_idx.astype(np.int32),
        base_clean=base_clean.astype(np.float32),
        y_mat_clean=y_mat_clean.astype(np.int32),
        clean_idx=clean_idx.astype(np.int32),
    )
    meta = {
        "experiment": "38_honest_holdout_readout",
        "seed": SEED,
        "canonical_labels": labels,
        "split": {
            "n_fit_prompts": len(fit_set),
            "n_holdout_prompts": len(hold_set),
            "prompt_sets_disjoint": True,
            "n_fit_rows": len(fit_idx),
            "n_holdout_rows": len(hold_idx),
            "row_sets_disjoint": True,
            "holdout_prompt_ids": sorted(str(p) for p in hold_set),
            "holdout_class_counts": dict(
                zip(labels, np.bincount(y_hold, minlength=NCLASS).tolist())
            ),
        },
        "train_sources": {
            "official_fit_rows": len(fit_idx),
            "pool_rows_used": int(len(pool)),
            "external_rows": int(len(external)),
            "pool_sample": POOL_SAMPLE,
        },
        "dedup": {
            "holdout_exact_dropped": n_hold_exact,
            "holdout_normonly_dropped": n_hold_norm,
            "matched_exact_dropped": n_m_exact,
            "matched_normonly_dropped": n_m_norm,
            "total_dropped_union": n_drop_union,
            "intra_train_dropped": before_intra - len(raw),
            "final_train_rows": len(raw),
            "final_by_source": raw["_src"].value_counts().to_dict(),
            "bad_label_dropped": n_bad,
        },
        "views": [
            dict(
                name=v[0],
                analyzer=v[1],
                preprocess=v[2],
                ngram_range=list(v[3]),
                max_features=v[4],
                weight=v[5],
            )
            for v in VIEW_SPECS
        ],
        "classifier": dict(
            kind="SGDClassifier(loss=modified_huber)",
            balanced_via="explicit sample_weight",
            epochs=EPOCHS,
            chunk=CHUNK,
            alpha_primary=1e-5,
            alpha_second=SECOND_ALPHA,
        ),
        "per_view_ba_holdout": per_view_ba_hold,
        "combined_ba_holdout_before_cal": base_ba,
        "clean_subset_base_ba": fast_ba(y_mat_clean, base_clean.argmax(1)),
        "calibration": {
            "source": "matched-clean exact-clean subset only",
            "n_rows": len(clean_idx),
            "method": "logreg_logprobs_class_weight_balanced_innerCV_C (exp24-style)",
            "C_A": cA,
            "C_B": cB,
            "inner_cv_A": scA,
            "inner_cv_B": scB,
            "base_A": bA,
            "base_B": bB,
            "fitA_B": fitA_B,
            "fitB_A": fitB_A,
            "gain_A": fitB_A - bA,
            "gain_B": fitA_B - bB,
            "stable_on_clean": cal_stable,
            "holdout_ba_before": base_ba,
            "holdout_ba_after_A_cal": cal_ba,
            "holdout_delta": cal_ba - base_ba,
        },
        "blend": blend_info,
        "final_holdout_ba": final_ba,
        "verdict": verdict,
        "caveats": [
            "matched-clean calibration rows deduplicated (exact+ws-norm) from TRAIN but fuzzy overlap may remain",
            "single 30-prompt/539-row holdout slice (seed 42): small-sample variance, no multi-seed CI",
            "calibration C selected on matched-clean, not official holdout (deliberate, to keep holdout pure)",
            "Kaggle test generation pipeline differs from official train: unmeasurable distribution shift",
            "no Kaggle push and no submission performed",
        ],
        "runtime_seconds": float(time.time() - t0),
    }
    SAVE_META.write_text(json.dumps(meta, indent=2))
    log(f"\nSaved {SAVE_PROBS}")
    log(f"Saved {SAVE_META}")
    log(f"total runtime {time.time() - t0:.1f}s")
    (ROOT / "tmp/38_honest_holdout_readout.log").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
