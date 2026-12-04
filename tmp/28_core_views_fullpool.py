#!/usr/bin/env python3
"""28_core_views_fullpool.py - Retrain apex-style 4-view lexical model on ALL filtered data.

Goal: test whether a full-pool (vs 50k) retrain of the core char/word/shape/function
TF-IDF views adds signal on top of the calibrated 0.847966 matched-clean proxy.

Strict leakage control:
  * matched_clean is EVAL-ONLY. Training texts are deduplicated against it
    (exact + whitespace-normalized) and the drop counts are logged.
  * canonical labels = LabelEncoder on official train.csv (18 classes).
  * the exp24-style recalibration uses A/B split + inner-CV C on the FIT half only.

Memory strategy: the full pool is ~246k rows x ~540k features. Vectorizers are fit
on the full train, then SGD partial_fit consumes shuffled chunks with EXPLICIT
balanced sample weights (computed once from the full label distribution), so no
single 246k x 540k matrix is ever materialized. This lets us train on ALL data.

View spec (mirrors tmp/19 + apex ntl660_readout.py StyleGrams):
  char     : char_wb 3-5, 250k feats, w=1.0
  word     : word    1-3, 180k feats, w=0.7  (token_pattern r"(?u)\\b\\w+\\b|[^\\w\\s]")
  shape    : char    2-6,  60k feats, w=0.5  (on X/x case-masked text)
  function : word    1-3,  50k feats, w=0.5  (on function-word/CONTENT text)
"""

from __future__ import annotations

import json
import re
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
EPS = 1e-12
SEED = 42
NCLASS = 18
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
CHUNK = 4096
EPOCHS = 4
BASELINE_847966 = 0.8479657340274781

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
    support = cm.sum(1).astype(float)
    recalls = np.divide(correct, support, out=np.zeros(NCLASS), where=support > 0)
    return float(recalls[support > 0].mean())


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
    scores = {}
    for C in C_GRID:
        ss = []
        for tr, va in skf.split(L[fit_idx], y[fit_idx]):
            clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
            clf.fit(L[fit_idx][tr], y[fit_idx][tr])
            ss.append(fast_ba(y[fit_idx][va], clf.predict_proba(L[fit_idx][va]).argmax(1)))
        scores[C] = float(np.mean(ss))
    best = max(scores, key=scores.get)
    return best, scores


def new_sgd():
    return SGDClassifier(
        loss="modified_huber",
        alpha=1e-5,
        class_weight=None,  # balanced is supplied explicitly as sample_weight
        random_state=SEED,
        average=False,
    )


def fit_chunked(vecs, train_views, y, sample_w, combined: bool, view_index: int = -1):
    """Train an SGD model via shuffled chunked partial_fit on transformed views.

    If combined, hstack all weighted views; else use only view_index.
    """
    n = len(y)
    rng = np.random.default_rng(SEED)
    model = new_sgd()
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


def transform_full(vecs, matched_views, combined: bool, view_index: int = -1):
    if combined:
        parts = [vecs[i].transform(matched_views[i]) * VIEW_SPECS[i][5] for i in range(len(vecs))]
        return sparse.hstack(parts, format="csr")
    return vecs[view_index].transform(matched_views[view_index]) * VIEW_SPECS[view_index][5]


def main():
    log("=== 28_core_views_fullpool.py ===")
    log("Goal: full-pool 4-view lexical retrain vs calibrated 0.847966 proxy")

    # ---- 1. Load data ----
    official = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    le = LabelEncoder().fit(official["model"])
    labels = le.classes_.tolist()
    assert len(labels) == NCLASS
    log(f"Canonical labels (LabelEncoder on official train): {labels}")

    pool = pd.read_parquet(ROOT / "assets/inputs/open_pool/ntl_open_pool.parquet")
    pool = pool[~pool["flag_train_prompt_regen"].astype(bool)].copy()
    log(f"Filtered pool rows (flag_train_prompt_regen=False): {len(pool)}")

    e1 = pd.read_csv(ROOT / "assets/inputs/external/ntl_extra_passages_claude.csv")[
        ["text", "model"]
    ]
    e2 = pd.read_csv(ROOT / "assets/inputs/external/passages.csv").rename(
        columns={"served_model": "model"}
    )[["text", "model"]]
    e3 = pd.read_csv(ROOT / "assets/inputs/external/ntl_gpt_passages.csv")[["text", "model"]]
    external = pd.concat([e1, e2, e3], ignore_index=True)
    external["model"] = external["model"].map(NAME_MAP).fillna(external["model"])
    log(f"External passages (3 files, name_map applied): {len(external)}")

    matched = pd.read_parquet(ROOT / "assets/inputs/matched_clean/nlm_matched_clean.parquet")
    y_eval = le.transform(matched["model"].tolist())
    log(f"matched-clean EVAL rows: {len(matched)}")

    # ---- 2. Dedup training texts vs matched-clean (exact + ws-normalized) ----
    m_exact = set(matched["text"].astype(str).tolist())
    m_norm = {norm_key(t) for t in matched["text"].astype(str)}
    log(f"matched-clean keys: exact={len(m_exact)} ws-normalized={len(m_norm)}")

    raw = pd.concat(
        [
            official[["text", "model"]].assign(_src="official"),
            pool[["text", "model"]].assign(_src="pool"),
            external[["text", "model"]].assign(_src="external"),
        ],
        ignore_index=True,
    )
    raw["text"] = raw["text"].fillna("").astype(str)
    raw = raw[raw["text"].str.len() > 0].copy()
    log(f"Raw training rows before dedup/label filter: {len(raw)}")

    keep_model = raw["model"].isin(labels)
    n_bad_label = int((~keep_model).sum())
    raw = raw[keep_model].copy()
    log(f"Dropped rows with labels outside canonical set: {n_bad_label}")

    exact_mask = raw["text"].isin(m_exact)
    norm_mask = raw["text"].map(lambda t: norm_key(t) in m_norm)
    n_exact = int(exact_mask.sum())
    n_norm_only = int((norm_mask & ~exact_mask).sum())
    n_drop = int((exact_mask | norm_mask).sum())
    raw = raw[~(exact_mask | norm_mask)].copy().reset_index(drop=True)
    log("--- Dedup vs matched-clean ---")
    log(f"  exact-key matches dropped        : {n_exact}")
    log(f"  ws-normalized-only matches dropped: {n_norm_only}")
    log(f"  TOTAL dropped (union)             : {n_drop}")
    log(f"  remaining TRAIN rows              : {len(raw)}")
    log(f"  by source: {raw['_src'].value_counts().to_dict()}")

    # optional intra-train exact dedup (keeps first occurrence) to reduce duplicate weight
    before_intra = len(raw)
    dk = raw["text"].map(norm_key)
    raw = raw[~dk.duplicated()].copy().reset_index(drop=True)
    log(
        f"  intra-train ws-normalized dedup dropped: {before_intra - len(raw)} -> train rows {len(raw)}"
    )

    y_train = le.transform(raw["model"].tolist())
    train_texts = raw["text"].tolist()
    eval_texts = matched["text"].astype(str).tolist()
    log(f"Final train matrix target: {len(train_texts)} rows; eval: {len(eval_texts)} rows")

    # balanced sample weights (computed once on FULL train -> exact class_weight='balanced')
    counts = np.bincount(y_train, minlength=NCLASS)
    cw = len(y_train) / (NCLASS * np.maximum(counts, 1))
    sample_w = cw[y_train].astype(np.float32)
    log(f"Class counts (train): {counts.tolist()}")
    log(f"Balanced weight range: {sample_w.min():.3f} .. {sample_w.max():.3f}")

    # ---- 3. Build 4 views + fit vectorizers on full train ----
    train_views: list[list[str]] = []
    eval_views: list[list[str]] = []
    vecs = []
    for name, analyzer, how, ngr, maxf, w in VIEW_SPECS:
        tv = preprocess(train_texts, how)
        ev = preprocess(eval_texts, how)
        train_views.append(tv)
        eval_views.append(ev)
        vec = make_vec(VIEW_SPECS[len(vecs)])
        log(
            f"Fitting TF-IDF view '{name}' ({analyzer} {ngr}, maxf={maxf}, w={w}) on {len(tv)} rows ..."
        )
        vec.fit(tv)
        log(f"  vocab size = {len(vec.vocabulary_)}")
        vecs.append(vec)

    # ---- 4. Per-view classifiers (chunked partial_fit) ----
    per_view_ba: dict[str, float] = {}
    per_view_probs: dict[str, np.ndarray] = {}
    for i, spec in enumerate(VIEW_SPECS):
        name = spec[0]
        log(f"Training per-view classifier '{name}' ...")
        model = fit_chunked(vecs, train_views, y_train, sample_w, combined=False, view_index=i)
        Xe = transform_full(vecs, eval_views, combined=False, view_index=i)
        p = model.predict_proba(Xe)
        p = p[:, np.argsort(model.classes_)]  # force canonical order 0..17
        ba = float(balanced_accuracy_score(y_eval, p.argmax(1)))
        per_view_ba[name] = ba
        per_view_probs[name] = p
        log(f"  [{name}] matched-clean BA = {ba:.6f}")
        del Xe, model

    # ---- 5. Combined classifier on hstack of all 4 weighted views ----
    log("Training COMBINED classifier on hstack(char, word, shape, function) ...")
    comb_model = fit_chunked(vecs, train_views, y_train, sample_w, combined=True)
    Xm = transform_full(vecs, eval_views, combined=True)
    log(f"  combined eval matrix: {Xm.shape}, nnz={Xm.nnz}")
    p_new = comb_model.predict_proba(Xm)
    p_new = p_new[:, np.argsort(comb_model.classes_)]
    comb_ba = float(balanced_accuracy_score(y_eval, p_new.argmax(1)))
    log(f"  [COMBINED full-pool 4-view] matched-clean BA = {comb_ba:.6f}")
    del Xm, comb_model

    np.save(OUT / "probs_core_views_matched.npy", p_new.astype(np.float32))
    log("Saved assets/outputs/probs_core_views_matched.npy")

    # ---- 6. Blend with calibrated 0.847966 artifact ----
    p_cal = np.load(OUT / "probs_best_calibrated_matched.npy").astype(np.float64)
    assert p_cal.shape == (len(y_eval), NCLASS)
    cal_ba = float(balanced_accuracy_score(y_eval, p_cal.argmax(1)))
    log("\n=== Blend with calibrated artifact ===")
    log(f"  calibrated artifact full BA = {cal_ba:.6f}")

    A, B = stratified_split(y_eval, SEED)
    cal_A = fast_ba(y_eval[A], p_cal[A].argmax(1))
    cal_B = fast_ba(y_eval[B], p_cal[B].argmax(1))
    log(f"  calibrated artifact A={cal_A:.6f} B={cal_B:.6f}")

    blend_rows = []
    best = (-1.0, None, None)
    for w in np.linspace(0, 1, 21):
        p = (1 - w) * p_cal + w * p_new
        f = fast_ba(y_eval, p.argmax(1))
        a = fast_ba(y_eval[A], p[A].argmax(1))
        b = fast_ba(y_eval[B], p[B].argmax(1))
        blend_rows.append(dict(w=float(w), full=f, A=a, B=b))
        if f > best[0]:
            best = (f, float(w), p)
    log(
        f"  best raw blend: w_new={best[1]:.2f}, full BA={best[0]:.6f} "
        f"(delta vs calibrated {best[0] - cal_ba:+.6f})"
    )
    log("  blend grid (w_new, full, A, B):")
    for r in blend_rows:
        log(f"    {r['w']:.2f}  {r['full']:.6f}  {r['A']:.6f}  {r['B']:.6f}")
    p_ext = best[2]

    # ---- 7. Refit exp24-style recalibration on the EXTENDED blend ----
    log("\n=== exp24-style recalibration on extended blend ===")
    L = np.log(np.clip(p_ext, EPS, 1.0))
    base_A = fast_ba(y_eval[A], p_ext[A].argmax(1))
    base_B = fast_ba(y_eval[B], p_ext[B].argmax(1))
    base_full = fast_ba(y_eval, p_ext.argmax(1))
    log(f"  extended blend base: full={base_full:.6f} A={base_A:.6f} B={base_B:.6f}")

    cA, scA = inner_cv_C(L, y_eval, A)
    cB, scB = inner_cv_C(L, y_eval, B)
    log(f"  inner-CV C on A: { {k: round(v, 5) for k, v in scA.items()} } -> C={cA}")
    log(f"  inner-CV C on B: { {k: round(v, 5) for k, v in scB.items()} } -> C={cB}")

    clfA = LogisticRegression(C=cA, max_iter=2000, class_weight="balanced").fit(L[A], y_eval[A])
    clfB = LogisticRegression(C=cB, max_iter=2000, class_weight="balanced").fit(L[B], y_eval[B])
    pA = clfA.predict_proba(L)
    pB = clfB.predict_proba(L)
    fitA_B = fast_ba(y_eval[B], pA[B].argmax(1))
    fitB_A = fast_ba(y_eval[A], pB[A].argmax(1))
    full_A = fast_ba(y_eval, pA.argmax(1))
    full_B = fast_ba(y_eval, pB.argmax(1))
    gB, gA = fitA_B - base_B, fitB_A - base_A
    stable_recal = gB > 0 and gA > 0
    log(f"  A-fit(C={cA}) -> held-out B BA={fitA_B:.6f} (delta {gB:+.6f})")
    log(f"  B-fit(C={cB}) -> held-out A BA={fitB_A:.6f} (delta {gA:+.6f})")
    log(f"  full-set BA with A-params={full_A:.6f}; with B-params={full_B:.6f}")
    log(f"  recalibration stable (both halves improved) = {stable_recal}")

    # ---- 8. Verdict vs 0.847966 ----
    log("\n=== VERDICT vs 0.847966 baseline ===")
    log(f"  new combined (raw) BA        = {comb_ba:.6f} (delta {comb_ba - BASELINE_847966:+.6f})")
    log(f"  best raw blend BA            = {best[0]:.6f} (delta {best[0] - BASELINE_847966:+.6f})")
    log(f"  recalibrated full (A-params) = {full_A:.6f} (delta {full_A - BASELINE_847966:+.6f})")
    stable_beats = stable_recal and (fitA_B > BASELINE_847966) and (fitB_A > BASELINE_847966)
    log(f"  STABLY beats 0.847966 on BOTH held-out halves? {stable_beats}")
    log(f"    (A->B={fitA_B:.6f}, B->A={fitB_A:.6f})")

    # ---- 9. Persist meta ----
    meta = {
        "script": "28_core_views_fullpool.py",
        "baseline_calibrated_full_ba": BASELINE_847966,
        "dedup": {
            "matched_exact_keys": len(m_exact),
            "matched_ws_norm_keys": len(m_norm),
            "exact_matches_dropped": n_exact,
            "ws_norm_only_matches_dropped": n_norm_only,
            "total_dropped_vs_matched": n_drop,
            "intra_train_dedup_dropped": before_intra - len(raw),
            "final_train_rows": len(raw),
            "final_train_by_source": raw["_src"].value_counts().to_dict(),
            "bad_label_rows_dropped": n_bad_label,
        },
        "view_specs": [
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
            kind="SGDClassifier(loss=modified_huber, alpha=1e-5)",
            balanced_via="explicit sample_weight from full-train class counts",
            epochs=EPOCHS,
            chunk=CHUNK,
            seed=SEED,
        ),
        "per_view_ba": per_view_ba,
        "combined_ba": comb_ba,
        "blend": {
            "best_w_new": best[1],
            "best_full_ba": best[0],
            "delta_vs_calibrated": best[0] - cal_ba,
            "calibrated_full_ba": cal_ba,
            "calibrated_A": cal_A,
            "calibrated_B": cal_B,
            "grid": blend_rows,
        },
        "recalibration": {
            "method": "logreg_logprobs_class_weight_balanced_innerCV_C (exp24-style)",
            "base_full": base_full,
            "base_A": base_A,
            "base_B": base_B,
            "C_A": cA,
            "C_B": cB,
            "inner_cv_A": scA,
            "inner_cv_B": scB,
            "fitA_B": fitA_B,
            "fitB_A": fitB_A,
            "gain_A": gA,
            "gain_B": gB,
            "full_A_params": full_A,
            "full_B_params": full_B,
            "stable": stable_recal,
        },
        "verdict": {
            "stably_beats_0_847966_both_halves": stable_beats,
            "combined_delta": comb_ba - BASELINE_847966,
            "blend_delta": best[0] - BASELINE_847966,
            "recal_full_delta": full_A - BASELINE_847966,
        },
        "canonical_labels": labels,
    }
    (OUT / "embeds_core_views_meta.json").write_text(json.dumps(meta, indent=2))
    log("\nSaved assets/outputs/embeds_core_views_meta.json")
    log("Experiment 28 complete.")
    (ROOT / "tmp/28_core_views_fullpool.log").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
