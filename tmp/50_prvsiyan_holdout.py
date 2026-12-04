#!/usr/bin/env python3
"""50_prvsiyan_holdout.py — prvsiyan fresh-prompt pool as an auditable replacement for pool_v4n.

Question
--------
exp33/38/40 showed the honest lexical ceiling on the 539-row prompt-disjoint
official holdout is ~0.46-0.48 with all locally available data. The strong
prefit readout (0.728 on matched-clean) was fit on all 2699 official rows and a
pool whose raw text was never published (exp43), so its strength is unauditable.

`prvsiyan/prvsiyans-extended-name-that-llm-dataset` ships 5,070 passages labelled
by the actual 18 competition models via first-party APIs, with served-id checks.
Its `new`+`new2` splits (4,302 rows) are on fresh prompts, have 0/4302 exact
overlap with official train, and ship `max_shared_8grams_comp` (all 0).

This script:
  1. loads those 4,302 rows, verifies labels against the canonical 18, and
     decontaminates against holdout / official / open_pool / external /
     matched_clean (exact + whitespace-normalized) + 8-gram cap + intra dedup.
  2. retrains exp40's faithful 4-view LinearSVC(C=0.5, balanced) readout on
       (a) official-fit only, (b) prvsiyan only, (c) official-fit + prvsiyan
           [PRIMARY, as specified], (d) same as (c) with exp28 config for
           direct parity with the 0.480204 baseline, and (e) the full exp40
           decontaminated train + prvsiyan with the exp28 config (max-data).
  3. scores ABSOLUTE BA on the 539-row holdout (no calibration first), plus
     matched-clean FULL (24443) and STRICT-CLEAN (7079) for reference.
  4. fits the exp24-style calibrator on STRICT-CLEAN only and applies it to the
     holdout, reporting the delta INCLUDING negatives. Never tunes on holdout.

No Kaggle push / no submission. Native shell only.
"""

from __future__ import annotations

import gc
import json
import os
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
IN = ROOT / "assets/inputs"
CLEAN_IDX_PATH = OUT / "clean_subset_indices.npy"
PRV_CSV = IN / "prvsiyan/passages_clean.csv"

SEED = 42
NCLASS = 18
EPS = 1e-12
TARGET = 0.765
N_HOLDOUT_PROMPTS = 30
C_SVC = 0.5
MAX_ITER = 5000
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
BASELINE_HOLDOUT = 0.480204  # exp40 exp28_charwb_lowerF (best honest holdout)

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

# (name, ngram_min, ngram_max, max_features, weight) -- EXACTLY svc_prefit/metadata.json / exp40
META_VIEWS = [
    ("char", 3, 5, 250_000, 1.0),
    ("word", 1, 3, 180_000, 0.7),
    ("shape", 2, 6, 60_000, 0.5),
    ("small", 1, 3, 50_000, 0.5),
]

CONFIGS = {
    "apex_char_lowerF": dict(
        char_analyzer="char", lowercase=False, word_pattern=r"(?u)\b\w+\b|[^\w\s]"
    ),
    "exp28_charwb_lowerF": dict(
        char_analyzer="char_wb", lowercase=False, word_pattern=r"(?u)\b\w+\b|[^\w\s]"
    ),
}

LINES: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LINES.append(msg)


def norm_key(t: str) -> str:
    return " ".join(str(t).split())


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


def view_of(name: str) -> str:
    return "shape" if name == "shape" else "function" if name == "small" else "identity"


def make_vec(name, nmin, nmax, maxf, cfg) -> TfidfVectorizer:
    analyzer = cfg["char_analyzer"] if name == "char" else ("char" if name == "shape" else "word")
    opts = dict(
        analyzer=analyzer,
        ngram_range=(nmin, nmax),
        lowercase=cfg["lowercase"],
        sublinear_tf=True,
        min_df=2,
        max_features=maxf,
        dtype=np.float32,
    )
    if analyzer == "word":
        opts["token_pattern"] = cfg["word_pattern"]
    return TfidfVectorizer(**opts)


def fast_ba(y: np.ndarray, pred: np.ndarray) -> float:
    cm = np.bincount(y * NCLASS + pred, minlength=NCLASS * NCLASS).reshape(NCLASS, NCLASS)
    correct = np.diag(cm).astype(float)
    support = cm.sum(1).astype(float)
    recalls = np.divide(correct, support, out=np.zeros(NCLASS), where=support > 0)
    return float(recalls[support > 0].mean())


def softmax(d: np.ndarray) -> np.ndarray:
    e = np.exp(d - d.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def inner_cv_C(L: np.ndarray, y: np.ndarray, fit_idx: np.ndarray):
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    scores: dict[str, float] = {}
    Lf, yf = L[fit_idx], y[fit_idx]
    for C in C_GRID:
        ss = []
        for tr, va in skf.split(Lf, yf):
            clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
            clf.fit(Lf[tr], yf[tr])
            ss.append(fast_ba(yf[va], clf.predict_proba(Lf[va]).argmax(1)))
        scores[str(C)] = float(np.mean(ss))
    return float(max(scores, key=scores.get)), scores


def stratified_split(y: np.ndarray, seed: int = SEED):
    rng = np.random.default_rng(seed)
    a_idx, b_idx = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_a = int(round(len(idx) * 0.5))
        a_idx.extend(idx[:n_a])
        b_idx.extend(idx[n_a:])
    return np.array(a_idx), np.array(b_idx)


def fit_linearsvc(X: sparse.csr_matrix, y: np.ndarray, tag: str):
    model = LinearSVC(
        C=C_SVC, class_weight="balanced", max_iter=MAX_ITER, random_state=SEED, dual=True, verbose=0
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y)
    conv = [
        str(w.message)[:160]
        for w in caught
        if "Convergence" in w.category.__name__ or "convergence" in str(w.message).lower()
    ]
    log(
        f"    {tag}: {'WARN ' + str(len(conv)) + ' convergence warning(s); first: ' + conv[0] if conv else 'converged with no warnings'}"
    )
    return model, conv


def run_variant(
    name: str,
    cfg_key: str,
    train_texts: list[str],
    y_train: np.ndarray,
    eval_sets: dict,
    eval_y: dict,
) -> tuple[dict, dict]:
    """Fit the 4-view readout on train_texts; return (result, probs_by_evalset)."""
    cfg = CONFIGS[cfg_key]
    log("")
    log(f"===== VARIANT {name} :: config {cfg_key} :: train_rows={len(train_texts)} =====")
    t_var = time.time()
    vecs, train_views = [], {}
    for vname, nmin, nmax, maxf, w in META_VIEWS:
        how = view_of(vname)
        tv = preprocess(train_texts, how)
        vec = make_vec(vname, nmin, nmax, maxf, cfg)
        vec.fit(tv)
        train_views[vname] = tv
        vecs.append(vec)
        log(f"    TF-IDF[{vname}] vocab={len(vec.vocabulary_)}")

    def build_X(view_lists) -> sparse.csr_matrix:
        return sparse.hstack(
            [vecs[i].transform(view_lists[v[0]]) * v[4] for i, v in enumerate(META_VIEWS)],
            format="csr",
        )

    Xtr = build_X(train_views)
    log(f"    X_train={Xtr.shape} nnz={Xtr.nnz}")
    model, conv = fit_linearsvc(Xtr, y_train, f"{name}/{cfg_key}")
    del Xtr
    gc.collect()

    view_texts = {
        es: {v[0]: preprocess(txts, view_of(v[0])) for v in META_VIEWS}
        for es, (txts, _how) in eval_sets.items()
    }
    probs, ba, fb = {}, {}, {}
    for eset in eval_sets:
        Xev = build_X(view_texts[eset])
        p = softmax(model.decision_function(Xev))
        probs[eset] = p
        yv = eval_y[eset]
        ba[eset] = float(balanced_accuracy_score(yv, p.argmax(1)))
        fb[eset] = fast_ba(yv, p.argmax(1))
        log(f"    [{eset:15s}] BA={ba[eset]:.6f} (fast_ba={fb[eset]:.6f}) n={len(yv)}")
        del Xev
        gc.collect()

    result = dict(
        name=name,
        config=cfg_key,
        n_train=len(train_texts),
        ba=ba,
        fast_ba=fb,
        convergence_warnings=conv,
        runtime_s=float(time.time() - t_var),
    )
    log(f"    variant {name} done in {result['runtime_s']:.1f}s")
    del model, vecs, train_views, view_texts
    gc.collect()
    return result, probs


def calibrate(
    probs_clean: np.ndarray, y_clean: np.ndarray, probs_hold: np.ndarray, tag: str
) -> dict:
    """exp24-style: logreg(log p, balanced), inner-3fold C on each half, A->B/B->A, then holdout."""
    log("")
    log(f"===== calibration [{tag}]: fit ONLY on matched-clean STRICT-CLEAN =====")
    L = np.log(np.clip(probs_clean, EPS, 1.0))
    A, B = stratified_split(y_clean, SEED)
    cA, scA = inner_cv_C(L, y_clean, A)
    cB, scB = inner_cv_C(L, y_clean, B)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clfA = LogisticRegression(C=cA, max_iter=2000, class_weight="balanced").fit(
            L[A], y_clean[A]
        )
        clfB = LogisticRegression(C=cB, max_iter=2000, class_weight="balanced").fit(
            L[B], y_clean[B]
        )
    fitA_B = float(fast_ba(y_clean[B], clfA.predict_proba(L[B]).argmax(1)))
    fitB_A = float(fast_ba(y_clean[A], clfB.predict_proba(L[A]).argmax(1)))
    base_A = float(fast_ba(y_clean[A], probs_clean[A].argmax(1)))
    base_B = float(fast_ba(y_clean[B], probs_clean[B].argmax(1)))
    Lh = np.log(np.clip(probs_hold, EPS, 1.0))
    cal_hold = clfA.predict_proba(Lh)
    before = float(fast_ba(eval_y_global["holdout"], probs_hold.argmax(1)))
    after = float(fast_ba(eval_y_global["holdout"], cal_hold.argmax(1)))
    stable = (fitA_B > base_B) and (fitB_A > base_A)
    log(
        f"  inner-CV C A={cA} B={cB} | clean A={base_A:.6f} B={base_B:.6f} | "
        f"A->B={fitA_B:.6f} ({fitA_B - base_B:+.6f}) | B->A={fitB_A:.6f} ({fitB_A - base_A:+.6f}) "
        f"| stable_on_clean={stable}"
    )
    log(
        f"  >>> HOLDOUT before={before:.6f} -> after A-cal={after:.6f} (delta {after - before:+.6f}) <<<"
    )
    return dict(
        C_A=cA,
        C_B=cB,
        inner_cv_A=scA,
        inner_cv_B=scB,
        base_A=base_A,
        base_B=base_B,
        fitA_B=fitA_B,
        fitB_A=fitB_A,
        stable_on_clean=stable,
        holdout_before=before,
        holdout_after=after,
        holdout_delta=after - before,
        calibrated_hold_probs=cal_hold.astype(np.float32),
    )


eval_y_global: dict[str, np.ndarray] = {}


def main() -> None:
    t0 = time.time()
    log("=== 50 -- prvsiyan fresh-prompt pool -> faithful LinearSVC readout on 539-row holdout ===")
    log(
        f"seed={SEED} C={C_SVC} max_iter={MAX_ITER} dual=True | "
        f"exp40 best honest holdout baseline={BASELINE_HOLDOUT} target={TARGET}"
    )
    log("No Kaggle push / no submission.")

    # ---- 1. canonical space + exp40's exact 30-prompt holdout ----
    official = pd.read_csv(IN / "name-that-llm/train.csv")
    le = LabelEncoder().fit(official["model"].tolist())
    labels = le.classes_.tolist()
    assert len(labels) == NCLASS
    y_off = le.transform(official["model"].tolist())
    prompts = official["prompt_id"].to_numpy()
    uniq = np.unique(prompts)
    rng = np.random.default_rng(SEED)
    pp = rng.permutation(uniq)
    hold_set = set(pp[:N_HOLDOUT_PROMPTS].tolist())
    fit_set = set(pp[N_HOLDOUT_PROMPTS:].tolist())
    assert not (fit_set & hold_set)
    fit_idx = np.where(np.isin(prompts, list(fit_set)))[0]
    hold_idx = np.where(np.isin(prompts, list(hold_set)))[0]
    y_hold = y_off[hold_idx]
    log(
        f"official={len(official)} prompts={len(uniq)} | fit {len(fit_set)}p/{len(fit_idx)}r | "
        f"holdout {len(hold_set)}p/{len(hold_idx)}r | disjoint={not bool(set(fit_idx) & set(hold_idx))}"
    )
    log(f"holdout prompt_ids (exp40-identical): {sorted(hold_set)}")

    # ---- 2. eval sets ----
    matched = pd.read_parquet(
        IN / "matched_clean/nlm_matched_clean.parquet", columns=["text", "model"]
    )
    y_mat = le.transform(matched["model"].tolist())
    m_text = ["" if pd.isna(x) else str(x) for x in matched["text"]]
    clean_idx = np.load(CLEAN_IDX_PATH)
    y_clean = y_mat[clean_idx]
    off_texts = ["" if pd.isna(x) else str(x) for x in official["text"]]
    hold_texts_list = official["text"].iloc[hold_idx].astype(str).tolist()
    eval_texts = {
        "matched_full": m_text,
        "matched_clean": [m_text[i] for i in clean_idx],
        "holdout": hold_texts_list,
    }
    eval_y_global.update(matched_full=y_mat, matched_clean=y_clean, holdout=y_hold)
    # Evaluation text lists need a placeholder "how" field (all identity here).
    eval_sets = {k: (v, "identity") for k, v in eval_texts.items()}
    log(f"matched-clean FULL={len(matched)} STRICT-CLEAN={len(clean_idx)} | holdout={len(y_hold)}")

    # ---- 3. prvsiyan load, label check, decontamination ----
    prv = pd.read_csv(PRV_CSV)
    log(f"prvsiyan passages_clean.csv: {len(prv)} rows, cols={len(prv.columns)}")
    log(f"  split counts: {prv['split'].value_counts().to_dict()}")
    sub = prv[prv["split"].isin(["new", "new2"])].copy()
    n_start = len(sub)
    log(
        f"  kept split in {{new,new2}}: {n_start} (dropped train_regen={int((prv['split'] == 'train_regen').sum())}, "
        f"proxy_v1={int((prv['split'] == 'proxy_v1').sum())})"
    )
    dd: dict[str, int] = {"input_new_new2": n_start}

    # label set verification
    bad_lab = ~sub["model"].isin(labels)
    dd["bad_label_dropped"] = int(bad_lab.sum())
    log(
        f"  labels: {sorted(sub['model'].unique())} | subset of canonical18: {not bool(bad_lab.sum())}"
    )
    sub = sub[~bad_lab].copy()

    # 8-gram cap
    if "max_shared_8grams_comp" in sub.columns:
        cap_bad = pd.to_numeric(sub["max_shared_8grams_comp"], errors="coerce").fillna(999) > 2
        dd["shared8gram_gt2_dropped"] = int(cap_bad.sum())
        sub = sub[~cap_bad].copy()
    else:
        dd["shared8gram_gt2_dropped"] = -1

    # null / empty text
    sub["text"] = sub["text"].fillna("").astype(str)
    empty = sub["text"].str.len() == 0
    dd["empty_text_dropped"] = int(empty.sum())
    sub = sub[~empty].copy()

    # build reference exact/normalized sets
    hx_set, hn_set = set(hold_texts_list), {norm_key(t) for t in hold_texts_list}
    ox_set, on_set = set(off_texts), {norm_key(t) for t in off_texts}
    mx_set, mn_set = set(m_text), {norm_key(t) for t in m_text}

    pool = pd.read_parquet(IN / "open_pool/ntl_open_pool.parquet", columns=["text"])
    p_texts = ["" if pd.isna(x) else str(x) for x in pool["text"]]
    px_set, pn_set = set(p_texts), {norm_key(t) for t in p_texts}

    e1 = pd.read_csv(IN / "external/ntl_extra_passages_claude.csv")[["text"]]
    e2 = pd.read_csv(IN / "external/passages.csv")[["text"]]
    e3 = pd.read_csv(IN / "external/ntl_gpt_passages.csv")[["text"]]
    ext_texts = pd.concat([e1, e2, e3], ignore_index=True)["text"].fillna("").astype(str).tolist()
    ex_set, en_set = set(ext_texts), {norm_key(t) for t in ext_texts}
    log(
        f"  reference sets: official={len(ox_set)} open_pool={len(px_set)} external={len(ex_set)} "
        f"matched={len(mx_set)} holdout={len(hx_set)} (exact strings)"
    )

    txt = sub["text"]
    kn = txt.map(norm_key)
    checks = [
        (
            "holdout_exact",
            txt.isin(hx_set),
            "holdout_normonly",
            kn.isin(hn_set) & ~txt.isin(hx_set),
        ),
        (
            "official_exact",
            txt.isin(ox_set),
            "official_normonly",
            kn.isin(on_set) & ~txt.isin(ox_set),
        ),
        (
            "openpool_exact",
            txt.isin(px_set),
            "openpool_normonly",
            kn.isin(pn_set) & ~txt.isin(px_set),
        ),
        (
            "external_exact",
            txt.isin(ex_set),
            "external_normonly",
            kn.isin(en_set) & ~txt.isin(ex_set),
        ),
        (
            "matched_exact",
            txt.isin(mx_set),
            "matched_normonly",
            kn.isin(mn_set) & ~txt.isin(mx_set),
        ),
    ]
    drop = pd.Series(False, index=sub.index)
    drop_nomatch = pd.Series(False, index=sub.index)
    for ekey, emask, nkey, nmask in checks:
        dd[ekey + "_dropped"] = int(emask.sum())
        dd[nkey + "_dropped"] = int(nmask.sum())
        drop |= emask | nmask
        if not ekey.startswith("matched"):
            drop_nomatch |= emask | nmask
    dd["union_cross_source_dropped"] = int(drop.sum())
    # FULL pool variant: matched_clean overlap is irrelevant to the official
    # 539-row holdout (verified 0 overlap). It only contaminates the secondary
    # matched-clean proxy metric, which is flagged for those variants.
    sub_full = sub[~drop_nomatch].copy()
    sub_full = sub_full[~sub_full["text"].map(norm_key).duplicated()].reset_index(drop=True)
    dd["final_prvsiyan_rows_NO_matched_filter"] = len(sub_full)
    log(
        f"  NOTE: {int(drop.sum() - drop_nomatch.sum())} prvsiyan rows are exact/norm duplicates of "
        f"matched_clean -> strict pool keeps {len(sub) - int(drop.sum())}, full pool keeps {len(sub_full)}"
    )
    sub = sub[~drop].copy()

    # intra-prvsiyan normalized dedup
    intra = sub["text"].map(norm_key).duplicated()
    dd["intra_prvsiyan_norm_dedup_dropped"] = int(intra.sum())
    sub = sub[~intra].copy().reset_index(drop=True)
    dd["final_prvsiyan_rows"] = len(sub)
    dd["final_by_label"] = sub["model"].value_counts().to_dict()
    log("  --- prvsiyan decontamination audit ---")
    for k, v in dd.items():
        if k != "final_by_label":
            log(f"    {k}: {v}")

    # official-fit train rows (exp40's fit half)
    off_fit = official.iloc[fit_idx][["text", "model"]].copy()
    off_fit["text"] = off_fit["text"].fillna("").astype(str)
    prv_texts = sub["text"].tolist()
    y_prv = le.transform(sub["model"].tolist())
    prv_texts_full = sub_full["text"].tolist()
    y_prv_full = le.transform(sub_full["model"].tolist())

    # sanity: prvsiyan must not duplicate ANY official train text (audit claim)
    overlap_off = int((sub["text"].isin(ox_set) | sub["text"].map(norm_key).isin(on_set)).sum())
    log(f"  VERIFY prvsiyan vs official train overlap (exact+norm) after dedup = {overlap_off}")

    # ---- 4. exp40 base train (only needed for max-data variant) ----
    base_train_texts: list[str] = []
    base_train_y: np.ndarray | None = None
    pool2 = pd.read_parquet(
        IN / "open_pool/ntl_open_pool.parquet", columns=["text", "model", "flag_train_prompt_regen"]
    )
    pool2 = pool2[~pool2["flag_train_prompt_regen"].astype(bool)].copy()
    e1m = pd.read_csv(IN / "external/ntl_extra_passages_claude.csv")[["text", "model"]]
    e2m = pd.read_csv(IN / "external/passages.csv").rename(columns={"served_model": "model"})[
        ["text", "model"]
    ]
    e3m = pd.read_csv(IN / "external/ntl_gpt_passages.csv")[["text", "model"]]
    extm = pd.concat([e1m, e2m, e3m], ignore_index=True)
    extm["model"] = extm["model"].map(NAME_MAP).fillna(extm["model"])
    raw = pd.concat(
        [
            off_fit.assign(_src="official_fit"),
            pool2[["text", "model"]].assign(_src="pool"),
            extm[["text", "model"]].assign(_src="external"),
        ],
        ignore_index=True,
    )
    raw["text"] = raw["text"].fillna("").astype(str)
    raw = raw[raw["text"].str.len() > 0]
    raw = raw[raw["model"].isin(labels)]
    kt = raw["text"].map(norm_key)
    raw = raw[
        ~(kt.isin(hn_set) | kt.isin(mn_set) | raw["text"].isin(hx_set) | raw["text"].isin(mx_set))
    ]
    raw = raw[~raw["text"].map(norm_key).duplicated()].reset_index(drop=True)
    log(
        f"  exp40 base decontaminated train reconstructed: {len(raw)} rows "
        f"(exp40 expected 212038); sources={raw['_src'].value_counts().to_dict()}"
    )
    base_train_texts = raw["text"].tolist()
    base_train_y = le.transform(raw["model"].tolist())

    # ---- 5. variants (with resume from per-variant checkpoints) ----
    ckpt_path = OUT / "prvsiyan_partial_checkpoint.json"
    results: dict[str, dict] = {}
    all_probs: dict[str, dict] = {}
    if ckpt_path.exists():
        try:
            old = json.loads(ckpt_path.read_text())
            results.update(old.get("results", {}))
            log(
                f"RESUME: loaded {len(results)} completed variant(s) from checkpoint: {list(results)}"
            )
        except Exception as exc:
            log(f"RESUME: checkpoint unreadable ({exc}); starting fresh")

    off_y = le.transform(off_fit["model"].tolist())
    # FULL-pool variants: decontaminated vs holdout/official/open_pool/external
    # but NOT vs matched_clean. Holdout stays leak-free (0 overlap verified);
    # matched-clean BA for these is CONTAMINATED by construction and is reported
    # only as a diagnostic, never as evidence of generalization.
    variants = [
        ("official_fit_only__apex", "apex_char_lowerF", off_fit["text"].tolist(), off_y),
        ("prvsiyan_only__apex", "apex_char_lowerF", prv_texts, y_prv),
        (
            "PRIMARY_official_fit+prvsiyan__apex",
            "apex_char_lowerF",
            off_fit["text"].tolist() + prv_texts,
            np.concatenate([off_y, y_prv]),
        ),
        (
            "official_fit+prvsiyan__exp28",
            "exp28_charwb_lowerF",
            off_fit["text"].tolist() + prv_texts,
            np.concatenate([off_y, y_prv]),
        ),
        (
            "FULLPOOL_official_fit+prvsiyan__apex",
            "apex_char_lowerF",
            off_fit["text"].tolist() + prv_texts_full,
            np.concatenate([off_y, y_prv_full]),
        ),
    ]
    # The 212k-row variants are memory-heavy (~5 GB peak). Gate them so a low-memory
    # pass can still produce a complete, honest report; resume adds them later.
    if os.environ.get("NTL_SKIP_HEAVY", "") != "1":
        variants += [
            (
                "FULLPOOL_MAXDATA_exp40+prvsiyan__exp28",
                "exp28_charwb_lowerF",
                base_train_texts + prv_texts_full,
                np.concatenate([base_train_y, y_prv_full]),
            ),
            (
                "MAXDATA_exp40+prvsiyan__exp28",
                "exp28_charwb_lowerF",
                base_train_texts + prv_texts,
                np.concatenate([base_train_y, y_prv]),
            ),
        ]
    else:
        log("NTL_SKIP_HEAVY=1 -> skipping the two 212k-row variants this pass")
    for name, cfg_key, ttexts, ty in variants:
        npz_path = OUT / f"probs_prvsiyan_variant__{name}.npz"
        if name in results:
            log(
                f"SKIP already-checkpointed variant {name} (holdout BA="
                f"{results[name]['ba']['holdout']:.6f})"
            )
            if npz_path.exists():
                z = np.load(npz_path)
                all_probs[name] = {k: z[k] for k in z.files if k.startswith("probs__")}
                all_probs[name] = {k.replace("probs__", ""): v for k, v in all_probs[name].items()}
            else:
                h = OUT / f"probs_prvsiyan_holdout__{name}.npy"
                all_probs[name] = {"holdout": np.load(h)} if h.exists() else {}
            continue
        res, probs = run_variant(name, cfg_key, ttexts, ty, eval_sets, eval_y_global)
        results[name] = res
        all_probs[name] = probs
        # atomic-ish checkpoint after every variant so a restart cannot erase finished work
        np.save(OUT / f"probs_prvsiyan_holdout__{name}.npy", probs["holdout"].astype(np.float32))
        np.savez_compressed(
            npz_path, **{f"probs__{k}": v.astype(np.float32) for k, v in probs.items()}
        )
        tmp_ck = ckpt_path.with_suffix(".tmp")
        tmp_ck.write_text(
            json.dumps(
                dict(
                    dedup_prvsiyan=dd,
                    results=results,
                    n_variants_done=len(results),
                    n_variants_total=len(variants),
                ),
                indent=2,
                default=str,
            )
        )
        tmp_ck.replace(ckpt_path)

    # ---- 6. calibration (strict-clean fit only, holdout never tuned on) ----
    cals: dict[str, dict] = {}
    cal_probs: dict[str, np.ndarray] = {}
    for name in [
        "PRIMARY_official_fit+prvsiyan__apex",
        "MAXDATA_exp40+prvsiyan__exp28",
        "FULLPOOL_official_fit+prvsiyan__apex",
        "FULLPOOL_MAXDATA_exp40+prvsiyan__exp28",
    ]:
        if name not in all_probs or "matched_clean" not in all_probs[name]:
            log(f"  SKIP calibration for {name}: no restored matched_clean probs")
            continue
        cal = calibrate(all_probs[name]["matched_clean"], y_clean, all_probs[name]["holdout"], name)
        # strip the big prob array before JSON serialization
        cal_probs[name] = cal["calibrated_hold_probs"]
        cals[name] = {k: v for k, v in cal.items() if k != "calibrated_hold_probs"}
        cals[name]["_matched_clean_calibration_fit_is_contaminated"] = name.startswith("FULLPOOL")
        log(f"  (cal hold probs saved in npz for {name})")

    # ---- 7. verdict / meta ----
    log("")
    log("===== COMPARISON =====")
    for name, r in results.items():
        b = r["ba"]
        log(
            f"  {name:42s} n_train={r['n_train']:6d} | holdout={b['holdout']:.6f} "
            f"matched_clean={b['matched_clean']:.6f} matched_full={b['matched_full']:.6f}"
        )

    def _h(name: str):
        return results[name]["ba"]["holdout"] if name in results else None

    prim = _h("PRIMARY_official_fit+prvsiyan__apex")
    p28 = _h("official_fit+prvsiyan__exp28")
    mx = _h("MAXDATA_exp40+prvsiyan__exp28")
    fp = _h("FULLPOOL_official_fit+prvsiyan__apex")
    fpm = _h("FULLPOOL_MAXDATA_exp40+prvsiyan__exp28")
    for label, val in [
        ("PRIMARY strict apex", prim),
        ("parity strict exp28", p28),
        ("max-data strict exp28", mx),
        ("FULLPOOL apex (official+prv)", fp),
        ("FULLPOOL max-data exp28", fpm),
    ]:
        if val is None:
            log(f"  {label:30s} NOT RUN this pass (heavy variant gated / pending)")
            continue
        log(
            f"  {label:30s} holdout={val:.6f} vs exp40 baseline {BASELINE_HOLDOUT:.6f} "
            f"-> delta {val - BASELINE_HOLDOUT:+.6f}"
        )
    log(
        f"  >=0.765 reached (any variant)? "
        f"{any(r['ba']['holdout'] >= TARGET for r in results.values())}"
    )

    meta = dict(
        experiment="50_prvsiyan_holdout",
        goal="prvsiyan fresh-prompt labelled pool as auditable replacement for unpublished pool_v4n",
        seed=SEED,
        canonical_labels=labels,
        svc=dict(
            kind="LinearSVC",
            C=C_SVC,
            class_weight="balanced",
            max_iter=MAX_ITER,
            dual=True,
            loss="squared_hinge",
            fit_intercept=True,
            random_state=SEED,
            probs="softmax(decision_function)",
        ),
        views=[
            dict(name=v[0], ngram_range=[v[1], v[2]], max_features=v[3], weight=v[4])
            for v in META_VIEWS
        ],
        configs=CONFIGS,
        split=dict(
            n_fit_prompts=len(fit_set),
            n_holdout_prompts=len(hold_set),
            n_fit_rows=len(fit_idx),
            n_holdout_rows=len(hold_idx),
            holdout_prompt_ids=sorted(hold_set),
            disjoint=True,
            note="exactly exp40 seed-42 30-prompt holdout",
        ),
        n_eval=dict(matched_full=len(matched), matched_clean=len(clean_idx), holdout=len(y_hold)),
        dedup_prvsiyan=dd,
        results=results,
        calibration=cals,
        comparison=dict(
            exp40_best_honest_holdout=BASELINE_HOLDOUT,
            exp40_apex_holdout=0.463474,
            primary_apex_holdout=prim,
            primary_delta_vs_baseline=(None if prim is None else prim - BASELINE_HOLDOUT),
            parity_exp28_holdout=p28,
            parity_delta_vs_baseline=(None if p28 is None else p28 - BASELINE_HOLDOUT),
            maxdata_exp28_holdout=mx,
            maxdata_delta_vs_baseline=(None if mx is None else mx - BASELINE_HOLDOUT),
            fullpool_apex_holdout=fp,
            fullpool_delta_vs_baseline=(None if fp is None else fp - BASELINE_HOLDOUT),
            fullpool_maxdata_holdout=fpm,
            fullpool_maxdata_delta_vs_baseline=(None if fpm is None else fpm - BASELINE_HOLDOUT),
            target=TARGET,
            any_variant_ge_target=bool(any(r["ba"]["holdout"] >= TARGET for r in results.values())),
            primary_ge_target=(None if prim is None else bool(prim >= TARGET)),
            fullpool_ge_target=(None if fp is None else bool(fp >= TARGET)),
        ),
        caveats=[
            "hidden-test prompt topics cannot be checked for overlap; any gain is an in-domain upper bound",
            "single 30-prompt holdout slice (seed 42): small-sample variance, no multi-seed CI",
            "matched-clean is a proxy with known exact/normalized duplicates; strict-clean (7079) used for calibration only",
            "official_fit+prvsiyan train is much smaller (2160+~4300) than exp40's 212038-row decontaminated train: not a like-for-like data comparison (the exp28 parity + max-data variants control for this)",
            "prvsiyan passages are served-id-checked, but 626/4302 rows use the free kaggle_proxy route; register shift (em-dash/curly apostrophe) vs official train remains (dataset's own fidelity table)",
            "KEY DATA FINDING: 4116/4302 (95.7%) prvsiyan new+new2 rows are EXACT duplicates of matched_clean (100% label agreement) -> strict decontamination leaves only 180 rows; the FULLPOOL variants retain 4129 rows, so their matched-clean BA is CONTAMINATED by construction and must NOT be cited as generalization evidence (official 539 holdout has 0 overlap and stays honest)",
            "no Kaggle push / no submission; no calibration tuned on holdout",
        ],
        runtime_s=float(time.time() - t0),
    )
    (OUT / "prvsiyan_holdout_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    np.save(
        OUT / "probs_prvsiyan_holdout.npy",
        all_probs["PRIMARY_official_fit+prvsiyan__apex"]["holdout"].astype(np.float32),
    )
    np.save(
        OUT / "probs_prvsiyan_fullpool_holdout.npy",
        all_probs["FULLPOOL_official_fit+prvsiyan__apex"]["holdout"].astype(np.float32),
    )
    np.savez_compressed(
        OUT / "probs_prvsiyan_all.npz",
        **{
            f"{name}__{es}": p.astype(np.float32)
            for name, d in all_probs.items()
            for es, p in d.items()
        },
        **{f"cal__{name}": p.astype(np.float32) for name, p in cal_probs.items()},
        y_holdout=y_hold.astype(np.int32),
        y_matched_clean=y_clean.astype(np.int32),
        y_matched_full=y_mat.astype(np.int32),
        labels=np.array(labels),
    )
    log("")
    log(
        f"Saved {OUT / 'prvsiyan_holdout_meta.json'}, {OUT / 'probs_prvsiyan_holdout.npy'}, "
        f"{OUT / 'probs_prvsiyan_all.npz'}"
    )
    log(f"total runtime {time.time() - t0:.1f}s")
    log("Experiment 50 complete.")


if __name__ == "__main__":
    main()
