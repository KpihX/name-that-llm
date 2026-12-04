#!/usr/bin/env python3
"""40_linearsvc_decontaminated.py -- THE controlled ablation (exp39 step 1).

Question
--------
exp28 retrained the 4-view TF-IDF stack on 212,577 DECONTAMINATED rows with
SGD(modified_huber) and got matched-clean BA 0.463415, vs the prefit
LinearSVC(C=0.5, balanced) readout's 0.728121. exp28 changed TWO things at once
(data AND optimizer), so it cannot separate leakage from optimizer. This script
changes ONLY the optimizer: it reproduces the prefit readout's exact recipe
(LinearSVC C=0.5, class_weight='balanced', 4 weighted views, decision_function
-> softmax) on the SAME decontaminated rows as exp38/exp28.

Interpretation (binary):
  * matched-clean BA ~= 0.73  -> optimizer was the cause; leakage NOT needed.
  * matched-clean BA ~= 0.46  -> prefit strength is data-overlap-specific,
                                 not a transferable signal.

Decontamination (mirrors exp38 exactly):
  prompt-grouped split seed 42 -> 120 fit prompts (2160 rows) / 30 holdout
  prompts (539 rows), disjoint by construction. TRAIN = official fit rows +
  full filtered open_pool + external CSVs, with every text that is an exact or
  whitespace-normalized duplicate of (a) a holdout text or (b) ANY matched_clean
  text dropped, plus intra-train ws-normalized dedup. Holdout is NEVER in train.

Eval: (a) matched-clean FULL 24443, (b) matched-clean STRICT-CLEAN 7079,
(c) official prompt-disjoint HOLDOUT 539 (the honest one), (d) official FULL 2699
(CONTAMINATED by construction: contains the 2160 train fit rows -- flagged).

Calibration: exp24-style (logreg on log(p+1e-12), balanced, inner 3-fold CV C)
fit ONLY on matched-clean strict-clean rows, applied to holdout.

Configs (char analyzer / lowercase are tested as instructed):
  1. apex_char_lowerF : char analyzer='char',   lowercase=False  <- faithful prefit/apex recipe (HEADLINE)
  2. exp28_charwb_lowerF : char analyzer='char_wb', lowercase=False <- exp28/exp38 view spec
  3. recon_charwb_lowerT : char analyzer='char_wb', lowercase=True, word pattern \\b\\w\\w+\\b ... <- exp19 readout reconstruction

No Kaggle push / no submission. Native shell only.
"""

from __future__ import annotations

import gc
import json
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

SEED = 42
NCLASS = 18
EPS = 1e-12
TARGET = 0.765
N_HOLDOUT_PROMPTS = 30
C_SVC = 0.5
MAX_ITER = 5000
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]

REF_SGD_4634 = 0.463415
REF_PREFIT_7281 = 0.728121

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

# (name, ngram_min, ngram_max, max_features, weight) -- EXACTLY svc_prefit/metadata.json
META_VIEWS = [
    ("char", 3, 5, 250_000, 1.0),
    ("word", 1, 3, 180_000, 0.7),
    ("shape", 2, 6, 60_000, 0.5),
    ("small", 1, 3, 50_000, 0.5),
]

CONFIGS = [
    dict(
        key="apex_char_lowerF",
        char_analyzer="char",
        lowercase=False,
        word_pattern=r"(?u)\b\w+\b|[^\w\s]",
        note="faithful prefit/apex recipe: analyzer='char', lowercase=False, token \\b\\w+\\b",
    ),
    dict(
        key="exp28_charwb_lowerF",
        char_analyzer="char_wb",
        lowercase=False,
        word_pattern=r"(?u)\b\w+\b|[^\w\s]",
        note="exp28/exp38 view spec: char_wb, lowercase=False",
    ),
    dict(
        key="recon_charwb_lowerT",
        char_analyzer="char_wb",
        lowercase=True,
        word_pattern=r"(?u)\b\w\w+\b|[^\w\s]",
        note="exp19 readout reconstruction: char_wb, lowercase=True, token \\b\\w\\w+\\b",
    ),
]

HEADLINE = "apex_char_lowerF"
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


def per_class_recall(y: np.ndarray, pred: np.ndarray, labels: list[str]) -> dict:
    cm = np.bincount(y * NCLASS + pred, minlength=NCLASS * NCLASS).reshape(NCLASS, NCLASS)
    out = {}
    for c in range(NCLASS):
        s = int(cm[c].sum())
        out[labels[c]] = dict(
            support=s, correct=int(cm[c, c]), recall=(float(cm[c, c] / s) if s > 0 else None)
        )
    return out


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
    best = max(scores, key=scores.get)
    return float(best), scores


def softmax(d: np.ndarray) -> np.ndarray:
    e = np.exp(d - d.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def fit_linearsvc(X: sparse.csr_matrix, y: np.ndarray, tag: str):
    model = LinearSVC(
        C=C_SVC,
        class_weight="balanced",
        max_iter=MAX_ITER,
        random_state=SEED,
        dual=True,
        verbose=0,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y)
    conv = [
        str(w.message)[:160]
        for w in caught
        if "Convergence" in w.category.__name__ or "convergence" in str(w.message).lower()
    ]
    if conv:
        log(f"    [WARN] {tag}: {len(conv)} convergence warning(s); first: {conv[0]}")
    else:
        log(f"    {tag}: converged with no warnings")
    return model, conv


def main() -> None:
    t0 = time.time()
    log("=== 40 -- LinearSVC(C=0.5, balanced) on DECONTAMINATED rows (controlled ablation) ===")
    log(
        f"seed={SEED} C={C_SVC} max_iter={MAX_ITER} dual=True | ref SGD={REF_SGD_4634} "
        f"prefit={REF_PREFIT_7281} target={TARGET}"
    )
    log("ONLY the optimizer changes vs exp28/exp33/exp38; views + decontamination are identical.")

    # ---------------- 1. canonical space + prompt-grouped split ----------------
    official = pd.read_csv(IN / "name-that-llm/train.csv")
    le = LabelEncoder().fit(official["model"])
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
        f"official rows={len(official)} prompts={len(uniq)} | fit {len(fit_set)}p/{len(fit_idx)}r | "
        f"holdout {len(hold_set)}p/{len(hold_idx)}r | disjoint={not bool(set(fit_idx) & set(hold_idx))}"
    )
    log(f"canonical labels (LabelEncoder, alphabetical): {labels}")

    # ---------------- 2. eval sets ----------------
    matched = pd.read_parquet(
        IN / "matched_clean/nlm_matched_clean.parquet", columns=["text", "model"]
    )
    y_mat = le.transform(matched["model"].tolist())
    m_text = ["" if pd.isna(x) else str(x) for x in matched["text"]]
    clean_idx = np.load(CLEAN_IDX_PATH)
    y_clean = y_mat[clean_idx]
    log(f"matched-clean FULL={len(matched)} STRICT-CLEAN={len(clean_idx)}")
    log(
        f"official FULL={len(official)} (NOTE: includes {len(fit_idx)} TRAIN rows -> contaminated; "
        f"only the {len(hold_idx)}-row holdout is honest)"
    )

    # ---------------- 3. TRAIN assembly + decontamination (exp38 mirror) ----------------
    pool = pd.read_parquet(
        IN / "open_pool/ntl_open_pool.parquet", columns=["text", "model", "flag_train_prompt_regen"]
    )
    pool = pool[~pool["flag_train_prompt_regen"].astype(bool)].copy()
    e1 = pd.read_csv(IN / "external/ntl_extra_passages_claude.csv")[["text", "model"]]
    e2 = pd.read_csv(IN / "external/passages.csv").rename(columns={"served_model": "model"})[
        ["text", "model"]
    ]
    e3 = pd.read_csv(IN / "external/ntl_gpt_passages.csv")[["text", "model"]]
    external = pd.concat([e1, e2, e3], ignore_index=True)
    external["model"] = external["model"].map(NAME_MAP).fillna(external["model"])
    log(f"filtered pool={len(pool)} external={len(external)}")

    hold_texts = official["text"].iloc[hold_idx].astype(str)
    hold_exact = set(hold_texts.tolist())
    hold_norm = {norm_key(t) for t in hold_texts}
    m_exact = set(m_text)
    m_norm = {norm_key(t) for t in m_text}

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
    keep = raw["model"].isin(labels)
    n_bad = int((~keep).sum())
    raw = raw[keep].copy()
    txt = raw["text"]
    k_norm = txt.map(norm_key)
    hx = txt.isin(hold_exact)
    hn = k_norm.isin(hold_norm)
    mx = txt.isin(m_exact)
    mn = k_norm.isin(m_norm)
    n_hx, n_hn = int(hx.sum()), int((hn & ~hx).sum())
    n_mx, n_mn = int(mx.sum()), int((mn & ~mx).sum())
    drop = hx | hn | mx | mn
    n_drop = int(drop.sum())
    raw = raw[~drop].copy().reset_index(drop=True)
    before_intra = len(raw)
    raw = raw[~raw["text"].map(norm_key).duplicated()].copy().reset_index(drop=True)
    dedup = dict(
        raw_rows=n_raw,
        bad_label_dropped=n_bad,
        holdout_exact_dropped=n_hx,
        holdout_normonly_dropped=n_hn,
        matched_exact_dropped=n_mx,
        matched_normonly_dropped=n_mn,
        total_dropped_union=n_drop,
        intra_train_dedup_dropped=before_intra - len(raw),
        final_train_rows=len(raw),
        final_by_source=raw["_src"].value_counts().to_dict(),
    )
    log("--- Dedup TRAIN vs HOLDOUT texts + matched_clean (exact + ws-normalized) ---")
    for k, v in dedup.items():
        log(f"  {k}: {v}")

    y_train = le.transform(raw["model"].tolist())
    train_texts = raw["text"].tolist()
    off_texts = ["" if pd.isna(x) else str(x) for x in official["text"]]
    hold_texts_list = hold_texts.tolist()
    clean_texts_list = [m_text[i] for i in clean_idx]
    log(
        f"FINAL TRAIN={len(train_texts)} | HOLDOUT={len(hold_texts_list)} | CALIB(clean)={len(clean_texts_list)}"
    )

    # ---------------- 4. per-config LinearSVC readout ----------------
    results: dict[str, dict] = {}
    headline_probs: dict[str, np.ndarray] = {}
    headline_convergence: list[str] = []
    per_view_headline: dict[str, dict] = {}

    for cfg in CONFIGS:
        key = cfg["key"]
        log("")
        log(f"===== CONFIG {key} :: {cfg['note']} =====")
        t_cfg = time.time()
        vecs = []
        train_views, eval_views = {}, {}

        # fit vectorizers on TRAIN only
        for name, nmin, nmax, maxf, w in META_VIEWS:
            how = "shape" if name == "shape" else "function" if name == "small" else "identity"
            tv = preprocess(train_texts, how)
            vec = make_vec(name, nmin, nmax, maxf, cfg)
            log(
                f"  fitting TF-IDF '{name}' (analyzer={vec.analyzer}, lowercase={cfg['lowercase']}, "
                f"{nmin}-{nmax}, maxf={maxf}, w={w}) on {len(tv)} rows ..."
            )
            vec.fit(tv)
            train_views[name] = tv
            vecs.append(vec)
            log(f"    vocab={len(vec.vocabulary_)}")

        # combined weighted hstack
        def build_X(view_lists) -> sparse.csr_matrix:
            parts = [
                vecs[i].transform(view_lists[name]) * META_VIEWS[i][4]
                for i, (name, *_rest) in enumerate(META_VIEWS)
            ]
            return sparse.hstack(parts, format="csr")

        Xtr = build_X(train_views)
        log(f"  X_train combined: {Xtr.shape} nnz={Xtr.nnz}")
        comb, conv = fit_linearsvc(Xtr, y_train, f"combined[{key}]")
        if key == HEADLINE:
            headline_convergence = conv
        del Xtr
        gc.collect()

        # prepare eval view texts once
        eval_sets = {
            "matched_full": (m_text, "identity"),
            "matched_clean": (clean_texts_list, "identity"),
            "holdout": (hold_texts_list, "identity"),
            "official_full": (off_texts, "identity"),
        }
        # For char/shape/small views the *preprocessed* text differs per view.
        view_texts = {}
        for eset, (texts, _how) in eval_sets.items():
            view_texts[eset] = {}
            for name, *_r in META_VIEWS:
                how = "shape" if name == "shape" else "function" if name == "small" else "identity"
                view_texts[eset][name] = preprocess(texts, how)

        probs_cfg: dict[str, np.ndarray] = {}
        ba_cfg: dict[str, float] = {}
        for eset in eval_sets:
            Xev = build_X(view_texts[eset])
            d = comb.decision_function(Xev)
            p = softmax(d)
            probs_cfg[eset] = p
            yv = {
                "matched_full": y_mat,
                "matched_clean": y_clean,
                "holdout": y_hold,
                "official_full": y_off,
            }[eset]
            ba = float(balanced_accuracy_score(yv, p.argmax(1)))
            fb = fast_ba(yv, p.argmax(1))
            ba_cfg[eset] = ba
            log(f"  [{eset:14s}] combined BA={ba:.6f} (fast_ba={fb:.6f})")
            del Xev, d
            gc.collect()

        # per-view sanity for headline (combined should not be below best single view)
        if key == HEADLINE:
            for i, (name, nmin, nmax, maxf, w) in enumerate(META_VIEWS):
                tv = train_views[name]
                Xv = vecs[i].transform(tv) * w
                mdl, _ = fit_linearsvc(Xv, y_train, f"per-view[{name}]")
                del Xv
                gc.collect()
                pv = {}
                for eset in ["matched_full", "holdout"]:
                    Xev = vecs[i].transform(view_texts[eset][name]) * w
                    pv[eset] = softmax(mdl.decision_function(Xev))
                    del Xev
                b_m = float(balanced_accuracy_score(y_mat, pv["matched_full"].argmax(1)))
                b_h = float(balanced_accuracy_score(y_hold, pv["holdout"].argmax(1)))
                per_view_headline[name] = dict(matched_full=b_m, holdout=b_h)
                log(f"    per-view[{name:6s}] matched_full BA={b_m:.6f} holdout BA={b_h:.6f}")
                del mdl, pv
                gc.collect()

        # per-class recall for headline on each eval set
        pc = {}
        if key == HEADLINE:
            for eset, yv in [
                ("matched_full", y_mat),
                ("matched_clean", y_clean),
                ("holdout", y_hold),
                ("official_full", y_off),
            ]:
                pc[eset] = per_class_recall(yv, probs_cfg[eset].argmax(1), labels)
            log("  per-class recall (headline, matched-clean STRICT-CLEAN):")
            for lab in labels:
                r = pc["matched_clean"][lab]
                log(
                    f"    {lab:26s} support={r['support']:4d} recall="
                    f"{(r['recall'] if r['recall'] is not None else float('nan')):.3f}"
                )

        results[key] = dict(
            note=cfg["note"],
            config=dict(
                char_analyzer=cfg["char_analyzer"],
                lowercase=cfg["lowercase"],
                word_pattern=cfg["word_pattern"],
            ),
            ba=ba_cfg,
            per_class=pc,
            convergence_warnings=conv,
            runtime_s=float(time.time() - t_cfg),
        )

        if key == HEADLINE:
            headline_probs = probs_cfg
            np.savez_compressed(
                OUT / "linearsvc_decontam_probs.npz",
                **{f"probs_{k}": v.astype(np.float32) for k, v in probs_cfg.items()},
                y_matched_full=y_mat.astype(np.int32),
                y_matched_clean=y_clean.astype(np.int32),
                y_holdout=y_hold.astype(np.int32),
                y_official_full=y_off.astype(np.int32),
                clean_idx=clean_idx.astype(np.int32),
                hold_idx=hold_idx.astype(np.int32),
                labels=np.array(labels),
            )
        else:
            np.savez_compressed(
                OUT / f"linearsvc_decontam_probs__{key}.npz",
                **{f"probs_{k}": v.astype(np.float32) for k, v in probs_cfg.items()},
            )
        del probs_cfg, comb, vecs, train_views, view_texts
        gc.collect()
        log(f"  config {key} done in {time.time() - t_cfg:.1f}s")

    # ---------------- 5. calibration on STRICT-CLEAN only -> holdout ----------------
    log("")
    log("===== exp24-style calibration: fit ONLY on matched-clean STRICT-CLEAN subset =====")
    L_clean = np.log(np.clip(headline_probs["matched_clean"], EPS, 1.0))
    A, B = stratified_split(y_clean, SEED)
    cA, scA = inner_cv_C(L_clean, y_clean, A)
    cB, scB = inner_cv_C(L_clean, y_clean, B)
    log(f"  inner-CV C on A: { {k: round(v, 6) for k, v in scA.items()} } -> C={cA}")
    log(f"  inner-CV C on B: { {k: round(v, 6) for k, v in scB.items()} } -> C={cB}")
    clfA = LogisticRegression(C=cA, max_iter=2000, class_weight="balanced").fit(
        L_clean[A], y_clean[A]
    )
    clfB = LogisticRegression(C=cB, max_iter=2000, class_weight="balanced").fit(
        L_clean[B], y_clean[B]
    )
    fitA_B = float(fast_ba(y_clean[B], clfA.predict_proba(L_clean[B]).argmax(1)))
    fitB_A = float(fast_ba(y_clean[A], clfB.predict_proba(L_clean[A]).argmax(1)))
    base_A = float(fast_ba(y_clean[A], headline_probs["matched_clean"][A].argmax(1)))
    base_B = float(fast_ba(y_clean[B], headline_probs["matched_clean"][B].argmax(1)))
    log(
        f"  clean A={base_A:.6f} B={base_B:.6f} | A-fit->B={fitA_B:.6f} ({fitA_B - base_B:+.6f}) | "
        f"B-fit->A={fitB_A:.6f} ({fitB_A - base_A:+.6f})"
    )
    cal_stable = (fitA_B > base_B) and (fitB_A > base_A)

    L_hold = np.log(np.clip(headline_probs["holdout"], EPS, 1.0))
    cal_hold = clfA.predict_proba(L_hold)
    hold_before = results[HEADLINE]["ba"]["holdout"]
    hold_after = float(balanced_accuracy_score(y_hold, cal_hold.argmax(1)))
    log(
        f"  >>> HOLDOUT BA before cal={hold_before:.6f} -> after A-cal={hold_after:.6f} "
        f"(delta {hold_after - hold_before:+.6f}) <<<"
    )
    np.save(OUT / "linearsvc_decontam_calibrated_holdout.npy", cal_hold.astype(np.float32))

    # ---------------- 6. comparison / verdict ----------------
    log("")
    log("===== COMPARISON vs exp28 SGD=0.4634 / prefit LinearSVC=0.7281 / target=0.765 =====")
    for key, r in results.items():
        b = r["ba"]
        log(
            f"  {key:24s} matched_full={b['matched_full']:.6f} matched_clean={b['matched_clean']:.6f} "
            f"holdout={b['holdout']:.6f} official_full(CONTAM)={b['official_full']:.6f}"
        )
    hb = results[HEADLINE]["ba"]

    def _verdict(v: float) -> str:
        if abs(v - REF_PREFIT_7281) <= 0.03:
            return "RECOVERS prefit 0.728 -> OPTIMIZER was the cause; leakage NOT needed"
        if abs(v - REF_SGD_4634) <= 0.03:
            return "COLLAPSES to exp28 SGD 0.46 -> prefit strength is data-overlap-specific"
        return f"INTERMEDIATE ({v:.4f}); neither clean recovery nor full collapse"

    verdict_main = _verdict(hb["matched_clean"])
    verdict_clean = _verdict(hb["matched_clean"])
    verdict_hold = _verdict(hb["holdout"])
    log(
        f"  HEADLINE matched-clean FULL: {hb['matched_full']:.6f} -> {_verdict(hb['matched_full'])}"
    )
    log(f"  HEADLINE matched-clean STRICT: {hb['matched_clean']:.6f} -> {verdict_clean}")
    log(f"  HEADLINE official HOLDOUT 539: {hb['holdout']:.6f} -> {verdict_hold}")
    log(f"  >=0.765 on prompt-disjoint holdout (before cal)? {hb['holdout'] >= TARGET}")
    log(f"  >=0.765 on prompt-disjoint holdout (after cal)? {hold_after >= TARGET}")
    log(
        f"  combined >= best single view on matched_full? "
        f"{hb['matched_full'] >= max(v['matched_full'] for v in per_view_headline.values())}"
    )

    # ---------------- 7. meta ----------------
    meta = dict(
        experiment="40_linearsvc_decontaminated",
        goal="controlled ablation: LinearSVC(C=0.5,balanced) prefit recipe on decontaminated rows",
        seed=SEED,
        canonical_labels=labels,
        reference=dict(exp28_sgd=REF_SGD_4634, prefit_readout=REF_PREFIT_7281, target_ge=TARGET),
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
        dedup=dedup,
        split=dict(
            n_fit_prompts=len(fit_set),
            n_holdout_prompts=len(hold_set),
            n_fit_rows=len(fit_idx),
            n_holdout_rows=len(hold_idx),
            prompt_sets_disjoint=True,
            row_sets_disjoint=True,
        ),
        n_eval=dict(
            matched_full=len(matched),
            matched_clean=len(clean_idx),
            holdout=len(hold_idx),
            official_full=len(official),
        ),
        per_view_headline=per_view_headline,
        results=results,
        calibration=dict(
            fit_on="matched_clean STRICT-CLEAN (clean_subset_indices.npy) only",
            n_rows=len(clean_idx),
            method="logreg_logprobs_balanced_innerCV_C (exp24-style)",
            C_A=cA,
            C_B=cB,
            inner_cv_A=scA,
            inner_cv_B=scB,
            base_A=base_A,
            base_B=base_B,
            fitA_B=fitA_B,
            fitB_A=fitB_A,
            stable_on_clean=cal_stable,
            holdout_before=hold_before,
            holdout_after_A=hold_after,
            holdout_delta=hold_after - hold_before,
        ),
        verdict=dict(
            primary=verdict_main,
            matched_clean=verdict_clean,
            holdout=verdict_hold,
            headline_matched_full=hb["matched_full"],
            headline_matched_clean=hb["matched_clean"],
            headline_holdout=hb["holdout"],
            headline_official_full_contaminated=hb["official_full"],
            holdout_ge_target_before=bool(hb["holdout"] >= TARGET),
            holdout_ge_target_after=bool(hold_after >= TARGET),
            combined_ge_best_single_view=bool(
                hb["matched_full"] >= max(v["matched_full"] for v in per_view_headline.values())
            ),
        ),
        caveats=[
            "official FULL 2699 includes the 2160 train fit rows: contaminated, not an eval",
            "only the 539-row prompt-disjoint holdout and the deduped matched-clean rows are honest",
            "prefit pool_v4n raw text unavailable: its 0.728 may itself be an overlap artifact",
            "no apex source weights (pool x0.35) used; class_weight='balanced' only, for a controlled ablation",
            "single 30-prompt holdout slice (seed 42): small-sample variance, no multi-seed CI",
            "no Kaggle push / no submission",
        ],
        runtime_s=float(time.time() - t0),
    )
    (OUT / "linearsvc_decontam_meta.json").write_text(json.dumps(meta, indent=2))
    log("")
    log(f"Saved {OUT / 'linearsvc_decontam_meta.json'} (+ probs npz files)")
    log(f"total runtime {time.time() - t0:.1f}s")
    log("Experiment 40 complete.")


if __name__ == "__main__":
    main()
