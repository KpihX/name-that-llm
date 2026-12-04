#!/usr/bin/env python3
"""57_abdullah_holdout.py -- fresh hard-class passages (abdullah1afify/ntl-generations).

QUESTION
--------
Does adding abdullah's fresh-prompt passages for the collapsed hard classes
(glm-5.3, glm-5.3-flash, gemini-3.7-flash; kimi-k3 is NOT in this dataset) to a
leak-free TRAIN lift the 539-row prompt-disjoint holdout BA above the current
best honest 0.595083 (exp56: centred embeddings + leak-free ensemble + Hungarian)?

STRICT PROTOCOL (no label leakage, no calibration on holdout labels)
-------------------------------------------------------------------
HOLDOUT = 539 official rows, exactly the 30 listed prompts. NEVER fit/tune on them.
TRAIN   = official fit rows (2160, 120 prompts) + abdullah passages deduplicated
          (exact + whitespace-normalized) against: holdout texts, ALL official
          train texts, matched_clean, open_pool, external. Intra-abdullah ws-dedup.
READOUT = exp40-faithful 4-view TF-IDF + LinearSVC(C=0.5, balanced, max_iter=5000,
          dual=True) -> decision_function -> softmax.
EVAL    = absolute BA on the 539 holdout; then Hungarian one-per-prompt; then
          blends with cached leak-free ensemble probs and centred embedding
          probs (w grid), each with Hungarian. Per-class recall reported.
CONTROL = identical readout trained on official-fit rows ONLY (no abdullah), to
          isolate the marginal effect of adding the passages.
No Kaggle action. Native shell only.
"""

from __future__ import annotations

import json
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
IN = ROOT / "assets/inputs"
ABD = IN / "abdullah"

SEED = 42
NCLASS = 18
EPS = 1e-12
TARGET = 0.765
REF_BEST = 0.595083  # exp56 best honest leak-free
REF_EXP40 = 0.480204  # exp40 faithful LinearSVC holdout
C_SVC = 0.5
MAX_ITER = 5000
HOLD_IDS = [
    "p000",
    "p002",
    "p003",
    "p004",
    "p020",
    "p024",
    "p025",
    "p027",
    "p033",
    "p037",
    "p070",
    "p078",
    "p079",
    "p081",
    "p082",
    "p085",
    "p087",
    "p090",
    "p091",
    "p105",
    "p111",
    "p120",
    "p123",
    "p124",
    "p125",
    "p126",
    "p129",
    "p130",
    "p134",
    "p143",
]
HARD = ["gemini-3.7-flash", "kimi-k3", "glm-5.3", "glm-5.3-flash"]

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
    "openai/gpt-5.5-2026-04-23": "gpt-5.5",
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
WORD_PATTERN = r"(?u)\b\w+\b|[^\w\s]"  # exp40 apex_char_lowerF config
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


def make_vec(name, nmin, nmax, maxf) -> TfidfVectorizer:
    analyzer = "char" if name in ("char", "shape") else "word"
    opts = dict(
        analyzer=analyzer,
        ngram_range=(nmin, nmax),
        lowercase=False,
        sublinear_tf=True,
        min_df=2,
        max_features=maxf,
        dtype=np.float32,
    )
    if analyzer == "word":
        opts["token_pattern"] = WORD_PATTERN
    return TfidfVectorizer(**opts)


def fast_ba(y: np.ndarray, pred: np.ndarray) -> float:
    cm = np.bincount(y * NCLASS + pred, minlength=NCLASS * NCLASS).reshape(NCLASS, NCLASS)
    support = cm.sum(1).astype(float)
    recalls = np.divide(np.diag(cm).astype(float), support, out=np.zeros(NCLASS), where=support > 0)
    return float(recalls[support > 0].mean())


def per_class_recall(y: np.ndarray, pred: np.ndarray, labels: list[str]) -> dict:
    cm = np.bincount(y * NCLASS + pred, minlength=NCLASS * NCLASS).reshape(NCLASS, NCLASS)
    out = {}
    for c, lab in enumerate(labels):
        s = int(cm[c].sum())
        out[lab] = dict(
            support=s, correct=int(cm[c, c]), recall=(float(cm[c, c] / s) if s > 0 else None)
        )
    return out


def softmax(d: np.ndarray) -> np.ndarray:
    e = np.exp(d - d.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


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
        f"    {tag}: {'WARN ' + str(len(conv)) + ' convergence warning(s), first: ' + conv[0] if conv else 'converged, no warnings'}"
    )
    return model, conv


def group_center(E: np.ndarray, prompt_ids: np.ndarray) -> np.ndarray:
    out = E.copy()
    for p in np.unique(prompt_ids):
        idx = np.where(prompt_ids == p)[0]
        if len(idx) > 1:
            out[idx] -= E[idx].mean(axis=0, keepdims=True)
    return out


def hungarian(P: np.ndarray, group_ids: np.ndarray) -> np.ndarray:
    """One-per-prompt assignment: at most one passage assigned per model class.
    Full 18-column rectangular assignment (robust for 17-row groups too)."""
    out = np.zeros(P.shape[0], dtype=np.int64)
    C = -np.log(np.clip(P, EPS, 1.0))
    cols = np.arange(P.shape[1])
    for gid in np.unique(group_ids):
        idx = np.where(group_ids == gid)[0]
        if len(idx) <= P.shape[1]:
            r, c = linear_sum_assignment(C[np.ix_(idx, cols)])
            out[idx[r]] = c
        else:  # more rows than classes (not expected here)
            cc = np.arange(len(idx)) % P.shape[1]
            r, c = linear_sum_assignment(C[np.ix_(idx, cc)])
            out[idx[r]] = cc[c]
    return out


def hungarian_exp56(P: np.ndarray, group_ids: np.ndarray) -> np.ndarray:
    """Exact exp56 variant (only first n classes available to an n-row group),
    used to reproduce the 0.595083 anchor."""
    out = np.zeros(P.shape[0], dtype=np.int64)
    C = -np.log(np.clip(P, EPS, 1.0))
    for gid in np.unique(group_ids):
        idx = np.where(group_ids == gid)[0]
        cols = np.arange(P.shape[1])[: len(idx)]
        r, c = linear_sum_assignment(C[np.ix_(idx, cols)])
        out[idx[r]] = cols[c]
    return out


def evaluate(
    P: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    labels: list[str],
    tag: str,
    use_exp56: bool = False,
) -> dict:
    base = float(balanced_accuracy_score(y, P.argmax(1)))
    pred = hungarian_exp56(P, groups) if use_exp56 else hungarian(P, groups)
    hun = float(balanced_accuracy_score(y, pred))
    hard_before = {k: per_class_recall(y, P.argmax(1), labels)[k]["recall"] for k in HARD}
    hard_after = {k: per_class_recall(y, pred, labels)[k]["recall"] for k in HARD}
    log(
        f"  [{tag:38s}] argmax={base:.6f} hungarian={hun:.6f} delta={hun - base:+.6f} "
        f"vs0.595083={hun - REF_BEST:+.6f} >=0.765? {hun >= TARGET}"
    )
    log(
        f"      hard recall (argmax -> hungarian): "
        + " | ".join(
            f"{k}: {hard_before[k] if hard_before[k] is not None else float('nan'):.3f}"
            f"->{hard_after[k] if hard_after[k] is not None else float('nan'):.3f}"
            for k in HARD
        )
    )
    return dict(
        tag=tag,
        argmax_ba=base,
        hungarian_ba=hun,
        delta=hun - base,
        delta_vs_best=hun - REF_BEST,
        ge_target=bool(hun >= TARGET),
        hard_recall_argmax={
            k: (None if hard_before[k] is None else float(hard_before[k])) for k in HARD
        },
        hard_recall_hungarian={
            k: (None if hard_after[k] is None else float(hard_after[k])) for k in HARD
        },
        per_class=per_class_recall(y, pred, labels),
    )


def build_readout(
    train_texts: list[str],
    y_train: np.ndarray,
    texts_by_set: dict[str, list[str]],
    y_by_set: dict[str, np.ndarray],
    tag: str,
) -> tuple[np.ndarray, dict]:
    """Fit 4 TF-IDF views on train_texts only, LinearSVC, return probs per eval set."""
    t0 = time.time()
    log(f"--- building readout [{tag}] on {len(train_texts)} train rows ---")
    train_views = {}
    vecs = []
    for name, nmin, nmax, maxf, w in META_VIEWS:
        how = "shape" if name == "shape" else "function" if name == "small" else "identity"
        tv = preprocess(train_texts, how)
        vec = make_vec(name, nmin, nmax, maxf)
        vec.fit(tv)
        train_views[name] = tv
        vecs.append(vec)
        log(f"    view[{name:6s}] vocab={len(vec.vocabulary_):>7d} w={w}")

    def build_X(view_lists) -> sparse.csr_matrix:
        return sparse.hstack(
            [
                vecs[i].transform(view_lists[name]) * META_VIEWS[i][4]
                for i, (name, *_r) in enumerate(META_VIEWS)
            ],
            format="csr",
        )

    Xtr = build_X(train_views)
    log(f"    X_train={Xtr.shape} nnz={Xtr.nnz}")
    comb, conv = fit_linearsvc(Xtr, y_train, tag)
    del Xtr

    probs = {}
    for eset, texts in texts_by_set.items():
        ev = {
            name: preprocess(
                texts, "shape" if name == "shape" else "function" if name == "small" else "identity"
            )
            for name, *_r in META_VIEWS
        }
        Xev = build_X(ev)
        probs[eset] = softmax(comb.decision_function(Xev))
        del Xev, ev
    log(f"    readout [{tag}] done in {time.time() - t0:.1f}s")
    return probs, dict(
        convergence_warnings=conv, runtime_s=float(time.time() - t0), n_train=len(train_texts)
    )


def main() -> None:
    t0 = time.time()
    log("=== 57 -- abdullah fresh hard-class passages on leak-free 539-row holdout ===")
    log(
        f"target={TARGET} ref_best_exp56={REF_BEST} ref_exp40={REF_EXP40} | "
        f"seed={SEED} C={C_SVC} max_iter={MAX_ITER} dual=True"
    )

    # ---- 1. canonical space + holdout (NEVER trained/tuned on) ----
    official = pd.read_csv(IN / "name-that-llm/train.csv")
    le = LabelEncoder().fit(official["model"])
    labels = le.classes_.tolist()
    assert len(labels) == NCLASS
    y_off = le.transform(official["model"].tolist())
    prompts = official["prompt_id"].to_numpy()
    is_hold = np.isin(prompts, HOLD_IDS)
    fit_idx, hold_idx = np.where(~is_hold)[0], np.where(is_hold)[0]
    y_fit, y_hold = y_off[fit_idx], y_off[hold_idx]
    ph = prompts[hold_idx]
    pf = prompts[fit_idx]
    log(
        f"official rows={len(official)} | FIT={len(fit_idx)}r/{len(np.unique(pf))}p "
        f"| HOLDOUT={len(hold_idx)}r/{len(np.unique(ph))}p (disjoint)"
    )
    log(f"canonical labels: {labels}")

    # ---- 2. load abdullah (3 sources) ----
    files = {
        "ntl_generations.csv": "gen",
        "ntl_claude_plain.csv": "claude",
        "ntl_fal_paid.csv": "fal_paid",
    }
    frames = []
    for fname, src in files.items():
        df = pd.read_csv(ABD / fname)
        df = df[["text", "label"]].copy()
        df["model"] = df["label"].map(NAME_MAP).fillna(df["label"])
        df["_src"] = src
        frames.append(df)
        vc = df["model"].value_counts().to_dict()
        log(f"source[{src:8s}] rows={len(df)} labels={vc}")
        log(f"    hard-class counts: " + " | ".join(f"{k}={int(vc.get(k, 0))}" for k in HARD))
    abd = pd.concat(frames, ignore_index=True)
    abd["text"] = abd["text"].fillna("").astype(str)
    abd = abd[abd["text"].str.len() > 0].copy()
    raw_label_counts = abd["model"].value_counts().to_dict()
    n_raw = len(abd)
    bad = ~abd["model"].isin(labels)
    n_bad = int(bad.sum())
    if n_bad:
        log(
            f"[WARN] dropping {n_bad} abdullah rows with labels outside canonical 18: "
            f"{abd.loc[bad, 'model'].value_counts().to_dict()}"
        )
    abd = abd[~bad].copy().reset_index(drop=True)
    log(
        f"abdullah raw rows={n_raw} empty/na dropped accordingly, bad-label dropped={n_bad}, "
        f"usable={len(abd)}"
    )

    # ---- 3. dedup audit: abdullah vs holdout / official / matched_clean / pool / external ----
    hold_texts = official["text"].iloc[hold_idx].astype(str)
    off_texts_all = official["text"].astype(str)
    hold_exact = set(hold_texts.tolist())
    hold_norm = {norm_key(t) for t in hold_texts}
    off_exact = set(off_texts_all.tolist())
    off_norm = {norm_key(t) for t in off_texts_all}
    matched = pd.read_parquet(
        IN / "matched_clean/nlm_matched_clean.parquet", columns=["text", "model"]
    )
    m_text = ["" if pd.isna(x) else str(x) for x in matched["text"]]
    m_exact, m_norm = set(m_text), {norm_key(t) for t in m_text}
    pool = pd.read_parquet(IN / "open_pool/ntl_open_pool.parquet", columns=["text"])
    p_text = ["" if pd.isna(x) else str(x) for x in pool["text"]]
    p_exact, p_norm = set(p_text), {norm_key(t) for t in p_text}
    e1 = pd.read_csv(IN / "external/ntl_extra_passages_claude.csv")[["text"]]
    e2 = pd.read_csv(IN / "external/passages.csv")[["text"]]
    e3 = pd.read_csv(IN / "external/ntl_gpt_passages.csv")[["text"]]
    ext_text = [
        "" if pd.isna(x) else str(x) for x in pd.concat([e1, e2, e3], ignore_index=True)["text"]
    ]
    ext_exact, ext_norm = set(ext_text), {norm_key(t) for t in ext_text}
    log(
        f"reference sets: holdout_exact={len(hold_exact)} official_exact={len(off_exact)} "
        f"matched_clean={len(m_exact)} open_pool={len(p_exact)} external={len(ext_exact)}"
    )

    txt = abd["text"]
    k_norm = txt.map(norm_key)
    masks = {
        "holdout_exact": txt.isin(hold_exact),
        "holdout_normonly": k_norm.isin(hold_norm) & ~txt.isin(hold_exact),
        "official_exact": txt.isin(off_exact),
        "official_normonly": k_norm.isin(off_norm) & ~txt.isin(off_exact),
        "matched_clean_exact": txt.isin(m_exact),
        "matched_clean_normonly": k_norm.isin(m_norm) & ~txt.isin(m_exact),
        "open_pool_exact": txt.isin(p_exact),
        "open_pool_normonly": k_norm.isin(p_norm) & ~txt.isin(p_exact),
        "external_exact": txt.isin(ext_exact),
        "external_normonly": k_norm.isin(ext_norm) & ~txt.isin(ext_exact),
    }
    drop_counts = {k: int(v.sum()) for k, v in masks.items()}
    drop = np.zeros(len(abd), dtype=bool)
    for v in masks.values():
        drop |= v.to_numpy()
    n_drop_union = int(drop.sum())
    abd = abd[~drop].copy().reset_index(drop=True)
    before_intra = len(abd)
    dup_intra = abd["text"].map(norm_key).duplicated().to_numpy()
    n_intra = int(dup_intra.sum())
    abd = abd[~dup_intra].copy().reset_index(drop=True)
    kept_label_counts = abd["model"].value_counts().to_dict()
    dedup = dict(
        raw_rows=n_raw,
        bad_label_dropped=n_bad,
        drop_counts_by_reason=drop_counts,
        total_dropped_union=n_drop_union,
        intra_abdullah_dedup_dropped=n_intra,
        final_kept_rows=len(abd),
        label_counts_raw=raw_label_counts,
        label_counts_kept=kept_label_counts,
        hard_label_counts_kept={k: int(kept_label_counts.get(k, 0)) for k in HARD},
        by_source_kept=abd["_src"].value_counts().to_dict(),
    )
    log("--- DEDUP AUDIT (abdullah text vs each reference; exact + ws-normalized) ---")
    for k, v in drop_counts.items():
        log(f"    {k:26s}: {v}")
    log(f"    union_dropped={n_drop_union} intra_abdullah_dedup={n_intra} final_kept={len(abd)}")
    log(
        f"    hard-class kept: "
        + " | ".join(f"{k}={dedup['hard_label_counts_kept'][k]}" for k in HARD)
    )
    log(f"    kept by source: {dedup['by_source_kept']}")

    # ---- 4. TRAIN sets ----
    abd_texts = abd["text"].tolist()
    y_abd = le.transform(abd["model"].tolist())
    train_texts = official["text"].iloc[fit_idx].astype(str).tolist() + abd_texts
    y_train = np.concatenate([y_fit, y_abd])
    log(
        f"TRAIN(with abdullah)={len(train_texts)} rows (official fit {len(fit_idx)} + abdullah {len(abd)})"
    )
    texts_by_set = {
        "holdout": ["" if pd.isna(x) else str(x) for x in official["text"].iloc[hold_idx]]
    }
    y_by_set = {"holdout": y_hold}

    # ---- 5. main readout: official fit + abdullah ----
    p_abd_sets, meta_abd = build_readout(
        train_texts, y_train, texts_by_set, y_by_set, "official_fit+abdullah"
    )
    P_abd = p_abd_sets["holdout"].astype(np.float32)
    np.save(OUT / "probs_abdullah_holdout.npy", P_abd)

    # ---- 6. control readout: official fit ONLY (no abdullah) ----
    P_ctrl = build_readout(
        official["text"].iloc[fit_idx].astype(str).tolist(),
        y_fit,
        texts_by_set,
        y_by_set,
        "official_fit_only_CONTROL",
    )[0]["holdout"].astype(np.float32)

    # ---- 7. cached leak-free ensemble + centred embedding probs (no abdullah, anchors) ----
    Pe = np.load(OUT / "probs_leakfree_ensemble_holdout.npy").astype(np.float64)
    if Pe.ndim == 3:
        Pe = Pe[0]
    E_fit = np.load(OUT / "E_official_fit.npy").astype(np.float64)
    E_hold = np.load(OUT / "E_holdout.npy").astype(np.float64)
    assert len(E_fit) == len(fit_idx) and len(E_hold) == len(hold_idx)
    Ec_fit, Ec_hold = group_center(E_fit, pf), group_center(E_hold, ph)
    sc = StandardScaler().fit(Ec_fit)
    Xf, Xh = sc.transform(Ec_fit), sc.transform(Ec_hold)
    Pcent = (
        LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)
        .fit(Xf, y_fit)
        .predict_proba(Xh)
    )

    # ---- 8. evaluation grid ----
    log("")
    log("=== EVAL on 539 holdout (no fit/tune on holdout labels) ===")
    results = []
    results.append(evaluate(P_abd, y_hold, ph, labels, "abdullah_svc_argmax/hungarian"))
    results.append(evaluate(P_ctrl, y_hold, ph, labels, "official_only_svc_CONTROL"))
    anchor = 0.7 * Pe + 0.3 * Pcent
    results.append(
        evaluate(
            anchor, y_hold, ph, labels, "exp56_anchor 0.7Pe+0.3Pcent (NO abdullah)", use_exp56=True
        )
    )
    results.append(evaluate(anchor, y_hold, ph, labels, "anchor robust-Hungarian (NO abdullah)"))
    for w in (0.2, 0.3, 0.5):
        results.append(
            evaluate((1 - w) * Pe + w * P_abd, y_hold, ph, labels, f"blend ensemble+abdullah w={w}")
        )
    for w in (0.2, 0.3, 0.5):
        results.append(
            evaluate(
                (1 - w) * anchor + w * P_abd,
                y_hold,
                ph,
                labels,
                f"blend 3way (ensemble+centred)+abdullah w={w}",
            )
        )
    for w in (0.2, 0.3, 0.5):
        results.append(
            evaluate(
                (1 - w) * Pe + w * Pcent,
                y_hold,
                ph,
                labels,
                f"anchor-sweep ensemble+centred w={w}",
                use_exp56=True,
            )
        )
    # control blends: same recipe but official-only SVC (isolates abdullah's marginal effect)
    for w in (0.2, 0.3, 0.5):
        results.append(
            evaluate(
                (1 - w) * anchor + w * P_ctrl,
                y_hold,
                ph,
                labels,
                f"CONTROL blend 3way + official-only SVC w={w}",
            )
        )

    best = max(results, key=lambda r: r["hungarian_ba"])
    best_abd = max(
        (
            r
            for r in results
            if "CONTROL" not in r["tag"]
            and "NO abdullah" not in r["tag"]
            and "anchor-sweep" not in r["tag"]
        ),
        key=lambda r: r["hungarian_ba"],
    )
    log("")
    log(
        f"BEST overall: {best['tag']} hungarian BA={best['hungarian_ba']:.6f} "
        f"vs 0.595083={best['hungarian_ba'] - REF_BEST:+.6f} >=0.765? {best['ge_target']}"
    )
    log(
        f"BEST with abdullah: {best_abd['tag']} hungarian BA={best_abd['hungarian_ba']:.6f} "
        f"vs 0.595083={best_abd['hungarian_ba'] - REF_BEST:+.6f} >=0.765? {best_abd['ge_target']}"
    )

    # hard-class recall deltas: anchor (no abdullah) vs best-with-abdullah
    anchor_r = next(r for r in results if r["tag"].startswith("exp56_anchor"))
    hard_delta = {
        k: dict(
            anchor_no_abdullah=anchor_r["hard_recall_hungarian"][k],
            best_with_abdullah=best_abd["hard_recall_hungarian"][k],
        )
        for k in HARD
    }
    log("HARD-CLASS RECALL (Hungarian): anchor(no abdullah) -> best(with abdullah)")
    for k in HARD:
        a, b = hard_delta[k]["anchor_no_abdullah"], hard_delta[k]["best_with_abdullah"]
        log(
            f"    {k:18s}: {a if a is None else round(a, 4)} -> {b if b is None else round(b, 4)}"
            f"  (delta={'N/A' if a is None or b is None else round(b - a, 4)})"
        )

    # save all probs for audit
    np.savez_compressed(
        OUT / "probs_abdullah_all.npz",
        probs_abdullah=P_abd.astype(np.float32),
        probs_official_only_ctrl=P_ctrl.astype(np.float32),
        probs_ensemble=Pe.astype(np.float32),
        probs_centred=Pcent.astype(np.float32),
        y_holdout=y_hold.astype(np.int32),
        groups=np.array(ph),
        labels=np.array(labels),
    )

    meta = {
        "script": "tmp/57_abdullah_holdout.py",
        "goal": "Does adding abdullah fresh hard-class passages lift holdout BA above 0.595083?",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "holdout": dict(
            rows=len(hold_idx),
            prompts=len(np.unique(ph)),
            prompt_ids=HOLD_IDS,
            leak_free=True,
            note="30 prompt-disjoint official rows; never fit/tuned on",
        ),
        "train": dict(
            with_abdullah_rows=len(train_texts),
            official_fit_rows=len(fit_idx),
            abdullah_kept_rows=len(abd),
            control_official_only_rows=len(fit_idx),
        ),
        "protocol": dict(
            char="char lowercase=False 3-5 250k w1.0",
            word="1-3 180k w0.7",
            shape="X/x char 2-6 60k w0.5",
            function="CONTENT word 1-3 50k w0.5",
            sublinear_tf=True,
            min_df=2,
            word_pattern=WORD_PATTERN,
            svc=f"LinearSVC(C={C_SVC}, balanced, max_iter={MAX_ITER}, dual=True)",
            decision_to_prob="softmax",
        ),
        "dedup_audit": dedup,
        "readout_meta": dict(abdullah=meta_abd),
        "results": results,
        "best_overall": dict(
            tag=best["tag"],
            hungarian_ba=best["hungarian_ba"],
            delta_vs_0_595083=best["hungarian_ba"] - REF_BEST,
            ge_target=best["ge_target"],
        ),
        "best_with_abdullah": dict(
            tag=best_abd["tag"],
            hungarian_ba=best_abd["hungarian_ba"],
            delta_vs_0_595083=best_abd["hungarian_ba"] - REF_BEST,
            ge_target=best_abd["ge_target"],
        ),
        "hard_class_recall_delta": hard_delta,
        "target": TARGET,
        "ge_target_any": any(r["ge_target"] for r in results),
        "caveats": [
            "kimi-k3 is NOT present in abdullah1afify/ntl-generations (0 fresh passages): its recall cannot improve from this data.",
            "All BAs are on the 539-row prompt-disjoint official holdout; no calibration fit on holdout labels.",
            "Hungarian assumes exactly one passage per model per prompt (true on 150/150 train prompts; hidden test structure unverifiable from 3-row stub).",
            "Centred embeddings use unlabeled embeddings only (transductive, no label leakage).",
            "Caching anchor Pe/Pcent from exp48/54 is leak-free by prior audits; new SVC trained only on official-fit + deduped abdullah.",
            "External/public data licence: CC BY 4.0 (abdullah1afify); upstream generation terms not public (best-effort).",
        ],
        "artifacts": [
            "assets/outputs/probs_abdullah_holdout.npy",
            "assets/outputs/probs_abdullah_all.npz",
            "assets/outputs/abdullah_holdout_meta.json",
            "tmp/57_abdullah_holdout.log",
        ],
    }
    (OUT / "abdullah_holdout_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    log(
        "saved assets/outputs/abdullah_holdout_meta.json + probs_abdullah_holdout.npy + probs_abdullah_all.npz"
    )
    log(f"EXPERIMENT 57 COMPLETE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
