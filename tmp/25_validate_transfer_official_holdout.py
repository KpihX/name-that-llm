#!/usr/bin/env python3
"""25_validate_transfer_official_holdout.py — does the exp22/24 recalibration map transfer?

Design (strict about labels, transparent about contaminated scores):
  * Prompt-grouped split of the OFFICIAL train (120 prompts fit / 30 prompts holdout),
    disjoint prompt_id by construction, verified in the log.
  * The calibration map is NEVER fit on official labels in the primary result: it is
    the exact exp24 artifact reproduced from matched-clean only (logistic regression
    on log-probs of the exp20 best blend, class_weight='balanced', C from inner CV).
  * exp20-style component probs are rebuilt for holdout rows:
      - svc_prefit readout and SVC bank are FIXED prefits (trained on a pool that
        included all 2699 official rows => their SCORES are contaminated; reported).
      - SGD and Qwen-HGB are REFIT on the 120-prompt fit portion + pool/external
        only, with NO holdout labels and NO holdout text used to fit them.
  * Inverse sanity check (explicitly labelled contaminated): fit the calibrator on
    the 120-prompt portion (its SGD/HGB scores are in-sample there) and apply it
    to the 30-prompt holdout — is the recalibration shape consistent in-domain?
  * Extra diagnostics: repeat the prompt-grouped split over 3 seeds (direction of
    the gain), and a "clean-only components" sub-blend (SGD + Qwen-HGB only).

Output: stdout (captured by tee into tmp/25_validate_transfer_official_holdout.log)
and assets/outputs/probs_transfer_validation_meta.json.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import hstack, vstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
TRAIN_PATH = ROOT / "assets/inputs/name-that-llm/train.csv"
MATCHED_PATH = ROOT / "assets/inputs/matched_clean/nlm_matched_clean.parquet"
POOL_PATH = ROOT / "assets/inputs/open_pool/ntl_open_pool.parquet"
PREFIT_DIR = ROOT / "assets/inputs/svc_prefit"
BANK_PATH = ROOT / "assets/inputs/svc_bank/prefit_198k_svc_bundle.joblib"
META_PATH = OUT / "probs_best_calibrated_meta.json"
BASE_PROBS_PATH = OUT / "probs_best_blend_matched.npy"
SAVED_CAL_PATH = OUT / "probs_best_calibrated_matched.npy"
SAVE_META = OUT / "probs_transfer_validation_meta.json"

SEED = 42
SEEDS = [42, 7, 123]
HOLDOUT_PROMPTS = 30
NCLASS = 18
EPS = 1e-12
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
BLEND_COMPONENTS = ["svc_prefit", "sgd", "bank", "qwen_hgb"]
BLEND_WEIGHTS = (0.67, 0.01, 0.25, 0.07)  # exp20 best, verified against saved base
EXPECTED_PERM = [13, 9, 10, 11, 12, 5, 6, 7, 8, 15, 16, 0, 1, 2, 3, 4, 17, 14]

CAVEAT_MAIN = (
    "Component scores svc_prefit and bank are CONTAMINATED: their prefits were "
    "trained on a pool including all 2699 official train rows, so an official-holdout "
    "BA built from them is NOT a clean generalization estimate. The calibration map "
    "itself was fit ONLY on matched-clean labels (never on official holdout labels). "
    "SGD and Qwen-HGB were refit on the 120-prompt fit portion + pool/external, "
    "with no holdout labels or text used in their fits."
)
CAVEAT_INVERSE = (
    "Inverse check is CONTAMINATED BY DESIGN: the calibrator is fit on official "
    "120-prompt fit rows (including their labels); SGD/HGB scores there are in-sample, "
    "and svc_prefit/bank scores there are prefit-contaminated. It only tests whether "
    "the recalibration SHAPE is consistent in-domain."
)
CAVEAT_CLEAN = (
    "Clean-only diagnostic uses only leakage-free refit components (SGD + Qwen-HGB) "
    "on the official holdout. Caveat: the matched-clean features used to fit THAT "
    "auxiliary map were produced by SGD/HGB models originally trained on all official "
    "rows, so the map has indirect exposure to official labels; base BA is also weak."
)

LINES: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LINES.append(msg)


def fast_ba(y: np.ndarray, pred: np.ndarray) -> float:
    cm = np.bincount(y * NCLASS + pred, minlength=NCLASS * NCLASS).reshape(NCLASS, NCLASS)
    correct = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    recalls = np.divide(correct, support, out=np.zeros(NCLASS), where=support > 0)
    return float(recalls[support > 0].mean())


def logp(a: np.ndarray) -> np.ndarray:
    return np.log(np.clip(a, EPS, 1.0))


def softmax(X: np.ndarray) -> np.ndarray:
    z = X - X.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def align_probs(p: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Reorder columns of p (classes = integer codes of its columns) to 0..17."""
    perm = [int(np.where(classes == c)[0][0]) for c in range(NCLASS)]
    return p[:, perm]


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
    for C in C_GRID:
        ss = []
        for tr, va in skf.split(L[fit_idx], y[fit_idx]):
            clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
            clf.fit(L[fit_idx][tr], y[fit_idx][tr])
            ss.append(fast_ba(y[fit_idx][va], clf.predict_proba(L[fit_idx][va]).argmax(1)))
        scores[str(C)] = float(np.mean(ss))
    best = max(scores, key=scores.get)
    return float(best), scores


def blend(comps: dict[str, np.ndarray]) -> np.ndarray:
    p = np.zeros_like(comps[BLEND_COMPONENTS[0]], dtype=np.float64)
    for name, w in zip(BLEND_COMPONENTS, BLEND_WEIGHTS):
        p += w * np.asarray(comps[name], dtype=np.float64)
    return p / p.sum(axis=1, keepdims=True)


# -------------------- transformations shared with exp18 / exp19 --------------------
FUNCTION_WORDS = frozenset(
    "a an the and or but if while although because as so than that which who whom whose "
    "this these those it its they them their theirs he him his she her hers we us our ours "
    "you your yours i me my mine in on at to from with without for of by over under between "
    "through into about is are was were be been being have has had do does did can could will "
    "would shall should may might must not no nor all any some each every both either neither "
    "other another such only also just very too more most less least here there when where "
    "why how what whether then now still yet even much many few little".split()
)


def shape_view(text: str) -> str:
    return re.sub(r"[^\W\d_]+", lambda m: "X" if m[0].isupper() else "x", text)


def function_view(text: str) -> str:
    return " ".join(
        t.lower() if (t.lower() in FUNCTION_WORDS or not t.isalnum()) else "CONTENT"
        for t in re.findall(r"\w+|[^\w\s]", text)
    )


def prepare(texts: list[str], name: str) -> list[str]:
    if name == "shape":
        return [shape_view(t) for t in texts]
    if name == "function":
        return [function_view(t) for t in texts]
    return list(texts)


def main() -> None:
    t0 = time.time()
    log("=== 25 — transfer of exp22/24 recalibration to leakage-free prompt holdout ===")
    log(
        f"seed={SEED} | prompt-grouped split {150 - HOLDOUT_PROMPTS}/{HOLDOUT_PROMPTS} prompts | seeds={SEEDS}"
    )
    log("CAVEAT: " + CAVEAT_MAIN)

    # --------------------------- canonical space ---------------------------
    official = pd.read_csv(TRAIN_PATH)
    le = LabelEncoder().fit(official["model"])
    canon = list(le.classes_)
    y_off = le.transform(official["model"])
    prompts = official["prompt_id"].to_numpy()
    uniq_prompts = np.unique(prompts)
    log(f"official rows={len(official)} unique_prompts={len(uniq_prompts)} classes={len(canon)}")
    if len(canon) != NCLASS:
        raise AssertionError(f"expected {NCLASS} classes, got {len(canon)}")
    log(f"canonical classes: {canon}")

    matched = pd.read_parquet(MATCHED_PATH)
    y_mat = le.transform(matched["model"].tolist())
    base_mat = np.load(BASE_PROBS_PATH)
    if base_mat.shape != (len(matched), NCLASS):
        raise AssertionError(f"base_mat shape {base_mat.shape}")
    L_mat = logp(base_mat)
    log(
        f"matched-clean rows={len(matched)} | base blend BA={fast_ba(y_mat, base_mat.argmax(1)):.6f} "
        f"(sklearn={balanced_accuracy_score(y_mat, base_mat.argmax(1)):.6f})"
    )

    cal_meta = json.loads(META_PATH.read_text())
    c_a = float(cal_meta["selected"]["C_A"])
    mA, mB = stratified_split(y_mat, SEED)
    clf_cal = LogisticRegression(C=c_a, max_iter=2000, class_weight="balanced").fit(
        L_mat[mA], y_mat[mA]
    )
    saved_cal = np.load(SAVED_CAL_PATH)
    saved_ba = fast_ba(y_mat, saved_cal.argmax(1))
    repro_ba = fast_ba(y_mat, clf_cal.predict_proba(L_mat).argmax(1))
    repro_agree = float((saved_cal.argmax(1) == clf_cal.predict_proba(L_mat).argmax(1)).mean())
    log(
        f"Reproduced deployed calibrator: method={cal_meta['method']} C_A={c_a}, "
        f"fit on matched-clean A half n={len(mA)}"
    )
    log(
        f"  saved artifact BA={saved_ba:.6f} (meta={cal_meta['selected']['full']:.6f}) | "
        f"refit BA={repro_ba:.6f} | argmax agreement={repro_agree:.6f}"
    )
    if repro_agree < 0.99:
        raise AssertionError(
            "failed to reproduce the saved calibrated artifact from meta parameters"
        )
    if list(clf_cal.classes_) != list(range(NCLASS)):
        raise AssertionError("calibrator classes != 0..17")

    # --------------------------- fixed prefit resources ---------------------------
    prefit_meta = json.loads((PREFIT_DIR / "metadata.json").read_text())
    z = np.load(PREFIT_DIR / "readout.npz", allow_pickle=True)
    coef, intercept = z["coef"], z["intercept"]
    svc_labels = list(prefit_meta["labels"])
    perm = [svc_labels.index(lbl) for lbl in canon]
    log(
        f"svc_prefit readout coef={coef.shape} | meta->canonical perm={perm} | "
        f"matches task map={perm == EXPECTED_PERM}"
    )
    if perm != EXPECTED_PERM:
        raise AssertionError("svc_prefit permutation differs from expected task map")

    view_specs = {v[0]: v for v in prefit_meta["views"]}
    vocabs: dict[str, dict] = {}
    idfs: dict[str, np.ndarray] = {}
    for name in ["char", "word", "shape", "small"]:
        vocabs[name] = {
            tok: i
            for i, tok in enumerate(
                json.loads((PREFIT_DIR / f"{name}-vocabulary.json").read_text())
            )
        }
        idfs[name] = np.load(PREFIT_DIR / f"{name}-idf.npy")

    def build_fixed_tfidf(view_name: str):
        _, nmin, nmax, _, weight = view_specs[view_name]
        vocab, idf = vocabs[view_name], idfs[view_name]
        if view_name in ("char", "shape"):
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(nmin, nmax), sublinear_tf=True)
        else:
            vec = TfidfVectorizer(
                analyzer="word",
                ngram_range=(nmin, nmax),
                token_pattern=r"(?u)\b\w\w+\b|[^\w\s]",
                sublinear_tf=True,
            )
        vec.vocabulary_ = vocab
        vec.fixed_vocabulary_ = True
        vec.idf_ = idf.astype(np.float64)
        tfidf = TfidfTransformer(sublinear_tf=True)
        tfidf.idf_ = vec.idf_
        tfidf._idf_diag = sparse.spdiags(
            vec.idf_, diags=0, m=len(vocab), n=len(vocab), format="csr"
        )
        vec._tfidf = tfidf
        return vec, float(weight)

    fixed_vecs = {name: build_fixed_tfidf(name) for name in ["char", "word", "shape", "small"]}

    def svc_prefit_probs(texts: list[str]) -> np.ndarray:
        views = {
            "char": texts,
            "word": texts,
            "shape": [shape_view(t) for t in texts],
            "small": [function_view(t) for t in texts],
        }
        parts = [
            fixed_vecs[n][0].transform(views[n]) * fixed_vecs[n][1]
            for n in ["char", "word", "shape", "small"]
        ]
        X = sparse.hstack(parts).tocsr()
        scores = X @ coef.T + intercept[None, :]
        return softmax(scores)[:, perm]

    bundle = joblib.load(BANK_PATH)
    bank_perm = [list(bundle["labels"]).index(lbl) for lbl in canon]

    def bank_probs(texts: list[str]) -> np.ndarray:
        parts = [vec.transform(prepare(texts, name)) * w for name, vec, w in bundle["views"]]
        X = hstack(parts).tocsr()
        scores = X @ bundle["coef"].T + bundle["intercept"][None, :]
        return softmax(scores)[:, bank_perm]

    # --------------------------- pool / external (exp18 / exp16) ---------------------------
    pool = pd.read_parquet(POOL_PATH)
    pool = pool[~pool["flag_train_prompt_regen"].astype(bool)]
    pool_sgd = (
        pool.groupby("model", group_keys=False).sample(frac=50000 / len(pool), random_state=42)
        if len(pool) > 50000
        else pool
    )
    pool_qwen = (
        pool.groupby("model", group_keys=False).sample(frac=30000 / len(pool), random_state=42)
        if len(pool) > 30000
        else pool
    )

    ext1 = pd.read_csv(ROOT / "assets/inputs/external/ntl_extra_passages_claude.csv")[
        ["text", "model"]
    ]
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
    y_pool_sgd = le.transform(pool_sgd["model"])
    y_ext = le.transform(external["model"])
    y_pool_qwen = le.transform(pool_qwen["model"])

    emb = np.load(OUT / "qwen_embeds_matched.npz")
    E_off, E_pool = emb["E_official"], emb["E_pool"]
    log(
        f"pool_sgd={len(pool_sgd)} ext={len(external)} pool_qwen={len(pool_qwen)} "
        f"| cached E_official={E_off.shape} E_pool={E_pool.shape}"
    )
    if E_off.shape[0] != len(official) or E_pool.shape[0] != len(pool_qwen):
        raise AssertionError("cached embedding rows do not match reproducible pool slices")

    def build_refit_components(fit_idx: np.ndarray, eval_idx: np.ndarray) -> dict[str, np.ndarray]:
        """SGD + Qwen-HGB refit on fit prompts only; fixed prefits scored on eval rows."""
        # --- SGD (exp18 pipeline, vectorizers fit on fit portion only) ---
        char_vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=20000, sublinear_tf=True
        )
        word_vec = TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), min_df=2, max_features=15000, sublinear_tf=True
        )
        texts_fit = official["text"].iloc[fit_idx].tolist()
        texts_eval = official["text"].iloc[eval_idx].tolist()
        X_fit = hstack(
            [char_vec.fit_transform(texts_fit), word_vec.fit_transform(texts_fit)]
        ).tocsr()
        X_ps = hstack(
            [char_vec.transform(pool_sgd["text"]), word_vec.transform(pool_sgd["text"])]
        ).tocsr()
        X_ext = hstack(
            [char_vec.transform(external["text"]), word_vec.transform(external["text"])]
        ).tocsr()
        X_eval = hstack([char_vec.transform(texts_eval), word_vec.transform(texts_eval)]).tocsr()
        X_train = vstack([X_fit, X_ps, X_ext]).tocsr()
        y_train = np.concatenate([y_off[fit_idx], y_pool_sgd, y_ext])
        sgd = SGDClassifier(
            loss="modified_huber", alpha=1e-4, max_iter=10, tol=1e-3, random_state=42, n_jobs=-1
        ).fit(X_train, y_train)
        p_sgd = align_probs(sgd.predict_proba(X_eval), sgd.classes_)

        # --- Qwen HGB (exp16 pipeline, scaler/model fit on fit portion + pool only) ---
        scaler = StandardScaler().fit(E_off[fit_idx])
        X_tr = np.vstack([scaler.transform(E_off[fit_idx]), scaler.transform(E_pool)])
        y_tr = np.concatenate([y_off[fit_idx], y_pool_qwen])
        hgb = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_depth=6, random_state=42
        ).fit(X_tr, y_tr)
        p_hgb = align_probs(hgb.predict_proba(scaler.transform(E_off[eval_idx])), hgb.classes_)

        return {
            "svc_prefit": svc_prefit_probs(texts_eval),
            "sgd": p_sgd,
            "bank": bank_probs(texts_eval),
            "qwen_hgb": p_hgb,
        }

    # --------------------------- primary prompt-grouped split (seed 42) ---------------------------
    rng = np.random.default_rng(SEED)
    perm_prompts = rng.permutation(uniq_prompts)
    hold_prompts = set(perm_prompts[:HOLDOUT_PROMPTS].tolist())
    fit_prompts = set(perm_prompts[HOLDOUT_PROMPTS:].tolist())
    log("\n=== Prompt-grouped split (seed 42) ===")
    log(
        f"  |fit prompts|={len(fit_prompts)} |holdout prompts|={len(hold_prompts)} "
        f"intersection={len(fit_prompts & hold_prompts)} union={len(fit_prompts | hold_prompts)}"
    )
    if fit_prompts & hold_prompts:
        raise AssertionError("prompt sets are not disjoint")
    fit_idx = np.where(np.isin(prompts, list(fit_prompts)))[0]
    hold_idx = np.where(np.isin(prompts, list(hold_prompts)))[0]
    log(
        f"  fit rows={len(fit_idx)} holdout rows={len(hold_idx)} row intersection={len(set(fit_idx) & set(hold_idx))} "
        f"classes fit={len(np.unique(y_off[fit_idx]))} holdout={len(np.unique(y_off[hold_idx]))}"
    )
    if set(fit_idx) & set(hold_idx):
        raise AssertionError("row indices are not disjoint")
    log(f"  holdout prompt_ids (sorted): {sorted(hold_prompts)}")

    log("\n=== Rebuilding exp20-style component probs for HOLDOUT rows (seed 42) ===")
    t_seed = time.time()
    comps_hold = build_refit_components(fit_idx, hold_idx)
    y_hold = y_off[hold_idx]
    for name in BLEND_COMPONENTS:
        p = comps_hold[name]
        log(
            f"  {name:>10s}: shape={p.shape} rowsum=[{p.sum(1).min():.6f},{p.sum(1).max():.6f}] "
            f"BA={fast_ba(y_hold, p.argmax(1)):.6f} "
            f"{'[PREFIT-CONTAMINATED]' if name in ('svc_prefit', 'bank') else '[refit: no holdout labels]'}"
        )
    base_hold = blend(comps_hold)
    L_hold = logp(base_hold)
    before = fast_ba(y_hold, base_hold.argmax(1))
    cal_hold = clf_cal.predict_proba(L_hold)
    after = fast_ba(y_hold, cal_hold.argmax(1))
    log(f"  elapsed {time.time() - t_seed:.1f}s")
    log("\n=== PRIMARY RESULT: matched-clean-fitted calibrator applied to prompt holdout ===")
    log(
        f"  holdout BA BEFORE recalibration: {before:.6f} (sklearn={balanced_accuracy_score(y_hold, base_hold.argmax(1)):.6f})"
    )
    log(
        f"  holdout BA AFTER  recalibration: {after:.6f} (sklearn={balanced_accuracy_score(y_hold, cal_hold.argmax(1)):.6f})"
    )
    log(
        f"  DELTA = {after - before:+.6f}  direction={'POSITIVE' if after > before else 'NON-POSITIVE'}"
    )
    log("  " + CAVEAT_MAIN)

    # --------------------------- inverse sanity check ---------------------------
    log("\n=== INVERSE SANITY: fit calibrator on 120-prompt fit portion, apply to holdout ===")
    log("  " + CAVEAT_INVERSE)
    t_inv = time.time()
    comps_fit = build_refit_components(fit_idx, fit_idx)  # in-sample for SGD/HGB on this portion
    base_fit = blend(comps_fit)
    L_fit = logp(base_fit)
    c_inv, inv_cv = inner_cv_C(L_fit, y_off[fit_idx], np.arange(len(fit_idx)))
    clf_inv = LogisticRegression(C=c_inv, max_iter=2000, class_weight="balanced").fit(
        L_fit, y_off[fit_idx]
    )
    inv_cal_hold = clf_inv.predict_proba(L_hold)
    inv_before = before
    inv_after = fast_ba(y_hold, inv_cal_hold.argmax(1))
    log(f"  inner-CV C grid: { {k: round(v, 5) for k, v in inv_cv.items()} } -> C={c_inv}")
    log(
        f"  fit-portion component BA={fast_ba(y_off[fit_idx], base_fit.argmax(1)):.6f} (in-sample, inflated)"
    )
    log(
        f"  holdout BA before={inv_before:.6f} after(inverse calibrator)={inv_after:.6f} "
        f"delta={inv_after - inv_before:+.6f}"
    )
    log(
        f"  argmax agreement matched-clean-cal vs inverse-cal on holdout="
        f"{float((cal_hold.argmax(1) == inv_cal_hold.argmax(1)).mean()):.6f}"
    )
    log(f"  elapsed {time.time() - t_inv:.1f}s")

    # --------------------------- clean-only diagnostic ---------------------------
    log("\n=== SECONDARY DIAGNOSTIC: leakage-free components only (SGD + Qwen-HGB) ===")
    log("  " + CAVEAT_CLEAN)
    clean_names = ["sgd", "qwen_hgb"]
    clean_w = np.array([0.01, 0.07], dtype=np.float64)
    clean_w /= clean_w.sum()
    mat_sgd = np.load(OUT / "probs_sgd_pool_ext.npy")
    mat_hgb = np.load(OUT / "probs_qwen_hgb.npy")
    clean_mat = clean_w[0] * mat_sgd + clean_w[1] * mat_hgb
    clean_mat /= clean_mat.sum(1, keepdims=True)
    L_clean_mat = logp(clean_mat)
    c_clean, clean_cv = inner_cv_C(L_clean_mat, y_mat, mA)
    clf_clean = LogisticRegression(C=c_clean, max_iter=2000, class_weight="balanced").fit(
        L_clean_mat[mA], y_mat[mA]
    )
    clean_hold = clean_w[0] * comps_hold["sgd"] + clean_w[1] * comps_hold["qwen_hgb"]
    clean_hold /= clean_hold.sum(1, keepdims=True)
    clean_before = fast_ba(y_hold, clean_hold.argmax(1))
    clean_after = fast_ba(y_hold, clf_clean.predict_proba(logp(clean_hold)).argmax(1))
    log(
        f"  matched-clean base BA={fast_ba(y_mat, clean_mat.argmax(1)):.6f} | inner-CV C={c_clean} -> "
        f"A->B CV={clean_cv[str(c_clean)]:.6f}"
    )
    log(
        f"  holdout base BA={clean_before:.6f} -> calibrated BA={clean_after:.6f} "
        f"delta={clean_after - clean_before:+.6f}"
    )

    # --------------------------- multi-seed prompt-grouped stability ---------------------------
    log(
        "\n=== STABILITY: prompt-grouped split repeated over seeds (matched-clean calibrator fixed) ==="
    )
    seed_rows: list[dict] = []
    for s in SEEDS:
        t_s = time.time()
        rs = np.random.default_rng(s)
        pp = rs.permutation(uniq_prompts)
        hp = set(pp[:HOLDOUT_PROMPTS].tolist())
        fp = set(pp[HOLDOUT_PROMPTS:].tolist())
        if fp & hp:
            raise AssertionError(f"seed {s}: prompts not disjoint")
        fi = np.where(np.isin(prompts, list(fp)))[0]
        hi = np.where(np.isin(prompts, list(hp)))[0]
        if s == SEED:
            b_s, y_s = base_hold, y_hold  # reuse the already-computed seed-42 components
        else:
            b_s = blend(build_refit_components(fi, hi))
            y_s = y_off[hi]
        b0 = fast_ba(y_s, b_s.argmax(1))
        b1 = fast_ba(y_s, clf_cal.predict_proba(logp(b_s)).argmax(1))
        seed_rows.append(
            dict(
                seed=s,
                n_fit=len(fi),
                n_holdout=len(hi),
                ba_before=float(b0),
                ba_after=float(b1),
                delta=float(b1 - b0),
                seconds=float(time.time() - t_s),
            )
        )
        log(
            f"  seed={s}: n_fit={len(fi)} n_hold={len(hi)} prompts_disjoint={not (fp & hp)} "
            f"before={b0:.6f} after={b1:.6f} delta={b1 - b0:+.6f} ({seed_rows[-1]['seconds']:.1f}s)"
        )
    gains = np.array([r["delta"] for r in seed_rows])
    log(
        f"  gain mean={gains.mean():+.6f} std={gains.std():.6f} min={gains.min():+.6f} "
        f"positive={int((gains > 0).sum())}/{len(gains)}"
    )

    # --------------------------- save meta ---------------------------
    meta_out = {
        "experiment": "25_validate_transfer_official_holdout",
        "primary_result": {
            "prompt_split": {
                "seed": SEED,
                "n_fit_prompts": len(fit_prompts),
                "n_holdout_prompts": len(hold_prompts),
                "prompt_sets_disjoint": True,
                "n_fit_rows": len(fit_idx),
                "n_holdout_rows": len(hold_idx),
                "row_sets_disjoint": True,
                "holdout_prompt_ids": sorted(str(p) for p in hold_prompts),
            },
            "calibrator": {
                "source": "matched-clean only",
                "method": cal_meta["method"],
                "C_A": c_a,
                "n_fit_rows": len(mA),
                "class_weight": "balanced",
                "saved_artifact_ba": float(saved_ba),
                "refit_vs_saved_argmax_agreement": repro_agree,
            },
            "component_ba_holdout": {
                k: float(fast_ba(y_hold, comps_hold[k].argmax(1))) for k in BLEND_COMPONENTS
            },
            "component_provenance": {
                "svc_prefit": "FIXED prefit readout (contaminated: trained with official rows)",
                "bank": "FIXED prefit SVC bank (contaminated: trained with official rows)",
                "sgd": "REFIT on 120-prompt fit portion + pool(50k) + external, no holdout labels",
                "qwen_hgb": "REFIT on 120-prompt fit portion + pool(30k) embeddings, no holdout labels",
            },
            "blend_weights": dict(zip(BLEND_COMPONENTS, BLEND_WEIGHTS)),
            "holdout_ba_before": float(before),
            "holdout_ba_after": float(after),
            "delta": float(after - before),
            "direction_positive": bool(after > before),
        },
        "inverse_sanity_contaminated": {
            "fit_on": "official 120-prompt fit portion (labels included)",
            "inner_cv_C": c_inv,
            "inner_cv_scores": inv_cv,
            "holdout_ba_before": float(inv_before),
            "holdout_ba_after": float(inv_after),
            "delta": float(inv_after - inv_before),
            "argmax_agreement_vs_matched_clean_calibrator": float(
                (cal_hold.argmax(1) == inv_cal_hold.argmax(1)).mean()
            ),
        },
        "clean_only_diagnostic": {
            "components": clean_names,
            "weights": clean_w.tolist(),
            "inner_cv_C": c_clean,
            "inner_cv_scores": clean_cv,
            "matched_clean_base_ba": float(fast_ba(y_mat, clean_mat.argmax(1))),
            "holdout_ba_before": float(clean_before),
            "holdout_ba_after": float(clean_after),
            "delta": float(clean_after - clean_before),
        },
        "prompt_split_stability": {
            "seeds": seed_rows,
            "gain_mean": float(gains.mean()),
            "gain_std": float(gains.std()),
            "gain_min": float(gains.min()),
            "n_positive": int((gains > 0).sum()),
        },
        "caveats": {
            "main": CAVEAT_MAIN,
            "inverse": CAVEAT_INVERSE,
            "clean_only": CAVEAT_CLEAN,
            "no_kaggle_action": "This run is validation only: no Kaggle push and no submission.",
        },
        "runtime_seconds": float(time.time() - t0),
    }
    SAVE_META.write_text(json.dumps(meta_out, indent=2))
    log(f"\nSaved meta -> {SAVE_META}")

    log("\n=== FINAL SUMMARY ===")
    log(f"primary holdout BA: before={before:.6f} after={after:.6f} delta={after - before:+.6f}")
    log(
        f"inverse (contaminated) delta={inv_after - inv_before:+.6f} | "
        f"clean-only delta={clean_after - clean_before:+.6f} | "
        f"multi-seed positive={(gains > 0).sum()}/{len(gains)}"
    )
    log(
        "Interpretation: the map improves the SAME contaminated decision on prompt-disjoint "
        "rows; this is evidence of transfer of the recalibration SHAPE, NOT a clean BA estimate "
        "and NOT a guarantee of the Kaggle LB."
    )
    log(f"total runtime {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
