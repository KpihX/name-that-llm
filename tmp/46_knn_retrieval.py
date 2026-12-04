#!/usr/bin/env python3
"""46_knn_retrieval.py -- group-centred / nearest-neighbour RETRIEVAL scoring.

Signal family NOT tried before on this project: all prior lexical tests were
linear classifiers (LinearSVC / SGD / logistic ~0.46-0.48 honest holdout). Here
we test prototypical / retrieval scoring instead, mirroring the apex pipeline's
``sparse_group_centre`` + group-similarity idea:

  representations
    RAW          : raw L2-normalised TF-IDF (char_wb 3-5 + word 1-2)
    GC           : subtract each row's PROMPT-GROUP mean vector (train groups =
                   official prompt_id / pool prompt_group / external prompt_id;
                   holdout grouped by its known prompt_id; matched-clean grouped
                   by unsupervised content clustering).  Single-row groups are
                   dropped (zero vector).  This is the faithful apex idea: within
                   a prompt all models share the topic, the residual is style.
    GC_TRAINONLY : centred TRAIN, RAW (un-centred) eval -- sanity check that
                   consistent centring of query and gallery matters.

  scorers
    centroid : per-model mean vector prototype, cosine(query, prototype) -> argmax
    knn5/15  : top-k nearest TRAIN rows by cosine, vote weighted by cosine sim.

Eval (all leak-free, canonical labels = LabelEncoder(official.model), alphabetical):
    HOLDOUT 539 rows (30 explicit prompt ids, seed-42 split, NEVER fitted)
    MATCHED-CLEAN STRICT 7079 rows (clean_subset_indices.npy) for reference only.

Decontamination mirrors exp40 exactly: TRAIN = official-fit 2160 rows + filtered
open_pool (flag_train_prompt_regen=False) + 3 external CSVs (name_map), with every
text that is an exact / ws-normalised duplicate of a holdout text or ANY
matched_clean text dropped, plus intra-train ws-normalised dedup.

RESILIENCE: every expensive stage is checkpointed to assets/outputs/cache_46/ so a
server restart resumes instead of refitting (vocab fit ~1000s). Logic of the
kNN / centroid / group-centring scoring is unchanged.

No Kaggle push / no submission. Native shell only.
"""

from __future__ import annotations

import gc as _gc
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
IN = ROOT / "assets/inputs"
CACHE = OUT / "cache_46"
CACHE.mkdir(parents=True, exist_ok=True)
CLEAN_IDX_PATH = OUT / "clean_subset_indices.npy"

SEED = 42
NCLASS = 18
TARGET = 0.765
HOLDOUT_PROMPTS = [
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
VIEWS = [
    ("char_wb", (3, 5), 150_000, 1.0),
    ("word", (1, 2), 50_000, 1.0),
]
KS = [5, 15]
REPS = ["RAW", "GC", "GC_TRAINONLY"]
METHODS = ["centroid", "knn5", "knn15"]
CENTROID_SCALE = 10.0
LINES: list[str] = []

# cache file names
F_DATA = CACHE / "data.joblib"
F_VEC = [CACHE / f"vec_{i}.joblib" for i in range(len(VIEWS))]
F_XTR = CACHE / "Xtr.npz"
F_XHO = CACHE / "Xho.npz"
F_XCL = CACHE / "Xcl.npz"
F_GC = CACHE / "gc.joblib"


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LINES.append(msg)


def norm_key(t: str) -> str:
    return " ".join(str(t).split())


def l2_normalize(X: sp.csr_matrix) -> sp.csr_matrix:
    X = X.tocsr().astype(np.float32)
    n = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    n = np.where(n > 0, n, 1.0)
    return sp.diags((1.0 / n).astype(np.float32)) @ X


def group_center(X: sp.csr_matrix, groups: np.ndarray, lo: int = 2, hi: int | None = None):
    X = sp.csr_matrix(X)
    groups = np.asarray(groups, dtype=object)
    _, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    keep = cnt >= lo
    if hi is not None:
        keep &= cnt <= hi
    col = np.full(len(cnt), -1, dtype=np.int64)
    keep_idx = np.flatnonzero(keep)
    col[keep_idx] = np.arange(len(keep_idx))
    rows = np.flatnonzero(col[inv] >= 0)
    active = np.zeros(X.shape[0], dtype=bool)
    if len(rows) == 0:
        return X.copy(), active
    active[rows] = True
    M = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, col[inv][rows])),
        shape=(X.shape[0], len(keep_idx)),
    )
    means = sp.diags((1.0 / cnt[keep_idx]).astype(np.float32)) @ (M.T @ X)
    return (X - M @ means).tocsr(), active


def content_groups(texts: list[str], thresh: float = 0.90) -> np.ndarray:
    n = len(texts)
    if n < 2:
        return np.ones(n, dtype=int)
    Z = TfidfVectorizer(
        stop_words="english", sublinear_tf=True, max_features=100_000, dtype=np.float32
    ).fit_transform(texts)
    D = np.clip(1.0 - (Z @ Z.T).toarray(), 0.0, 1.0)
    med = max(float(np.median(D[np.triu_indices(n, 1)])), 1e-6)
    D = np.asarray(D / med, dtype=np.float64).copy()
    np.fill_diagonal(D, 0.0)
    return fcluster(
        linkage(squareform(D, checks=False), method="average"), thresh, criterion="distance"
    )


def centroid_scores(
    Xtr: sp.csr_matrix, ytr: np.ndarray, Xev: sp.csr_matrix, nclass: int
) -> np.ndarray:
    cent = np.vstack(
        [np.asarray(Xtr[ytr == c].mean(axis=0)).ravel() for c in range(nclass)]
    ).astype(np.float32)
    cent = l2_normalize(sp.csr_matrix(cent))
    return (Xev @ cent.T).toarray().astype(np.float32)


def knn_probs_chunk(
    Xtr: sp.csr_matrix, ytr: np.ndarray, Xev_chunk: sp.csr_matrix, ks: list[int], nclass: int
):
    S = (Xev_chunk @ Xtr.T).toarray().astype(np.float32)
    out = {k: np.zeros((S.shape[0], nclass), dtype=np.float32) for k in ks}
    kmax = max(ks)
    for i in range(S.shape[0]):
        s = S[i]
        kk = min(kmax, s.shape[0])
        if kk == 0:
            continue
        idx = np.argpartition(-s, kk - 1)[:kk]
        idx = idx[np.argsort(-s[idx])]
        w = np.clip(s[idx], 0.0, None)
        labs = ytr[idx]
        for k in ks:
            if k > kk:
                continue
            wi, li = w[:k], labs[:k]
            tot = wi.sum()
            if tot <= 0:
                out[k][i, li] = 1.0 / k
            else:
                out[k][i] = np.bincount(li, weights=wi, minlength=nclass) / tot
    return out


def run_knn(
    Xtr: sp.csr_matrix,
    ytr: np.ndarray,
    Xev: sp.csr_matrix,
    ks: list[int],
    nclass: int,
    chunk: int = 256,
):
    acc = {k: [] for k in ks}
    n = Xev.shape[0]
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        r = knn_probs_chunk(Xtr, ytr, Xev[s:e], ks, nclass)
        for k in ks:
            acc[k].append(r[k])
        del r
        _gc.collect()
        if (s // chunk) % 8 == 0:
            log(f"      knn chunk {e}/{n}")
    return {k: np.vstack(acc[k]) for k in ks}


def softmax_rows(z: np.ndarray, scale: float = 1.0) -> np.ndarray:
    z = (z - z.max(axis=1, keepdims=True)) * scale
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ba(y: np.ndarray, pred: np.ndarray) -> float:
    return float(balanced_accuracy_score(y, pred))


# ------------------------------------------------------------------ stages
def build_data() -> dict:
    """Sections 1-3: canonical space + explicit holdout + decontamination."""
    t = time.time()
    official = pd.read_csv(IN / "name-that-llm/train.csv")
    le = LabelEncoder().fit(official["model"])
    labels = le.classes_.tolist()
    assert len(labels) == NCLASS
    y_off = le.transform(official["model"].tolist())
    prompts = official["prompt_id"].to_numpy()
    hold_mask = np.isin(prompts, HOLDOUT_PROMPTS)
    fit_idx = np.where(~hold_mask)[0]
    hold_idx = np.where(hold_mask)[0]
    assert len(hold_idx) == 539 and len(fit_idx) == 2160
    assert not (set(fit_idx) & set(hold_idx))
    y_hold = y_off[hold_idx]
    log(f"official rows={len(official)} prompts={len(np.unique(prompts))}")
    log(f"  FIT {len(fit_idx)} rows | HOLD {len(hold_idx)} rows (30 prompts, NEVER fitted)")
    log(f"  canonical labels ({len(labels)}): {labels}")

    matched = pd.read_parquet(
        IN / "matched_clean/nlm_matched_clean.parquet", columns=["text", "model"]
    )
    y_mat = le.transform(matched["model"].tolist())
    m_text = ["" if pd.isna(x) else str(x) for x in matched["text"]]
    clean_idx = np.load(CLEAN_IDX_PATH)
    y_clean = y_mat[clean_idx]
    clean_texts = [m_text[i] for i in clean_idx]
    log(f"matched-clean FULL={len(matched)} STRICT-CLEAN={len(clean_idx)} (reference only)")

    pool = pd.read_parquet(
        IN / "open_pool/ntl_open_pool.parquet",
        columns=["text", "model", "flag_train_prompt_regen", "prompt_group"],
    )
    pool = pool[~pool["flag_train_prompt_regen"].astype(bool)].copy()
    n_pool_filtered = len(pool)
    e1 = pd.read_csv(IN / "external/ntl_extra_passages_claude.csv")[["text", "model", "prompt_id"]]
    e2 = pd.read_csv(IN / "external/passages.csv").rename(columns={"served_model": "model"})[
        ["text", "model", "prompt_id"]
    ]
    e3 = pd.read_csv(IN / "external/ntl_gpt_passages.csv")[["text", "model", "prompt_id"]]
    for e, name in [(e1, "claude"), (e2, "passages"), (e3, "gpt")]:
        e["model"] = e["model"].map(NAME_MAP).fillna(e["model"])
        e["_src"] = "ext_" + name
    external = pd.concat([e1, e2, e3], ignore_index=True)
    log(f"filtered pool={n_pool_filtered} external={len(external)}")

    off_fit = official.iloc[fit_idx][["text", "model"]].copy()
    off_fit["_src"] = "official_fit"
    off_fit["_grp"] = "of_" + official.iloc[fit_idx]["prompt_id"].astype(str)
    pool2 = pool[["text", "model"]].copy()
    pool2["_src"] = "pool"
    pool2["_grp"] = "op_" + pool["prompt_group"].astype(str)
    ext2 = external[["text", "model", "_src"]].copy()
    ext2["_grp"] = external["_src"] + "_" + external["prompt_id"].astype(str)

    raw = pd.concat([off_fit, pool2, ext2], ignore_index=True)
    raw["text"] = raw["text"].fillna("").astype(str)
    raw = raw[raw["text"].str.len() > 0].copy()
    n_raw = len(raw)
    keep_label = raw["model"].isin(labels)
    n_bad = int((~keep_label).sum())
    raw = raw[keep_label].copy()

    hold_texts = official["text"].iloc[hold_idx].astype(str)
    hold_exact = set(hold_texts.tolist())
    hold_norm = {norm_key(t) for t in hold_texts}
    m_exact = set(m_text)
    m_norm = {norm_key(t) for t in m_text}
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
        train_distinct_groups=int(raw["_grp"].nunique()),
    )
    log("--- Decontamination TRAIN vs HOLDOUT + matched_clean (exact + ws-normalised) ---")
    for k, v in dedup.items():
        log(f"  {k}: {v}")

    bundle = dict(
        labels=labels,
        dedup=dedup,
        y_train=le.transform(raw["model"].tolist()),
        train_texts=raw["text"].tolist(),
        train_groups=raw["_grp"].to_numpy(),
        hold_idx=hold_idx,
        y_hold=y_hold,
        hold_texts=hold_texts.tolist(),
        hold_groups=official.iloc[hold_idx]["prompt_id"].astype(str).to_numpy(),
        clean_idx=clean_idx,
        y_clean=y_clean,
        clean_texts=clean_texts,
        n_fit_rows=len(fit_idx),
    )
    log(
        f"FINAL TRAIN={len(bundle['train_texts'])} | HOLDOUT={len(bundle['hold_texts'])} "
        f"| CLEAN={len(clean_texts)}  ({time.time() - t:.1f}s)"
    )
    return bundle


def build_matrices(bundle: dict) -> dict:
    """Section 4: TF-IDF fit on TRAIN only (checkpointed per-view)."""
    log("")
    log("--- TF-IDF (per-view vectorizers checkpointed to cache_46/) ---")
    vecs = []
    for i, (analyzer, ngr, maxf, w) in enumerate(VIEWS):
        if F_VEC[i].exists():
            v = joblib.load(F_VEC[i])
            log(f"  [cache] {analyzer}{ngr} vocab={len(v.vocabulary_)}")
        else:
            opts = dict(
                analyzer=analyzer,
                ngram_range=ngr,
                lowercase=True,
                sublinear_tf=True,
                min_df=2,
                max_features=maxf,
                dtype=np.float32,
            )
            v = TfidfVectorizer(**opts)
            tv = time.time()
            v.fit(bundle["train_texts"])
            joblib.dump(v, F_VEC[i])
            log(
                f"  [fit {time.time() - tv:.1f}s] {analyzer}{ngr} vocab={len(v.vocabulary_)} (cap {maxf})"
            )
        vecs.append(v)

    def build_X(texts):
        parts = [v.transform(texts) * w for v, (_a, _n, _m, w) in zip(vecs, VIEWS)]
        return l2_normalize(sp.hstack(parts, format="csr"))

    mats = {}
    for key, path, texts in [
        ("Xtr", F_XTR, bundle["train_texts"]),
        ("Xho", F_XHO, bundle["hold_texts"]),
        ("Xcl", F_XCL, bundle["clean_texts"]),
    ]:
        if path.exists():
            mats[key] = sp.load_npz(path)
            log(f"  [cache] {key}={mats[key].shape}")
        else:
            mats[key] = build_X(texts)
            sp.save_npz(path, mats[key])
            log(f"  [built] {key}={mats[key].shape} nnz={mats[key].nnz}")
    return mats


def build_gc(bundle: dict, mats: dict) -> dict:
    """Section 5: group-centred representations (checkpointed as one bundle)."""
    if F_GC.exists():
        log("")
        log("--- GC representations [cache] ---")
        return joblib.load(F_GC)
    log("")
    log("--- Building representations (apex sparse_group_centre) ---")
    Xtr, Xho, Xcl = mats["Xtr"], mats["Xho"], mats["Xcl"]

    Xtr_gc, tr_active = group_center(Xtr, bundle["train_groups"], lo=2)
    Xtr_gc = l2_normalize(Xtr_gc)
    log(f"  TRAIN group-centred: {int(tr_active.sum())}/{len(tr_active)} active")

    Xho_gc, ho_active = group_center(Xho, bundle["hold_groups"], lo=2)
    Xho_gc = l2_normalize(Xho_gc)
    log(f"  HOLDOUT group-centred by prompt_id: {int(ho_active.sum())}/{len(ho_active)} active")

    t_cl = time.time()
    try:
        cg = content_groups(bundle["clean_texts"], thresh=0.90)
        Xcl_gc, cl_active = group_center(Xcl, cg, lo=2)
        Xcl_gc = l2_normalize(Xcl_gc)
        log(
            f"  CLEAN group-centred by content clusters: {int(cl_active.sum())}/{len(cl_active)} "
            f"active, {len(np.unique(cg))} clusters ({time.time() - t_cl:.1f}s)"
        )
    except Exception as exc:
        log(f"  [WARN] content_groups failed ({exc!r}); using RAW for clean GC eval")
        cg = np.arange(len(bundle["clean_texts"]))
        Xcl_gc = Xcl

    gc = dict(
        Xtr_gc_gallery=Xtr_gc[tr_active],
        ytr_gallery=bundle["y_train"][tr_active],
        Xho_gc=Xho_gc,
        Xcl_gc=Xcl_gc,
        tr_active=tr_active,
        ho_active=ho_active,
        n_clean_clusters=int(len(np.unique(cg))),
    )
    joblib.dump(gc, F_GC)
    log(f"  GC gallery rows={gc['Xtr_gc_gallery'].shape[0]}")
    return gc


def score_and_save(bundle: dict, mats: dict, gc: dict, t0: float) -> None:
    """Sections 6-8: score, verdict, save artifacts."""
    Xtr = mats["Xtr"]
    Xev = {"holdout": mats["Xho"], "clean": mats["Xcl"]}
    ysets = {"holdout": bundle["y_hold"], "clean": bundle["y_clean"]}

    results: dict[str, dict] = {}
    hold_probs: dict[str, np.ndarray] = {}

    def prep_eval(rep, eset):
        if rep == "GC":
            return gc["Xho_gc"] if eset == "holdout" else gc["Xcl_gc"]
        return Xev[eset]  # RAW and GC_TRAINONLY use raw query

    def prep_train(rep):
        if rep == "RAW":
            return Xtr, bundle["y_train"]
        return gc["Xtr_gc_gallery"], gc["ytr_gallery"]

    for rep in REPS:
        Xg, yg = prep_train(rep)
        log("")
        log(f"===== REP {rep} | gallery={Xg.shape} =====")
        for eset in ["holdout", "clean"]:
            Xq = prep_eval(rep, eset)
            yv = ysets[eset]
            t_m = time.time()
            S = centroid_scores(Xg, yg, Xq, NCLASS)
            cba = ba(yv, S.argmax(axis=1))
            cprobs = softmax_rows(S, CENTROID_SCALE)
            log(f"  [{eset:7s}] centroid        BA={cba:.6f}  ({time.time() - t_m:.1f}s)")
            results[f"{rep}|centroid|{eset}"] = cba
            if eset == "holdout":
                hold_probs[f"{rep}|centroid"] = cprobs
            del S, cprobs
            _gc.collect()

            t_k = time.time()
            kp = run_knn(Xg, yg, Xq, KS, NCLASS)
            for k in KS:
                pr = kp[k]
                pba = ba(yv, pr.argmax(axis=1))
                log(f"  [{eset:7s}] knn{k:<2d}           BA={pba:.6f}")
                results[f"{rep}|knn{k}|{eset}"] = pba
                if eset == "holdout":
                    hold_probs[f"{rep}|knn{k}"] = pr
            log(f"    (knn total {time.time() - t_k:.1f}s)")
            del kp
            _gc.collect()

    log("")
    log("===== HOLDOUT BA SUMMARY (539 rows, leak-free) =====")
    order = [f"{r}|{m}" for r in REPS for m in METHODS]
    hold_table = {}
    for key in order:
        v = results[f"{key}|holdout"]
        hold_table[key] = v
        log(
            f"  {key:26s} holdout={v:.6f}  clean={results[f'{key}|clean']:.6f}  "
            f"{'*** >=0.765 ***' if v >= TARGET else ''}"
        )
    best_key = max(hold_table, key=hold_table.get)
    best_ba = hold_table[best_key]
    any_target = any(v >= TARGET for v in hold_table.values())
    ref_linear = 0.480204
    log(f"  >>> BEST holdout: {best_key} = {best_ba:.6f} <<<")
    log(f"  >>> any method >= {TARGET}? {any_target} <<<")
    log(f"  >>> vs best prior linear honest holdout {ref_linear}: {best_ba - ref_linear:+.6f} <<<")

    stacked = np.stack([hold_probs[k] for k in order], axis=0).astype(np.float32)
    np.save(OUT / "probs_knn_holdout.npy", stacked)
    np.savez_compressed(
        OUT / "knn_holdout_aux.npz",
        probs=stacked,
        y_hold=bundle["y_hold"].astype(np.int32),
        y_clean=bundle["y_clean"].astype(np.int32),
        clean_idx=bundle["clean_idx"].astype(np.int32),
        hold_idx=bundle["hold_idx"].astype(np.int32),
        labels=np.array(bundle["labels"]),
        method_order=np.array(order),
    )
    meta = dict(
        experiment="46_knn_retrieval",
        goal="group-centred / nearest-neighbour RETRIEVAL scoring on leak-free official holdout",
        seed=SEED,
        canonical_labels=bundle["labels"],
        target_ge=TARGET,
        split=dict(
            n_holdout_prompts=len(HOLDOUT_PROMPTS),
            n_holdout_rows=len(bundle["hold_idx"]),
            n_fit_prompts=120,
            n_fit_rows=bundle["n_fit_rows"],
            holdout_prompt_ids=HOLDOUT_PROMPTS,
            row_sets_disjoint=True,
        ),
        views=[
            dict(analyzer=a, ngram_range=list(n), max_features=m, weight=w) for a, n, m, w in VIEWS
        ],
        methods=METHODS,
        ks=KS,
        reps=REPS,
        centroid_prob_scale=CENTROID_SCALE,
        dedup=bundle["dedup"],
        n_eval=dict(holdout=len(bundle["hold_idx"]), matched_clean_strict=len(bundle["clean_idx"])),
        representation_notes=dict(
            RAW="L2-normalised char_wb(3-5)+word(1-2) TF-IDF",
            GC="subtract per-prompt-group mean; train groups from official prompt_id / "
            "pool prompt_group / external prompt_id; holdout grouped by its known "
            "prompt_id (transductive metadata, NO labels); matched-clean grouped by "
            "unsupervised content clustering (apex style); singleton groups dropped; "
            f"clean clusters={gc['n_clean_clusters']}",
            GC_TRAINONLY="centred TRAIN gallery but RAW (un-centred) eval query -- sanity check",
        ),
        results_ba=results,
        holdout_summary=hold_table,
        best=dict(
            key=best_key,
            holdout_ba=best_ba,
            vs_prior_linear_honest_holdout=best_ba - ref_linear,
            any_ge_target=bool(any_target),
        ),
        artifacts=dict(
            probs_npy="assets/outputs/probs_knn_holdout.npy",
            probs_shape=list(stacked.shape),
            method_order=order,
            aux="assets/outputs/knn_holdout_aux.npz",
            log="tmp/46_knn_retrieval.log",
        ),
        caveats=[
            "matched-clean strict is reference only (not the honest eval): prefit pools "
            "ship no raw text, so it remains an upper bound",
            "holdout GC uses prompt_id metadata + unlabelled holdout text for centring "
            "(transductive, NO label leakage) -- mirrors apex sparse_group_centre",
            "single 30-prompt holdout slice (seed 42): small-sample variance, no multi-seed CI",
            "only lexical TF-IDF retrieval tested; no embeddings / LoRA / likelihood models",
            "no Kaggle push / no submission",
        ],
        runtime_s=float(time.time() - t0),
    )
    (OUT / "knn_holdout_meta.json").write_text(json.dumps(meta, indent=2))
    log("")
    log(f"Saved {OUT / 'knn_holdout_meta.json'}")
    log(f"Saved {OUT / 'probs_knn_holdout.npy'} shape={stacked.shape} order={order}")
    log(f"total runtime {time.time() - t0:.1f}s")
    log("Experiment 46 complete.")


def main() -> None:
    t0 = time.time()
    log("=== 46 -- group-centred / kNN RETRIEVAL scoring on leak-free official holdout ===")
    log(f"seed={SEED} views={VIEWS} ks={KS} target>={TARGET}")
    log("Signal family: prototypical centroid + cosine kNN + apex-style prompt-group centring.")
    log("Prior lexical tests were linear classifiers (~0.46-0.48 honest holdout).")
    log(f"cache dir = {CACHE}")

    if F_DATA.exists():
        log("[cache] loading decontaminated data bundle")
        bundle = joblib.load(F_DATA)
    else:
        log("[build] decontamination stage")
        bundle = build_data()
        joblib.dump(bundle, F_DATA)
        log("[cache] saved data bundle")

    mats = build_matrices(bundle)
    gc = build_gc(bundle, mats)
    score_and_save(bundle, mats, gc, t0)


if __name__ == "__main__":
    main()
