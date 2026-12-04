#!/usr/bin/env python3
"""46b_knn_light.py -- MEMORY-LIGHT resume of exp46 (DO NOT run until RAM allows).

WHY exp46 DIED AT 16.6 GB
-------------------------
Everything up to ``--- Building representations (apex sparse_group_centre) ---``
was checkpointed (data.joblib, vec_0/1.joblib, Xtr/Xho/Xcl.npz), so death was in
``build_gc() -> group_center(Xtr, train_groups)`` (tmp/46_knn_retrieval.py:118):

    means = sp.diags(1/cnt) @ (M.T @ X)      # (47146 groups x 200000) sparse ~3 GB
    (X - M @ means).tocsr()                  # <-- PEAK KILLER

``M @ means`` EXPANDS every group mean onto all 212038 rows. With 47146 groups
(~4.5 rows/group) each expanded mean carries ~5.7k nnz, so the product holds
~1.2e9 nnz (~14 GB) *while X and means are still alive* -> ~16.6 GB RSS, killed
before knn_holdout_meta.json could be written.

WHAT THIS SCRIPT CHANGES (scoring LOGIC IS IDENTICAL TO exp46)
--------------------------------------------------------------
1. NEVER materialises the centred gallery. Group centring is a linear operator,
   so for a unit-norm query q and centred gallery row g_i = (x_i - mean_{g(i)})
   normalised to unit norm:

       q . g_i = (q . x_i  -  q . mean_{g(i)}) / ||x_i - mean_{g(i)}||

   i.e.  S = (Q @ Xtr.T - Adj) / norms,  Adj = (Q @ means.T) @ M.T.
   ``Q @ Xtr.T`` is the exact same similarity exp46 computed (only sparse),
   ``Adj`` is (n_query x 212038) and ``norms`` is a 212038-vector. No 1.2e9-nnz
   centred gallery is ever built; means (47146 x 200000) is the only big extra
   matrix (~3 GB) and is scaled IN PLACE (no second full copy).

2. ``Xtr.T.tocsr()`` is built ONCE, then the CSR ``Xtr`` is `del`'d immediately
   after the centred stats + holdout GC reps exist, before any scoring. The
   transpose is a drop-in gallery for both centroid and kNN (same arithmetic).

3. HOLDOUT FIRST. The decisive 539-row leak-free metric is fully scored and its
   artifacts (knn_holdout_meta.json + probs_knn_holdout.npy + aux npz) written
   ATOMICALLY before any other set is touched. matched_clean is opt-in via
   KNN46_DO_CLEAN=1 (default OFF, it is reference-only and needs more RAM).

4. All GC reps / stats are atomic-checkpointed (gc_stats.joblib, gc_ho.joblib,
   gc_cl.joblib) so a restart skips the expensive passes.

EXPECTED PEAK: ~7 GB (XtrT 2.2 + means 3.0 + one query chunk similarity ~0.5
+ stats chunk ~0.4 + python/numpy overhead) vs ~16.6 GB in exp46.

Native shell only. No tmux. No Kaggle push / no submission.
"""

from __future__ import annotations

import gc as _gc
import json
import os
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
REF_LINEAR = 0.480204
DO_CLEAN = os.environ.get("KNN46_DO_CLEAN", "0") == "1"
GALLERY_CHUNK = 4096  # rows of Xtr per centred-stats pass
QUERY_CHUNK = 256  # query rows per similarity chunk (holdout)
CLEAN_QUERY_CHUNK = 64  # query rows per similarity chunk (matched_clean, if enabled)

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

F_DATA = CACHE / "data.joblib"
F_XTR = CACHE / "Xtr.npz"
F_XHO = CACHE / "Xho.npz"
F_XCL = CACHE / "Xcl.npz"
F_STATS = CACHE / "gc_stats.joblib"  # means, M, row_group, active, norms, cent
F_GC_HO = CACHE / "gc_ho.joblib"
F_GC_CL = CACHE / "gc_cl.joblib"
F_META = OUT / "knn_holdout_meta.json"
F_PROBS = OUT / "probs_knn_holdout.npy"
F_AUX = OUT / "knn_holdout_aux.npz"


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LINES.append(msg)


def atomic_dump(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(obj, tmp)
    os.replace(tmp, path)


def atomic_save_npy(arr: np.ndarray, path: Path) -> None:
    # keep the real suffix at the END: np.save appends '.npy' if absent
    tmp = path.with_name(f"{path.stem}.tmp{path.suffix}")
    np.save(tmp, arr)
    os.replace(tmp, path)


def l2_normalize(X: sp.csr_matrix) -> sp.csr_matrix:
    X = X.tocsr().astype(np.float32)
    n = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    n = np.where(n > 0, n, 1.0)
    return sp.diags((1.0 / n).astype(np.float32)) @ X


def group_center(X: sp.csr_matrix, groups: np.ndarray, lo: int = 2, hi: int | None = None):
    """exp46's faithful group centring -- used ONLY on tiny (539/7079-row) eval sets."""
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


# ------------------------------------------------------------- MEMORY-LIGHT core
def build_gallery_stats(Xtr: sp.csr_matrix, groups: np.ndarray, ytr: np.ndarray):
    """Compute (means, M, active, row_group, norms, cent) WITHOUT expanding means.

    ``means = (M.T @ Xtr)`` is scaled in place (row-by-row, no 3 GB duplicate).
    ``norms`` and per-class centred centroids are computed in row chunks so the
    transient ``Mc @ means`` (the exp46 peak) is bounded to one 4096-row slice.
    """
    t = time.time()
    N, F = Xtr.shape
    _, inv, cnt = np.unique(
        np.asarray(groups, dtype=object), return_inverse=True, return_counts=True
    )
    keep_idx = np.flatnonzero(cnt >= 2)
    col = np.full(len(cnt), -1, dtype=np.int64)
    col[keep_idx] = np.arange(len(keep_idx))
    row_group = col[inv]
    active = row_group >= 0
    rows = np.flatnonzero(active)
    M = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, row_group[rows])),
        shape=(N, len(keep_idx)),
    )
    log(f"  groups={len(cnt)} kept(>=2)={len(keep_idx)} active_rows={len(rows)}/{N}")

    means = (M.T @ Xtr).tocsr()
    scales = (1.0 / cnt[keep_idx]).astype(np.float32)
    for g in range(len(keep_idx)):
        a, b = means.indptr[g], means.indptr[g + 1]
        if b > a:
            means.data[a:b] *= scales[g]
    log(f"  group means: shape={means.shape} nnz={means.nnz} ({time.time() - t:.1f}s)")

    norms = np.zeros(N, dtype=np.float32)
    cent_sum = np.zeros((NCLASS, F), dtype=np.float32)
    cnts = np.bincount(ytr[active], minlength=NCLASS).astype(np.float32)
    for s in range(0, N, GALLERY_CHUNK):
        e = min(s + GALLERY_CHUNK, N)
        Xc = Xtr[s:e]
        rg = row_group[s:e]
        idx = np.flatnonzero(rg >= 0)
        if len(idx):
            Mc = sp.csr_matrix(
                (np.ones(len(idx), dtype=np.float32), (idx, rg[idx])),
                shape=(e - s, len(keep_idx)),
            )
            R = (Xc - Mc @ means).tocsr()
            del Mc
            rn = np.sqrt(np.asarray(R.multiply(R).sum(axis=1)).ravel())
            norms[s:e][idx] = rn[idx].astype(np.float32)
            Rc = l2_normalize(R)
            yc = ytr[s:e]
            for c in range(NCLASS):
                sel = idx[yc[idx] == c]
                if len(sel):
                    cent_sum[c] += np.asarray(Rc[sel].sum(axis=0)).ravel()
            del R, Rc
        del Xc
        _gc.collect()
        if (s // GALLERY_CHUNK) % 8 == 0:
            log(f"    centred stats {e}/{N}")
    cent = l2_normalize(sp.csr_matrix(cent_sum / np.maximum(cnts, 1.0)[:, None]))
    log(f"  centred norms + centroids done ({time.time() - t:.1f}s)")
    return dict(
        means=means, M=M, row_group=row_group, active=active, norms=norms, cent=cent, ytr=ytr
    )


def centroid_scores_raw(
    XtrT: sp.csr_matrix, ytr: np.ndarray, Xev: sp.csr_matrix, nclass: int
) -> np.ndarray:
    """exp46 centroid_scores, expressed on the precomputed transpose (identical math)."""
    cent = np.vstack(
        [np.asarray(XtrT[:, ytr == c].mean(axis=1)).ravel() for c in range(nclass)]
    ).astype(np.float32)
    cent = l2_normalize(sp.csr_matrix(cent))
    return (Xev @ cent.T).toarray().astype(np.float32)


def _vote_probs(S: np.ndarray, ytr: np.ndarray, ks: list[int], nclass: int):
    """exp46 knn_probs_chunk's vote loop, factored out (S = cosine similarities)."""
    out = {k: np.zeros((S.shape[0], nclass), dtype=np.float32) for k in ks}
    kmax = max(ks)
    for i in range(S.shape[0]):
        s = S[i]
        kk = min(kmax, s.shape[0])
        if kk == 0:
            continue
        sel = np.isfinite(s)
        if not sel.all():
            finite = np.flatnonzero(sel)
            if len(finite) < kk:
                kk = len(finite)
            if kk == 0:
                continue
            idx = finite[np.argpartition(-s[finite], kk - 1)[:kk]]
        else:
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


def knn_probs_chunk_raw(
    XtrT: sp.csr_matrix, ytr: np.ndarray, Xq_chunk: sp.csr_matrix, ks: list[int], nclass: int
):
    S = (Xq_chunk @ XtrT).toarray().astype(np.float32)
    return _vote_probs(S, ytr, ks, nclass)


def run_knn_raw(
    XtrT: sp.csr_matrix,
    ytr: np.ndarray,
    Xq: sp.csr_matrix,
    ks: list[int],
    nclass: int,
    chunk: int = QUERY_CHUNK,
):
    acc = {k: [] for k in ks}
    n = Xq.shape[0]
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        r = knn_probs_chunk_raw(XtrT, ytr, Xq[s:e], ks, nclass)
        for k in ks:
            acc[k].append(r[k])
        del r
        _gc.collect()
        if (s // chunk) % 8 == 0:
            log(f"      knn[raw] chunk {e}/{n}")
    return {k: np.vstack(acc[k]) for k in ks}


def run_knn_centred(
    ctx: dict, Xq: sp.csr_matrix, ks: list[int], nclass: int, chunk: int = QUERY_CHUNK
):
    """kNN against the IMPLICIT centred gallery: S = (Q@Xtr.T - Adj)/norms."""
    XtrT, means, M = ctx["XtrT"], ctx["means"], ctx["M"]
    norms = ctx["norms"]
    norms_safe = np.where(norms > 0, norms, 1.0).astype(np.float32)  # exp46 l2_normalize guard
    active = ctx["active"]
    inactive = ~active
    acc = {k: [] for k in ks}
    n = Xq.shape[0]
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        Xqc = Xq[s:e]
        # Adj[q,i] = q . mean_{group(i)}  -- bounded (chunk x 212038) dense
        B = (Xqc @ means.T).toarray().astype(np.float32)
        Adj = (sp.csr_matrix(B) @ M.T).toarray().astype(np.float32)
        del B
        S = (Xqc @ XtrT).toarray().astype(np.float32)
        S -= Adj
        del Adj
        S /= norms_safe[None, :]
        if inactive.any():
            S[:, inactive] = -np.inf
        r = _vote_probs(S, ctx["ytr"], ks, nclass)
        for k in ks:
            acc[k].append(r[k])
        del S, r
        _gc.collect()
        if (s // chunk) % 8 == 0:
            log(f"      knn[centred] chunk {e}/{n}")
    return {k: np.vstack(acc[k]) for k in ks}


def softmax_rows(z: np.ndarray, scale: float = 1.0) -> np.ndarray:
    z = (z - z.max(axis=1, keepdims=True)) * scale
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ba(y: np.ndarray, pred: np.ndarray) -> float:
    return float(balanced_accuracy_score(y, pred))


# ------------------------------------------------------------------ stages
def load_inputs():
    if not F_DATA.exists():
        raise SystemExit(
            f"missing checkpoint {F_DATA} -- exp46 stages 1-4 not cached; abort (do not rebuild here)"
        )
    bundle = joblib.load(F_DATA)
    mats = dict(Xtr=sp.load_npz(F_XTR), Xho=sp.load_npz(F_XHO))
    log(f"[cache] data + Xtr{mats['Xtr'].shape} nnz={mats['Xtr'].nnz} + Xho{mats['Xho'].shape}")
    return bundle, mats


def build_gc_holdout(bundle: dict, mats: dict) -> dict:
    if F_GC_HO.exists():
        log("[cache] gc_ho.joblib")
        return joblib.load(F_GC_HO)
    Xho_gc, ho_active = group_center(mats["Xho"], bundle["hold_groups"], lo=2)
    Xho_gc = l2_normalize(Xho_gc)
    obj = dict(Xho_gc=Xho_gc, ho_active=ho_active)
    atomic_dump(obj, F_GC_HO)
    log(f"  HOLDOUT group-centred: {int(ho_active.sum())}/{len(ho_active)} active -> gc_ho.joblib")
    return obj


def score_holdout(bundle: dict, mats: dict, ctx: dict, gc_ho: dict, t0: float) -> dict:
    """Score ONLY the 539-row leak-free holdout, write artifacts immediately."""
    Xq_raw = mats["Xho"]
    Xq_gc = gc_ho["Xho_gc"]
    yv = bundle["y_hold"]
    results: dict[str, float] = {}
    hold_probs: dict[str, np.ndarray] = {}
    order = [f"{r}|{m}" for r in REPS for m in METHODS]

    for rep in REPS:
        log("")
        log(f"===== REP {rep} | HOLDOUT (539 rows, leak-free) =====")
        t_m = time.time()
        if rep == "RAW":
            S = centroid_scores_raw(ctx["XtrT"], ctx["ytr"], Xq_raw, NCLASS)
        else:
            S = (Xq_raw @ ctx["cent"].T).toarray().astype(np.float32)  # GC + GC_TRAINONLY
        cba = ba(yv, S.argmax(axis=1))
        cprobs = softmax_rows(S, CENTROID_SCALE)
        log(f"  [holdout] centroid        BA={cba:.6f}  ({time.time() - t_m:.1f}s)")
        results[f"{rep}|centroid|holdout"] = cba
        hold_probs[f"{rep}|centroid"] = cprobs
        del S, cprobs
        _gc.collect()

        t_k = time.time()
        if rep == "RAW":
            kp = run_knn_raw(ctx["XtrT"], ctx["ytr"], Xq_raw, KS, NCLASS)
        else:
            kp = run_knn_centred(ctx, Xq_gc if rep == "GC" else Xq_raw, KS, NCLASS)
        for k in KS:
            pr = kp[k]
            pba = ba(yv, pr.argmax(axis=1))
            log(f"  [holdout] knn{k:<2d}           BA={pba:.6f}")
            results[f"{rep}|knn{k}|holdout"] = pba
            hold_probs[f"{rep}|knn{k}"] = pr
        log(f"    (knn total {time.time() - t_k:.1f}s)")
        del kp
        _gc.collect()

    log("")
    log("===== HOLDOUT BA SUMMARY (539 rows, leak-free) =====")
    hold_table = {}
    for key in order:
        v = results[f"{key}|holdout"]
        hold_table[key] = v
        log(f"  {key:26s} holdout={v:.6f}  {'*** >=0.765 ***' if v >= TARGET else ''}")
    best_key = max(hold_table, key=hold_table.get)
    best_ba = hold_table[best_key]
    any_target = any(v >= TARGET for v in hold_table.values())
    log(f"  >>> BEST holdout: {best_key} = {best_ba:.6f} <<<")
    log(f"  >>> any method >= {TARGET}? {any_target} <<<")
    log(f"  >>> vs best prior linear honest holdout {REF_LINEAR}: {best_ba - REF_LINEAR:+.6f} <<<")

    stacked = np.stack([hold_probs[k] for k in order], axis=0).astype(np.float32)
    atomic_save_npy(stacked, F_PROBS)
    tmp_aux = F_AUX.with_name(f"{F_AUX.stem}.tmp{F_AUX.suffix}")
    np.savez_compressed(
        tmp_aux,
        probs=stacked,
        y_hold=bundle["y_hold"].astype(np.int32),
        hold_idx=bundle["hold_idx"].astype(np.int32),
        labels=np.array(bundle["labels"]),
        method_order=np.array(order),
    )
    os.replace(tmp_aux, F_AUX)

    meta = dict(
        experiment="46b_knn_light (memory-light re-run of 46)",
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
            "prompt_id (transductive metadata, NO labels); singleton groups dropped; "
            "centred GALLERY computed IMPLICITLY: S=(Q@Xtr.T-Adj)/||r|| (no dense gallery)",
            GC_TRAINONLY="centred TRAIN gallery but RAW (un-centred) eval query -- sanity check",
        ),
        results_ba=results,
        holdout_summary=hold_table,
        best=dict(
            key=best_key,
            holdout_ba=best_ba,
            vs_prior_linear_honest_holdout=best_ba - REF_LINEAR,
            any_ge_target=bool(any_target),
        ),
        artifacts=dict(
            probs_npy="assets/outputs/probs_knn_holdout.npy",
            probs_shape=list(stacked.shape),
            method_order=order,
            aux="assets/outputs/knn_holdout_aux.npz",
            log="tmp/46b_knn_light.log",
        ),
        clean_results_ba=None,  # filled only if KNN46_DO_CLEAN=1
        memory=dict(
            version="46b_light",
            expected_peak_gb=7.0,
            exp46_peak_gb=16.6,
            fix="implicit centred gallery; Xtr del'd before scoring; chunked stats",
            do_clean=DO_CLEAN,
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
    tmp_meta = F_META.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(meta, indent=2))
    os.replace(tmp_meta, F_META)
    log("")
    log(f"Saved {F_META}")
    log(f"Saved {F_PROBS} shape={stacked.shape} order={order}")
    log(f"Holdout stage done in {time.time() - t0:.1f}s")
    return meta


def score_clean_optional(bundle: dict, mats: dict, ctx: dict, meta: dict) -> None:
    """Reference-only matched_clean. Requires XtrT + means (kept in ctx). Off by default."""
    if not DO_CLEAN:
        log("")
        log(
            "KNN46_DO_CLEAN=0 -> matched_clean scoring SKIPPED (holdout is decisive). Re-run with KNN46_DO_CLEAN=1 if RAM allows."
        )
        return
    if F_XCL.exists():
        Xcl = sp.load_npz(F_XCL)
    else:
        log("[WARN] Xcl.npz missing -- cannot score matched_clean")
        return
    if F_GC_CL.exists():
        gc_cl = joblib.load(F_GC_CL)
    else:
        t_cl = time.time()
        try:
            cg = content_groups(bundle["clean_texts"], thresh=0.90)
            Xcl_gc, cl_active = group_center(Xcl, cg, lo=2)
            Xcl_gc = l2_normalize(Xcl_gc)
            n_clusters = int(len(np.unique(cg)))
        except Exception as exc:
            log(f"[WARN] content_groups failed ({exc!r}); using RAW for clean GC")
            Xcl_gc, cl_active, n_clusters = Xcl, np.ones(Xcl.shape[0], bool), 0
        gc_cl = dict(Xcl_gc=Xcl_gc, cl_active=cl_active, n_clean_clusters=n_clusters)
        atomic_dump(gc_cl, F_GC_CL)
        log(
            f"  CLEAN group-centred: {int(cl_active.sum())}/{len(cl_active)} active, "
            f"{n_clusters} clusters ({time.time() - t_cl:.1f}s)"
        )

    yv = bundle["y_clean"]
    qchunk = CLEAN_QUERY_CHUNK
    results: dict[str, float] = {}
    for rep in REPS:
        log("")
        log(f"===== REP {rep} | MATCHED-CLEAN STRICT {Xcl.shape[0]} rows (reference only) =====")
        Xq = Xcl_gc["Xcl_gc"] if rep == "GC" else Xcl
        if rep == "RAW":
            S = centroid_scores_raw(ctx["XtrT"], ctx["ytr"], Xq, NCLASS)
        else:
            S = (Xq @ ctx["cent"].T).toarray().astype(np.float32)
        cba = ba(yv, S.argmax(axis=1))
        log(f"  [clean] centroid        BA={cba:.6f}")
        results[f"{rep}|centroid|clean"] = cba
        del S
        _gc.collect()
        kp = (
            run_knn_raw(ctx["XtrT"], ctx["ytr"], Xq, KS, NCLASS, chunk=qchunk)
            if rep == "RAW"
            else run_knn_centred(ctx, Xq, KS, NCLASS, chunk=qchunk)
        )
        for k in KS:
            pba = ba(yv, kp[k].argmax(axis=1))
            log(f"  [clean] knn{k:<2d}           BA={pba:.6f}")
            results[f"{rep}|knn{k}|clean"] = pba
        del kp
        _gc.collect()

    meta["clean_results_ba"] = results
    meta["memory"]["do_clean"] = True
    meta["representation_notes"]["GC"] += f" clean_clusters={gc_cl['n_clean_clusters']}"
    tmp_meta = F_META.with_suffix(".json.tmp")
    tmp_meta.write_text(json.dumps(meta, indent=2))
    os.replace(tmp_meta, F_META)
    log(f"Updated {F_META} with matched_clean results (reference only).")
    del Xcl
    _gc.collect()


def main() -> None:
    t0 = time.time()
    log("=== 46b -- MEMORY-LIGHT group-centred / kNN RETRIEVAL (holdout first) ===")
    log(f"seed={SEED} views={VIEWS} ks={KS} target>={TARGET} do_clean={DO_CLEAN}")
    log("Fix: implicit centred gallery -> NO M@means expansion on 212k rows; no 16 GB peak.")
    log(f"cache dir = {CACHE}")

    bundle, mats = load_inputs()

    if F_STATS.exists():
        log("[cache] gc_stats.joblib")
        stats = joblib.load(F_STATS)
    else:
        log("--- Centred gallery stats (chunked, NO 212k-row M@means expansion) ---")
        stats = build_gallery_stats(mats["Xtr"], bundle["train_groups"], bundle["y_train"])
        atomic_dump(stats, F_STATS)

    gc_ho = build_gc_holdout(bundle, mats)

    # Build the gallery transpose once, then DROP the CSR Xtr before any scoring.
    log("--- Building Xtr.T (single gallery copy) then DEL Xtr before scoring ---")
    XtrT = mats["Xtr"].T.tocsr()
    del mats["Xtr"]
    _gc.collect()
    log(f"  gallery transpose {XtrT.shape}, CSR Xtr released")

    ctx = dict(
        XtrT=XtrT,
        means=stats["means"],
        M=stats["M"],
        row_group=stats["row_group"],
        active=stats["active"],
        norms=stats["norms"],
        cent=stats["cent"],
        ytr=stats["ytr"],
    )

    meta = score_holdout(bundle, mats, ctx, gc_ho, t0)
    log("")
    log("--- HOLDOUT stage complete; Xtr already free. Optional clean next. ---")
    score_clean_optional(bundle, mats, ctx, meta)
    log(f"total runtime {time.time() - t0:.1f}s")
    log("Experiment 46b complete.")


if __name__ == "__main__":
    main()
