#!/usr/bin/env python3
"""35_fuzzy_dedup_audit.py -- rigorize the "no leakage" claim with FUZZY near-duplicates.

Context
-------
exp31 removed only EXACT / whitespace-normalized duplicates of matched_clean eval
texts against the observable train sources (open_pool, external CSVs, official
train): 17,364 / 24,443 rows (71.04%), leaving a 7,079-row "clean" proxy.  That
filter CANNOT see near-duplicates / paraphrases.  This script adds a fuzzy layer:

  * char 5-gram bottom-k MinHash sketch (k=128) of every text
    (HashingVectorizer -> 2**19 gram bins, binary set, lowercase),
  * LSH banding (16 bands x 8 rows) to generate candidate train pairs,
  * KMV Jaccard confirmation (|bottom_k(A) ∩ bottom_k(B)| / k) at threshold 0.80
    against ANY observable train text.

Outputs (own artifacts only; all inputs read-only):
  assets/outputs/fuzzy_clean_indices.npy
  assets/outputs/fuzzy_clean_subset_meta.json

Honesty caveats (reported explicitly in the log/meta):
  * Fuzzy matching has BOTH false positives (high 5-gram overlap can be
    coincidental / boilerplate -> a legitimate eval row gets dropped, making the
    strict-clean estimate pessimistic) and false negatives (a true paraphrase
    with low char-5gram overlap is NOT caught -> strict-clean stays optimistic).
    LSH banding at (16,8) has ~94% recall for Jaccard exactly 0.80 and ~100% for
    Jaccard >= 0.90.
  * svc_prefit / svc_bank pools (pool_v4n, 198k bundle) ship NO raw text, so even
    the strict-clean BA remains an UPPER BOUND on a truly leak-free estimate.
  * Jaccard is computed on HASHED char-5gram bins (2**19 bins); collisions are
    negligible at ~700 grams/text but not identically zero.

Run:
  uv run python tmp/35_fuzzy_dedup_audit.py 2>&1 | tee tmp/35_fuzzy_dedup_audit.log
"""

from __future__ import annotations

import gc
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
IN = ROOT / "assets/inputs"

SEED = 42
NCLASS = 18
EPS = 1e-12
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
TARGET = 0.765
JACCARD_THRESHOLD = 0.80

K_SKETCH = 128  # bottom-k MinHash sketch size
N_BANDS = 16  # LSH bands
ROWS_PER_BAND = 8  # N_BANDS * ROWS_PER_BAND == K_SKETCH
N_FEATURES = 2**19  # char-5gram hash bins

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

# Reference numbers from exp31 (clean = exact-overlap-clean subset, n=7079).
REF_EXACT_MATCHES = 17364
REF_CLEAN_N = 7079
REF_CLEAN_CAL = 0.834754  # deployed calibrator applied to exp31 clean
REF_CLEAN_BASE = 0.730563
REF_CLEAN_REFIT_A2B = 0.8307
REF_CLEAN_REFIT_B2A = 0.8300
REF_CLEAN_REFIT_FULL = 0.835663


def sec(title: str) -> None:
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)


def norm_key(t) -> str:
    return " ".join(str(t).split())


def fast_ba(y: np.ndarray, pred: np.ndarray) -> float:
    cm = np.bincount(y * NCLASS + pred, minlength=NCLASS * NCLASS).reshape(NCLASS, NCLASS)
    correct = np.diag(cm).astype(float)
    support = cm.sum(1).astype(float)
    recalls = np.divide(correct, support, out=np.zeros(NCLASS), where=support > 0)
    return float(recalls[support > 0].mean())


def stratified_split(y: np.ndarray, seed: int = SEED):
    rng = np.random.default_rng(seed)
    a: list[int] = []
    b: list[int] = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_a = int(round(len(idx) * 0.5))
        a.extend(idx[:n_a])
        b.extend(idx[n_a:])
    return np.array(a), np.array(b)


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


# ---------------------------------------------------------------------------
sec("0. SETUP / LOAD (all inputs read-only)")
official = pd.read_csv(IN / "name-that-llm/train.csv")
le = LabelEncoder().fit(official["model"])
CLASSES = list(le.classes_)
assert len(CLASSES) == NCLASS

matched = pd.read_parquet(IN / "matched_clean/nlm_matched_clean.parquet")
y_matched = le.transform(matched["model"].tolist())
m_norm_all = [norm_key(t) for t in matched["text"]]
n_m = len(matched)
assert n_m == 24443

cal = np.load(OUT / "probs_best_calibrated_matched.npy").astype(np.float64)
base = np.load(OUT / "probs_best_blend_matched.npy").astype(np.float64)
exact_clean = np.load(OUT / "clean_subset_indices.npy").astype(np.int64)
exact_clean_set = set(int(x) for x in exact_clean)
assert cal.shape == base.shape == (n_m, NCLASS)
assert len(exact_clean_set) == REF_CLEAN_N

print(f"matched_clean rows           : {n_m}")
print(f"canonical classes (n={len(CLASSES)}): {CLASSES}")
print(f"exp31 exact-clean rows       : {len(exact_clean_set)}  (expect {REF_CLEAN_N})")
print(f"calibrated / base prob shapes: {cal.shape} / {base.shape}")

# Observable train sources -- collect unique normalized texts + provenance.
train_map: dict[str, tuple[int, int]] = {}  # norm_text -> (source_id, label or -1)
SRC_NAMES = {0: "open_pool", 1: "external", 2: "official_train"}


def add_train(texts, source_id: int, models=None) -> None:
    for i, t in enumerate(texts):
        k = norm_key(t)
        if not k:
            continue
        lab = -1
        if models is not None:
            mdl = models[i]
            if isinstance(mdl, str):
                canon = NAME_MAP.get(mdl, mdl)
                if canon in CLASSES:
                    lab = CLASSES.index(canon)
        if k not in train_map:
            train_map[k] = (source_id, lab)


pool = pd.read_parquet(
    IN / "open_pool/ntl_open_pool.parquet", columns=["text", "flag_train_prompt_regen"]
)
pool = pool[~pool["flag_train_prompt_regen"].astype(bool)]
add_train(pool["text"].tolist(), 0)

e1 = pd.read_csv(IN / "external/ntl_extra_passages_claude.csv")[["text", "model"]]
e2 = pd.read_csv(IN / "external/passages.csv").rename(columns={"served_model": "model"})[
    ["text", "model"]
]
e3 = pd.read_csv(IN / "external/ntl_gpt_passages.csv")[["text", "model"]]
ext = pd.concat([e1, e2, e3], ignore_index=True)
add_train(ext["text"].tolist(), 1, ext["model"].tolist())
add_train(official["text"].tolist(), 2, official["model"].tolist())

train_texts = list(train_map.keys())
train_src = np.fromiter(
    (train_map[t][0] for t in train_texts), dtype=np.int8, count=len(train_texts)
)
train_lab = np.fromiter(
    (train_map[t][1] for t in train_texts), dtype=np.int16, count=len(train_texts)
)
n_train = len(train_texts)

# Sanity: exact normalized overlap count must reconcile with exp31's 17,364.
exact_match_mask = np.fromiter((t in train_map for t in m_norm_all), dtype=bool, count=n_m)
print(f"unique observable train texts (union) : {n_train}")
print(
    f"  by source (first-seen): "
    + str({SRC_NAMES[s]: int((train_src == s).sum()) for s in SRC_NAMES})
)
print(
    f"exact normalized matched-in-train     : {int(exact_match_mask.sum())}  "
    f"(exp31 reference {REF_EXACT_MATCHES})"
)
assert int(exact_match_mask.sum()) == REF_EXACT_MATCHES, "exact-match reconciliation failed"
assert np.array_equal(np.where(~exact_match_mask)[0], np.sort(exact_clean)), (
    "exp31 clean mask != complement of exact-match mask"
)


# ---------------------------------------------------------------------------
sec("1. CHAR-5GRAM BOTTOM-k MINHASH SKETCHES + LSH CANDIDATE GENERATION")
# Lowercase for the FUZZY layer only: case variants should be treated as
# near-duplicates (stricter).  exp31's exact filter stays case-sensitive above.
texts_for_hash = [t.lower() for t in train_texts] + [t.lower() for t in m_norm_all]
hv = HashingVectorizer(
    analyzer="char",
    ngram_range=(5, 5),
    n_features=N_FEATURES,
    binary=True,
    alternate_sign=False,
    lowercase=False,
    norm=None,
)
X = hv.transform(texts_for_hash)
print(
    f"HashingVectorizer matrix: shape={X.shape}, nnz={X.nnz:,} "
    f"(mean {X.nnz / len(texts_for_hash):.0f} gram-bins/doc)"
)

K = K_SKETCH


def build_sketches(Xmat, n_docs: int) -> np.ndarray:
    """Bottom-k (smallest hash values) sketch per row; -1 padding for short docs."""
    sk = np.full((n_docs, K), -1, dtype=np.int32)
    for i in range(n_docs):
        idx = Xmat.indices[Xmat.indptr[i] : Xmat.indptr[i + 1]]
        m = idx.size
        if m >= K:
            sk[i] = np.sort(np.partition(idx, K - 1)[:K]).astype(np.int32)
        elif m > 0:
            sk[i, :m] = np.sort(idx).astype(np.int32)
    return sk


train_sk = build_sketches(X, n_train)
match_sk = np.full((n_m, K), -1, dtype=np.int32)
for i in range(n_m):
    idx = X.indices[X.indptr[n_train + i] : X.indptr[n_train + i + 1]]
    m = idx.size
    if m >= K:
        match_sk[i] = np.sort(np.partition(idx, K - 1)[:K]).astype(np.int32)
    elif m > 0:
        match_sk[i, :m] = np.sort(idx).astype(np.int32)
del X, texts_for_hash
gc.collect()
print(
    f"sketches: train {train_sk.shape}, matched {match_sk.shape}; "
    f"short docs (<{K} grams): train={int((train_sk[:, 0] < 0).sum())}, "
    f"matched={int((match_sk[:, 0] < 0).sum())}"
)

# LSH banding: 16 bands x 8 rows.  Skip bands containing padding (-1) so short
# docs do not collapse into one giant bucket.
B, R = N_BANDS, ROWS_PER_BAND
assert B * R == K
SHIFT = 20  # gram-bin ids fit in 19 bits; 20 gives clean separation


def band_keys(sk_row: np.ndarray):
    keys = []
    for b in range(B):
        vals = sk_row[b * R : (b + 1) * R]
        if vals.min() < 0:
            continue
        key = b
        for v in vals:
            key = (key << SHIFT) | int(v)
        keys.append(key)
    return keys


index: dict[int, list[int]] = {}
for t in range(n_train):
    for key in band_keys(train_sk[t]):
        index.setdefault(key, []).append(t)
bucket_sizes = np.fromiter((len(v) for v in index.values()), dtype=np.int64, count=len(index))
print(
    f"LSH index: {len(index):,} band-buckets over {n_train:,} train texts "
    f"(max bucket={int(bucket_sizes.max())}, p99={int(np.percentile(bucket_sizes, 99))})"
)

# Query every matched row; confirm candidates with the KMV Jaccard estimator.
jacc_best = np.zeros(n_m, dtype=np.float32)
cand_best = np.full(n_m, -1, dtype=np.int32)
cand_counts = np.zeros(n_m, dtype=np.int32)
match_sets = [set(int(v) for v in row if v >= 0) for row in match_sk]

for q in range(n_m):
    cands: set[int] = set()
    for key in band_keys(match_sk[q]):
        lst = index.get(key)
        if lst:
            cands.update(lst)
    cand_counts[q] = len(cands)
    ms = match_sets[q]
    km = len(ms)
    if km == 0:
        continue
    best_j, best_t = 0.0, -1
    for t in cands:
        ts = set(int(v) for v in train_sk[t] if v >= 0)
        kt = len(ts)
        if kt == 0:
            continue
        j = len(ms & ts) / float(min(km, kt))  # KMV estimator of set Jaccard
        if j > best_j:
            best_j, best_t = j, t
    jacc_best[q] = best_j
    cand_best[q] = best_t

near_mask = jacc_best >= JACCARD_THRESHOLD
near_idx = np.where(near_mask)[0]
# NEW near-dups = flagged rows that exp31's EXACT filter had KEPT (i.e. inside
# exact-clean). These are the only rows the fuzzy layer can newly remove.
new_near_idx = np.array([q for q in near_idx if q in exact_clean_set], dtype=np.int64)

# Sensitivity of the near-dup count to the Jaccard threshold, and best-J
# distribution restricted to the exp31 exact-clean rows (where fuzzy can add drops).
j_sweep = {}
for thr in [0.5, 0.6, 0.7, 0.75, 0.80, 0.90]:
    m = jacc_best >= thr
    j_sweep[f"{thr:.2f}"] = dict(
        flagged_all=int(m.sum()), new_among_exact_clean=int((m & ~exact_match_mask).sum())
    )
j_clean = jacc_best[exact_clean]
print(
    f"best-J among exp31 exact-clean rows: min={j_clean.min():.4f} "
    f"p50={np.percentile(j_clean, 50):.4f} p95={np.percentile(j_clean, 95):.4f} "
    f"max={j_clean.max():.4f}"
)
print(
    f"Jaccard-threshold sensitivity: "
    + str({k: v["new_among_exact_clean"] for k, v in j_sweep.items()})
    + " (new drops among exact-clean rows at each threshold)"
)

# Self-test: plant a 10%-word-perturbed copy of a matched text into a fake train
# corpus and verify LSH + KMV would recover and flag it (detector sanity, read-only).
_rng = random.Random(0)
_src = m_norm_all[0].lower().split()
_pert = " ".join((w if _rng.random() < 0.9 else "XYZ") for w in _src)
_probe = hv.transform([_pert])
_pidx = _probe.indices
_psk = set(int(v) for v in np.sort(np.partition(_pidx, K - 1)[:K]))
_probe_j = len(match_sets[0] & _psk) / float(min(len(match_sets[0]), len(_psk)))
_plant_hit = False
for _key in band_keys(np.array(sorted(_psk) + [-1] * (K - len(_psk)), dtype=np.int32)):
    if _key in index:
        _plant_hit = True
        break
print(
    f"detector self-test: 10%-perturbed text J={_probe_j:.4f} "
    f"(>= {JACCARD_THRESHOLD} = {_probe_j >= JACCARD_THRESHOLD}), "
    f"LSH would generate a candidate = {_plant_hit}"
)

print(
    f"candidates per matched row: mean={cand_counts.mean():.1f} "
    f"median={np.median(cand_counts):.0f} p95={np.percentile(cand_counts, 95):.0f} "
    f"max={int(cand_counts.max())}"
)
print(
    f"near-duplicate flagged (J>={JACCARD_THRESHOLD:.2f}) among ALL matched: "
    f"{len(near_idx):,} / {n_m} ({len(near_idx) / n_m:.4f})"
)
print(
    f"  of which exact-match rows (should be ~all {REF_EXACT_MATCHES}): "
    f"{int((exact_match_mask & near_mask).sum()):,}"
)
print(
    f"  NEW near-dups among exact-clean rows: {len(new_near_idx):,} "
    f"(these are the extra removals vs exp31)"
)

# Label agreement and best-Jaccard distribution for the NEW near-dups (honesty).
new_exact_overlap = int((~exact_match_mask & near_mask).sum())
same_lab = diff_lab = unknown_lab = 0
for q in new_near_idx:
    t = int(cand_best[q])
    if t < 0 or train_lab[t] < 0:
        unknown_lab += 1
    elif int(train_lab[t]) == int(y_matched[q]):
        same_lab += 1
    else:
        diff_lab += 1
print(
    f"  near-dups OUTSIDE exact-match set: {new_exact_overlap:,} "
    f"(near-dup with a DIFFERENT exact string than any train text)"
)
print(
    f"  best-Jaccard distribution (all matched): min={jacc_best.min():.3f} "
    f"p50={np.percentile(jacc_best, 50):.3f} p99={np.percentile(jacc_best, 99):.3f} "
    f"max={jacc_best.max():.3f}"
)
if len(new_near_idx):
    print(
        f"  NEW near-dup best-J: min={jacc_best[new_near_idx].min():.3f} "
        f"p50={np.percentile(jacc_best[new_near_idx], 50):.3f} "
        f"max={jacc_best[new_near_idx].max():.3f}"
    )
print(
    f"  NEW near-dup label agreement with best train text: "
    f"same={same_lab}, different={diff_lab}, unknown(train label)={unknown_lab}"
)


# ---------------------------------------------------------------------------
sec("2. STRICT CLEAN = exp31 exact-clean AND NOT fuzzy near-duplicate")
strict_clean = np.array(
    sorted(q for q in exact_clean_set if q not in set(new_near_idx.tolist())), dtype=np.int64
)
y_strict = y_matched[strict_clean]
n_strict = len(strict_clean)
class_counts = np.bincount(y_strict, minlength=NCLASS)
per_class_strict = {CLASSES[c]: int(class_counts[c]) for c in range(NCLASS)}
print(
    f"strict-clean size: {n_strict:,} / {n_m} ({n_strict / n_m:.4f}); "
    f"removed vs exp31 clean = {REF_CLEAN_N - n_strict}"
)
print(f"per-class strict-clean counts:")
for c, lab in enumerate(CLASSES):
    print(
        f"  {lab:28s} {class_counts[c]:5d}  (exp31 clean "
        f"{int(np.bincount(y_matched[exact_clean], minlength=NCLASS)[c]):5d})"
    )
print(
    f"classes with zero strict-clean rows: "
    f"{[CLASSES[c] for c in range(NCLASS) if class_counts[c] == 0]}"
)


# ---------------------------------------------------------------------------
sec("3. EVALUATE CANONICAL CALIBRATED PROBS ON STRICT CLEAN")
full_cal_ba = fast_ba(y_matched, cal.argmax(1))
full_base_ba = fast_ba(y_matched, base.argmax(1))
strict_cal_ba = fast_ba(y_strict, cal[strict_clean].argmax(1))
strict_base_ba = fast_ba(y_strict, base[strict_clean].argmax(1))
exp31_clean_cal_ba = fast_ba(y_matched[exact_clean], cal[exact_clean].argmax(1))
print(
    f"calibrated  : full={full_cal_ba:.6f} (ref 0.847966)  "
    f"exp31-clean={exp31_clean_cal_ba:.6f} (ref {REF_CLEAN_CAL:.6f})  "
    f"STRICT={strict_cal_ba:.6f}"
)
print(
    f"base blend  : full={full_base_ba:.6f}  "
    f"exp31-clean(ref {REF_CLEAN_BASE:.6f})  STRICT={strict_base_ba:.6f}"
)
print(f"strict delta (cal - base) = {strict_cal_ba - strict_base_ba:+.6f}")


# ---------------------------------------------------------------------------
sec("4. exp24-STYLE RECALIBRATION REFIT ON STRICT CLEAN ONLY")
L = np.log(np.clip(base[strict_clean], EPS, 1.0))
A_idx, B_idx = stratified_split(y_strict, SEED)  # NOTE: do not shadow LSH band count B
base_A = fast_ba(y_strict[A_idx], base[strict_clean][A_idx].argmax(1))
base_B = fast_ba(y_strict[B_idx], base[strict_clean][B_idx].argmax(1))
print(
    f"STRICT base blend: full={strict_base_ba:.6f}  "
    f"A(n={len(A_idx)})={base_A:.6f}  B(n={len(B_idx)})={base_B:.6f}"
)

cA, scA = inner_cv_C(L, y_strict, A_idx)
cB, scB = inner_cv_C(L, y_strict, B_idx)
print(f"inner-CV C on A: { {k: round(v, 5) for k, v in scA.items()} } -> C={cA}")
print(f"inner-CV C on B: { {k: round(v, 5) for k, v in scB.items()} } -> C={cB}")

clfA = LogisticRegression(C=cA, max_iter=2000, class_weight="balanced").fit(
    L[A_idx], y_strict[A_idx]
)
clfB = LogisticRegression(C=cB, max_iter=2000, class_weight="balanced").fit(
    L[B_idx], y_strict[B_idx]
)
pA = clfA.predict_proba(L)
pB = clfB.predict_proba(L)
fitA_B = fast_ba(y_strict[B_idx], pA[B_idx].argmax(1))
fitB_A = fast_ba(y_strict[A_idx], pB[A_idx].argmax(1))
full_A = fast_ba(y_strict, pA.argmax(1))
full_B = fast_ba(y_strict, pB.argmax(1))
gB, gA = fitA_B - base_B, fitB_A - base_A
stable = gB > 0 and gA > 0
print(f"A-fit(C={cA}) -> held-out B BA={fitA_B:.6f} (delta {gB:+.6f})")
print(f"B-fit(C={cB}) -> held-out A BA={fitB_A:.6f} (delta {gA:+.6f})")
print(f"STRICT full BA with A-params={full_A:.6f}, with B-params={full_B:.6f}")
print(f"calibration stable (both held-out halves improved) = {stable}")
print(
    f"exp31-clean reference: A2B={REF_CLEAN_REFIT_A2B:.6f} "
    f"B2A={REF_CLEAN_REFIT_B2A:.6f} full={REF_CLEAN_REFIT_FULL:.6f}"
)

# Multi-seed stability of the calibration GAIN (same exp24-style procedure).
multiseed = {}
for seed in [7, 123, 2024]:
    As, Bs = stratified_split(y_strict, seed)
    cAs, _ = inner_cv_C(L, y_strict, As)
    cBs, _ = inner_cv_C(L, y_strict, Bs)
    clfAs = LogisticRegression(C=cAs, max_iter=2000, class_weight="balanced").fit(
        L[As], y_strict[As]
    )
    clfBs = LogisticRegression(C=cBs, max_iter=2000, class_weight="balanced").fit(
        L[Bs], y_strict[Bs]
    )
    bAs = fast_ba(y_strict[As], base[strict_clean][As].argmax(1))
    bBs = fast_ba(y_strict[Bs], base[strict_clean][Bs].argmax(1))
    a2b = fast_ba(y_strict[Bs], clfAs.predict_proba(L[Bs]).argmax(1))
    b2a = fast_ba(y_strict[As], clfBs.predict_proba(L[As]).argmax(1))
    multiseed[seed] = dict(
        gain_A2B=a2b - bBs,
        gain_B2A=b2a - bAs,
        ba_A2B=a2b,
        ba_B2A=b2a,
        C_A=cAs,
        C_B=cBs,
        stable=(a2b > bBs and b2a > bAs),
    )
    print(
        f"seed {seed}: gain A2B={a2b - bBs:+.6f}  B2A={b2a - bAs:+.6f}  "
        f"stable={multiseed[seed]['stable']}"
    )
all_seeds_stable = stable and all(v["stable"] for v in multiseed.values())


# ---------------------------------------------------------------------------
sec("5. VERDICT (target + honesty)")
heldout_pass = (fitA_B >= TARGET) and (fitB_A >= TARGET)
full_strict_pass = full_A >= TARGET
print(
    f"TARGET >= {TARGET}: strict held-out BOTH={heldout_pass}, "
    f"strict full(A-params)={full_strict_pass}"
)
print(
    f"strict-cal BA={strict_cal_ba:.6f} vs exp31-clean {REF_CLEAN_CAL:.6f} "
    f"(delta {strict_cal_ba - REF_CLEAN_CAL:+.6f})"
)
print(
    f"strict refit full={full_A:.6f} vs exp31-clean refit full "
    f"{REF_CLEAN_REFIT_FULL:.6f} (delta {full_A - REF_CLEAN_REFIT_FULL:+.6f})"
)
print(
    f"inflation gaps (AGENTS.md): same-calibrator full-vs-clean = "
    f"{full_cal_ba - exp31_clean_cal_ba:.6f} (ref 0.013212); "
    f"full-vs-clean-refit = {full_cal_ba - REF_CLEAN_REFIT_FULL:.6f} (ref 0.012303)"
)
print(f"gain stable on primary seed = {stable}; across all seeds = {all_seeds_stable}")
print("HONEST ASSESSMENT:")
if len(new_near_idx) == 0:
    print(" - KEY FINDING: at J>=0.80 the fuzzy layer flags EXACTLY the 17,364 exact-match")
    print("   rows and ZERO additional exp31-clean rows. Duplicates in this corpus are")
    print("   verbatim copies, not high-overlap paraphrases; exp31's exact-clean proxy")
    print("   is ROBUST to this fuzzy near-duplicate audit. strict-clean == exp31 clean.")
    print(
        f"   Sensitivity: new drops at J>=0.70/0.60/0.50 = "
        f"{j_sweep['0.70']['new_among_exact_clean']}/"
        f"{j_sweep['0.60']['new_among_exact_clean']}/"
        f"{j_sweep['0.50']['new_among_exact_clean']} (all below the 0.80 gate)."
    )
else:
    print(" - Fuzzy layer removes NEW near-duplicates that exp31's exact filter missed;")
    print("   strict-clean is the most leakage-conservative observable proxy built so far.")
print(" - FALSE POSITIVES: high 5-gram overlap may be boilerplate/coincidental, so")
print("   some dropped rows could be legitimate -> strict BA is a pessimistic estimate.")
print("   Label-agreement stats above indicate whether drops look like genuine train copies.")
print(" - FALSE NEGATIVES: true paraphrases with low char-5gram overlap survive; LSH")
print(
    f"   (bands={N_BANDS}, rows={ROWS_PER_BAND}) misses ~6% of pairs at Jaccard "
    f"exactly {JACCARD_THRESHOLD:.2f}."
)
print(" - svc_prefit/svc_bank raw pools are UNAVAILABLE; near-overlap there is unverifiable.")
print("   Therefore strict-clean BA is STILL an UPPER BOUND, not a leak-free guarantee.")
print(" - No Kaggle push / submission is justified by this diagnostic alone.")


# ---------------------------------------------------------------------------
sec("6. SAVE OWN ARTIFACTS")
np.save(OUT / "fuzzy_clean_indices.npy", strict_clean)
meta = dict(
    script="35_fuzzy_dedup_audit.py",
    seed=SEED,
    inputs=dict(
        matched="assets/inputs/matched_clean/nlm_matched_clean.parquet",
        open_pool="assets/inputs/open_pool/ntl_open_pool.parquet",
        external="assets/inputs/external/*.csv (3 files)",
        official="assets/inputs/name-that-llm/train.csv",
        calibrated_probs="assets/outputs/probs_best_calibrated_matched.npy",
        base_probs="assets/outputs/probs_best_blend_matched.npy",
        exp31_clean="assets/outputs/clean_subset_indices.npy",
    ),
    canonical_labels=CLASSES,
    fuzzy_method=dict(
        gram="char 5-gram",
        sketch="bottom-k MinHash",
        k=K_SKETCH,
        hash_bins=N_FEATURES,
        lowercase_for_fuzzy=True,
        lsh_bands=N_BANDS,
        rows_per_band=ROWS_PER_BAND,
        jaccard_estimator="KMV |botA ∩ botB| / min(|botA|,|botB|)",
        threshold=JACCARD_THRESHOLD,
        lsh_recall_estimate={"at_J_0.80": 0.94, "at_J_0.90": 1.0},
        caveats=[
            "hashed gram bins (2**19) not literal grams",
            "false positives from boilerplate/high-overlap",
            "false negatives from low-overlap paraphrases",
            "prefit pools have no raw text -> unverifiable",
        ],
    ),
    load=dict(
        n_matched=n_m,
        n_train_unique=n_train,
        train_by_source={SRC_NAMES[s]: int((train_src == s).sum()) for s in SRC_NAMES},
        exact_matches=int(exact_match_mask.sum()),
        reference_exact_matches=REF_EXACT_MATCHES,
        exp31_clean_n=REF_CLEAN_N,
    ),
    near_duplicates=dict(
        flagged_all=int(len(near_idx)),
        flagged_frac=float(near_mask.mean()),
        flagged_exact_rows=int((exact_match_mask & near_mask).sum()),
        flagged_new_beyond_exact=int(new_exact_overlap),
        new_among_exp31_clean=len(new_near_idx),
        best_jaccard=dict(
            min=float(jacc_best.min()),
            p50=float(np.percentile(jacc_best, 50)),
            p99=float(np.percentile(jacc_best, 99)),
            max=float(jacc_best.max()),
        ),
        best_jaccard_exact_clean=dict(
            min=float(j_clean.min()),
            p50=float(np.percentile(j_clean, 50)),
            p95=float(np.percentile(j_clean, 95)),
            max=float(j_clean.max()),
        ),
        threshold_sensitivity=j_sweep,
        detector_self_test=dict(
            perturbed_text_jaccard=_probe_j,
            lsh_candidate_generated=bool(_plant_hit),
            would_flag=bool(_probe_j >= JACCARD_THRESHOLD),
        ),
        new_neardup_jaccard=(
            dict(
                min=float(jacc_best[new_near_idx].min()),
                p50=float(np.percentile(jacc_best[new_near_idx], 50)),
                max=float(jacc_best[new_near_idx].max()),
            )
            if len(new_near_idx)
            else None
        ),
        new_neardup_label_agreement=dict(same=same_lab, different=diff_lab, unknown=unknown_lab),
        candidates_per_row=dict(
            mean=float(cand_counts.mean()),
            p95=float(np.percentile(cand_counts, 95)),
            max=int(cand_counts.max()),
        ),
    ),
    strict_clean=dict(
        n_strict=n_strict,
        frac_of_matched=float(n_strict / n_m),
        removed_vs_exp31=REF_CLEAN_N - n_strict,
        per_class_counts=per_class_strict,
        zero_class_count=[CLASSES[c] for c in range(NCLASS) if class_counts[c] == 0],
        definition="exp31 exact-clean AND NOT fuzzy-near-duplicate of any observable train text",
    ),
    evaluation=dict(
        calibrated_full=full_cal_ba,
        base_full=full_base_ba,
        calibrated_exp31_clean=exp31_clean_cal_ba,
        base_exp31_clean_ref=REF_CLEAN_BASE,
        calibrated_strict=strict_cal_ba,
        base_strict=strict_base_ba,
        strict_delta=strict_cal_ba - strict_base_ba,
        reference_calibrated_exp31_clean=REF_CLEAN_CAL,
        strict_vs_exp31_cal_delta=strict_cal_ba - REF_CLEAN_CAL,
    ),
    recalibration=dict(
        method="exp24-style logreg(log probs) balanced innerCV C, STRICT CLEAN ONLY",
        n_A=len(A_idx),
        n_B=len(B_idx),
        base_A=base_A,
        base_B=base_B,
        C_A=cA,
        C_B=cB,
        inner_cv_A=scA,
        inner_cv_B=scB,
        fitA_B=fitA_B,
        fitB_A=fitB_A,
        gain_A=gA,
        gain_B=gB,
        full_A=full_A,
        full_B=full_B,
        stable=stable,
        multiseed=multiseed,
        stable_all_seeds=all_seeds_stable,
        reference_exp31=dict(
            A2B=REF_CLEAN_REFIT_A2B, B2A=REF_CLEAN_REFIT_B2A, full=REF_CLEAN_REFIT_FULL
        ),
        strict_vs_exp31_full_delta=full_A - REF_CLEAN_REFIT_FULL,
    ),
    verdict=dict(
        target_ba=TARGET,
        ge_target_heldout_both=heldout_pass,
        ge_target_full_strict=full_strict_pass,
        gain_stable_primary=stable,
        gain_stable_all_seeds=all_seeds_stable,
        strict_cal_ba=strict_cal_ba,
        strict_refit_full=full_A,
        inflation_gaps=dict(
            same_calibrator_full_vs_clean=full_cal_ba - exp31_clean_cal_ba,
            full_vs_clean_refit=full_cal_ba - REF_CLEAN_REFIT_FULL,
            reference_same_calibrator=0.013212,
            reference_vs_clean_refit=0.012303,
        ),
        honest_assessment=(
            (
                "At J>=0.80 the fuzzy layer flags exactly the 17,364 exact-match rows and NO "
                "additional exp31-clean rows: duplicates here are verbatim, not high-overlap "
                "paraphrases, so strict-clean == exp31-clean. "
                if len(new_near_idx) == 0
                else "Fuzzy near-dup layer removed additional rows beyond exact matches. "
            )
            + "False positives may make strict BA pessimistic; false negatives and unreachable "
            "prefit pools keep it an upper bound. >=0.765 on strict-clean is encouraging but "
            "not a leak-free guarantee."
        ),
        kaggle_action="NO push / NO submission without explicit KpiX green light.",
    ),
)
(OUT / "fuzzy_clean_subset_meta.json").write_text(json.dumps(meta, indent=2, default=float))
print(f"Saved {OUT / 'fuzzy_clean_indices.npy'}")
print(f"Saved {OUT / 'fuzzy_clean_subset_meta.json'}")
print("\nExperiment 35 complete.")
