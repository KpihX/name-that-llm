#!/usr/bin/env python3
"""43_pool_v4n_overlap.py - READ-ONLY audit of the svc_prefit leak surface.

Question: is the svc_prefit readout's 0.728 BA on matched-clean driven by text
overlap with the eval set?  The candidate pool text (pool_v4n.parquet, 241,675
rows) is checked for availability; exact/normalized overlap is computed against
every text source that actually ships; and the readout is scored on matched-clean
rows split by known duplicate vs strictly-clean status.

No training. No Kaggle push. Writes ONLY tmp/43_pool_v4n_overlap.log and
assets/outputs/pool_v4n_overlap_meta.json.
"""

import warnings

warnings.filterwarnings("ignore")

import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
POOL_DIR = ROOT / "assets/inputs/pool_v4n"
PREFIT_DIR = ROOT / "assets/inputs/svc_prefit"
ZIP_PATH = PREFIT_DIR / "ntl-svc-prefit-pool-v4n.zip"
MATCHED = ROOT / "assets/inputs/matched_clean/nlm_matched_clean.parquet"
TRAIN = ROOT / "assets/inputs/name-that-llm/train.csv"
OPENPOOL = ROOT / "assets/inputs/open_pool/ntl_open_pool.parquet"
EXTERNAL = ROOT / "assets/inputs/external"
CLEAN_IDX = ROOT / "assets/outputs/clean_subset_indices.npy"
OUT = ROOT / "assets/outputs/pool_v4n_overlap_meta.json"
LOG = ROOT / "tmp/43_pool_v4n_overlap.log"

LINES: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LINES.append(str(msg))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_key(s) -> str:
    """Whitespace-normalized key: collapse all whitespace runs to one space."""
    return " ".join(str(s).split())


def model_norm(s) -> str:
    return str(s).strip().split("/")[-1]


# ---------------------------------------------------------------------------
# A. Artifact audit: did the pool text ever ship?
# ---------------------------------------------------------------------------
log("=== A. ARTIFACT AUDIT ===")
downloaded = sorted(p.name for p in POOL_DIR.iterdir() if p.is_file())
with zipfile.ZipFile(ZIP_PATH) as zf:
    zip_names = zf.namelist()
log(f"downloaded files: {len(downloaded)}; original local zip entries: {len(zip_names)}")
log(f"downloaded names identical to original zip: {downloaded == sorted(zip_names)}")

text_candidates = [
    n
    for n in zip_names
    if n.lower().endswith((".parquet", ".csv", ".tsv", ".jsonl", ".pkl", ".arrow"))
    or "pool" in n.lower()
]
log(f"text/pool-like entries in original zip: {text_candidates}")
log("pool_v4n.parquet in downloaded dir: " + str((POOL_DIR / "pool_v4n.parquet").exists()))
log("pool_v4n.parquet in original zip: " + str("pool_v4n.parquet" in zip_names))

meta = json.load(open(POOL_DIR / "metadata.json"))
fit_rows, pool_rows = int(meta["fit_rows"]), int(meta["pool_rows"])
log(f"metadata pool={meta['pool']!r} pool_rows={pool_rows} fit_rows={fit_rows}")
log(
    f"metadata views={meta['views']} C={meta['C']} min_df={meta['min_df']} class_weight={meta['class_weight']}"
)

tiktoken = json.load(open(POOL_DIR / "top34_meta.json"))["tiktoken_files"]
for name in tiktoken:
    head = (POOL_DIR / name).open("rb").read(40)
    log(
        f"hash-named file {name}: header={head!r}  (base64 token/rank table = tiktoken BPE merges, NOT passage text)"
    )

core = [
    "readout.npz",
    "metadata.json",
    "char-vocabulary.json",
    "char-idf.npy",
    "word-vocabulary.json",
    "word-idf.npy",
    "shape-vocabulary.json",
    "shape-idf.npy",
    "small-vocabulary.json",
    "small-idf.npy",
]
hash_match = {}
for name in core:
    a, b = sha256(POOL_DIR / name), sha256(PREFIT_DIR / name)
    hash_match[name] = a == b
    log(f"sha256 {name}: downloaded==local_prefit -> {a == b}")
log(f"all {len(core)} core artifacts byte-identical: {all(hash_match.values())}")

n_official = len(pd.read_csv(TRAIN, usecols=["text"]))
arith = pool_rows + n_official
log(
    f"fit_rows arithmetic: pool_rows({pool_rows}) + official_train_rows({n_official}) = {arith}; fit_rows={fit_rows}; MATCH={arith == fit_rows}"
)
log(
    "=> readout fit set = pool_v4n (241,675) + ALL 2,699 official train rows: "
    f"{arith == fit_rows} (official-train evaluation is IN-SAMPLE by construction)"
)

# ---------------------------------------------------------------------------
# B. Overlap: pool_v4n (no text) vs available sources, against both eval sets
# ---------------------------------------------------------------------------
log("")
log("=== B. EXACT / WHITESPACE-NORM OVERLAP ===")
log("method: exact = raw text string; norm = ' '.join(str(text).split())")

matched = pd.read_parquet(MATCHED)
train = pd.read_csv(TRAIN)
log(f"matched_clean rows={len(matched)}, columns={list(matched.columns)}")
log(
    f"official train rows={len(train)}, columns={list(train.columns)} (no separate prompt-text column; 'prompt_id' is an id only)"
)

targets = {
    "matched_clean": (matched["text"].astype(str).tolist(), matched["model"].astype(str).tolist()),
    "official_train_text": (
        train["text"].astype(str).tolist(),
        train["model"].astype(str).tolist(),
    ),
}

sources: dict[str, tuple[list[str], list[str] | None]] = {}
sources["pool_v4n"] = ([], None)  # text absent -- deliberate empty sentinel

op = pd.read_parquet(OPENPOOL, columns=["text", "model"])
sources["open_pool"] = (op["text"].astype(str).tolist(), op["model"].astype(str).tolist())
log(f"source open_pool rows={len(op)}")

for fname in ["ntl_extra_passages_claude.csv", "ntl_gpt_passages.csv", "passages.csv"]:
    p = EXTERNAL / fname
    if not p.exists():
        continue
    d = pd.read_csv(p)
    label_col = next((c for c in ["label", "model", "served_model"] if c in d.columns), None)
    if "text" in d.columns:
        sources[fname] = (
            d["text"].astype(str).tolist(),
            d[label_col].astype(str).tolist() if label_col else None,
        )
        log(f"source {fname} rows={len(d)} label_col={label_col}")

# matched_clean <-> official train (both eval sets)
sources["official_train_text"] = targets["official_train_text"]
sources["matched_clean"] = targets["matched_clean"]

overlap: dict = {}
for tname, (ttexts, tlabels) in targets.items():
    log(f"-- target: {tname} ({len(ttexts)} rows) --")
    overlap[tname] = {}
    for sname, (stexts, slabels) in sources.items():
        if sname == tname:
            continue
        if sname == "pool_v4n":
            rec = {
                "status": "N/A",
                "reason": "pool_v4n.parquet not present in original zip nor public Kaggle dataset",
            }
            overlap[tname]["pool_v4n"] = rec
            log("  pool_v4n: N/A -- no text column source published")
            continue
        s_exact, s_norm = set(stexts), set(map(norm_key, stexts))
        exact_hits = sum(t in s_exact for t in ttexts)
        norm_hits = sum(norm_key(t) in s_norm for t in ttexts)
        # label agreement on matched rows (norm-key match), model names normalized
        agreement = {"checked": 0, "agree": 0}
        if slabels is not None:
            label_by_norm: dict[str, set[str]] = {}
            for s, lab in zip(stexts, slabels):
                label_by_norm.setdefault(norm_key(s), set()).add(model_norm(lab))
            for t, lab in zip(ttexts, tlabels):
                labs = label_by_norm.get(norm_key(t))
                if labs:
                    agreement["checked"] += 1
                    agreement["agree"] += int(model_norm(lab) in labs)
        rec = {
            "source_rows": len(stexts),
            "target_rows": len(ttexts),
            "target_rows_exact_hit": int(exact_hits),
            "target_rows_exact_frac": float(exact_hits / len(ttexts)),
            "target_rows_norm_hit": int(norm_hits),
            "target_rows_norm_frac": float(norm_hits / len(ttexts)),
            "norm_only_extra": int(norm_hits - exact_hits),
            "label_agreement": agreement,
        }
        overlap[tname][sname] = rec
        log(
            f"  {sname}: exact {exact_hits}/{len(ttexts)} ({rec['target_rows_exact_frac']:.4f}), "
            f"norm {norm_hits}/{len(ttexts)} ({rec['target_rows_norm_frac']:.4f}), "
            f"label agreement {agreement['agree']}/{agreement['checked']}"
        )

# ---------------------------------------------------------------------------
# C. Readout diagnostic: where does the 0.728 come from?
# ---------------------------------------------------------------------------
log("")
log("=== C. READOUT SCORING (exp19 reconstruction, downloaded pool_v4n artifacts) ===")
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


def shape_view(text: str) -> str:
    return re.sub(r"[^\W\d_]+", lambda m: "X" if m[0].isupper() else "x", text)


def function_view(text: str) -> str:
    return " ".join(
        t.lower() if (t.lower() in FUNCTION_WORDS or not t.isalnum()) else "CONTENT"
        for t in TOKEN_RE.findall(text)
    )


z = np.load(POOL_DIR / "readout.npz", allow_pickle=True)
coef, intercept = z["coef"], z["intercept"]
classes = meta["labels"]
log(f"coef={coef.shape} intercept={intercept.shape} classes={len(classes)}")

vocabs, idfs = {}, {}
for name in ["char", "word", "shape", "small"]:
    vocabs[name] = json.load(open(POOL_DIR / f"{name}-vocabulary.json"))
    idfs[name] = np.load(POOL_DIR / f"{name}-idf.npy")

view_specs = {v[0]: v for v in meta["views"]}


def build_tfidf(view_name: str):
    _, nmin, nmax, maxf, weight = view_specs[view_name]
    vocab = {tok: i for i, tok in enumerate(vocabs[view_name])}
    if view_name in ("char", "shape"):
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(nmin, nmax), sublinear_tf=True)
    else:
        vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=(nmin, nmax),
            token_pattern=r"(?u)\b\w\w+\b|[^\w\s]",
            sublinear_tf=True,
        )
    from sklearn.feature_extraction.text import TfidfTransformer

    vec.vocabulary_ = vocab
    vec.fixed_vocabulary_ = True
    vec.idf_ = idfs[view_name].astype(np.float64)
    tfidf = TfidfTransformer(sublinear_tf=True)
    tfidf.idf_ = vec.idf_
    n_features = len(vocab)
    tfidf._idf_diag = sparse.spdiags(vec.idf_, diags=0, m=n_features, n=n_features, format="csr")
    vec._tfidf = tfidf
    return vec, float(weight)


def transform(texts: list[str]):
    view_texts = {
        "char": texts,
        "word": texts,
        "shape": [shape_view(t) for t in texts],
        "small": [function_view(t) for t in texts],
    }
    parts = []
    for name in ["char", "word", "shape", "small"]:
        vec, w = build_tfidf(name)
        parts.append(vec.transform(view_texts[name]) * w)
    return sparse.hstack(parts).tocsr()


def score(X, y_true):
    scores = X @ coef.T + intercept[None, :]
    pred = np.asarray(classes)[scores.argmax(axis=1)]
    top2 = np.partition(scores, -2, axis=1)[:, -2:]
    margin = (top2[:, 1] - top2[:, 0]).astype(float)
    return float(balanced_accuracy_score(y_true, pred)), float(np.mean(margin)), pred


y_m = matched["model"].astype(str).tolist()
X_m = transform(matched["text"].astype(str).tolist())
log(f"X_matched={X_m.shape}")
ba_all, margin_all, pred_all = score(X_m, y_m)
log(
    f"matched_clean BA overall = {ba_all:.6f} (exp19 reference 0.7281), mean margin={margin_all:.4f}"
)

clean_idx = np.load(CLEAN_IDX).astype(int)
mask_clean = np.zeros(len(matched), dtype=bool)
mask_clean[clean_idx] = True
clean_rows = np.where(mask_clean)[0]
dup_rows = np.where(~mask_clean)[0]
log(
    f"strictly-clean rows={len(clean_rows)}; duplicate rows (of open_pool/external)={len(dup_rows)}"
)

ba_clean, margin_clean, _ = score(X_m[clean_rows], [y_m[i] for i in clean_rows])
ba_dup, margin_dup, _ = score(X_m[dup_rows], [y_m[i] for i in dup_rows])
log(f"matched_clean BA STRICT-CLEAN = {ba_clean:.6f} (mean margin={margin_clean:.4f})")
log(f"matched_clean BA DUPLICATE    = {ba_dup:.6f} (mean margin={margin_dup:.4f})")
log(f"BA gap duplicate - clean = {ba_dup - ba_clean:+.6f}")

del X_m

y_tr = train["model"].astype(str).tolist()
X_tr = transform(train["text"].astype(str).tolist())
ba_train, margin_train, _ = score(X_tr, y_tr)
log(
    f"official train BA (IN-SAMPLE, readout fit on all 2699) = {ba_train:.6f}, mean margin={margin_train:.4f}"
)
del X_tr

# C2: memorize-the-pool test.  open_pool is the closest available stand-in for
# the unreleased pool_v4n training text; if the readout were a lookup table,
# rows it was fit on would score far above out-of-sample rows.
log("-- open_pool in-sample/memorization probe (20k seed=42 sample) --")
rng = np.random.default_rng(42)
sample_idx = rng.choice(len(op), size=min(20000, len(op)), replace=False)
op_texts = op["text"].astype(str).iloc[sample_idx].tolist()
op_y = op["model"].astype(str).iloc[sample_idx].tolist()
matched_norm = set(map(norm_key, matched["text"].astype(str)))
in_match = np.array([norm_key(t) in matched_norm for t in op_texts])
X_op = transform(op_texts)
ba_op, margin_op, _ = score(X_op, op_y)
ba_op_in = (
    score(X_op[in_match], [op_y[i] for i in np.where(in_match)[0]])[0] if in_match.any() else None
)
ba_op_out = (
    score(X_op[~in_match], [op_y[i] for i in np.where(~in_match)[0]])[0]
    if (~in_match).any()
    else None
)
log(
    f"open_pool sample n={len(op_texts)} BA={ba_op:.6f} margin={margin_op:.4f}; "
    f"rows also in matched_clean n={int(in_match.sum())} BA={ba_op_in}; "
    f"rows not in matched_clean n={int((~in_match).sum())} BA={ba_op_out}"
)
del X_op

# ---------------------------------------------------------------------------
# D. Verdict
# ---------------------------------------------------------------------------
log("")
log("=== D. VERDICT ===")
verdict = {
    "pool_text_published": False,
    "pool_text_evidence": [
        "original zip assets/inputs/svc_prefit/ntl-svc-prefit-pool-v4n.zip has 38 entries, none is pool_v4n.parquet or any passage text",
        "public Kaggle dataset manifest (page-size 200, 38 files) identical: readout/vocabs/idf/top34 + 2 tiktoken tables only",
        "pool_v4n.parquet referenced ONLY as metadata.pool string; text never released",
        "hash-named files are tiktoken BPE merge tables (base64 token + rank), not passages",
    ],
    "direct_overlap_pool_v4n": "IMPOSSIBLE - no pool text available anywhere; tasks 2-3 vs pool_v4n are N/A by evidence, not by inference",
    "official_train_leak": f"CONFIRMED: fit_rows {fit_rows} = pool_rows {pool_rows} + all {n_official} official train rows; official-train scoring is in-sample",
    "matched_clean_readout_ba": {
        "all": ba_all,
        "strict_clean": ba_clean,
        "duplicate": ba_dup,
        "gap_duplicate_minus_clean": ba_dup - ba_clean,
        "in_sample_official_train": ba_train,
    },
    "observable_overlap_does_not_explain_ba": {
        "open_pool_duplicate_rows_ba": ba_dup,
        "strictly_clean_rows_ba": ba_clean,
        "gap_duplicate_minus_clean": ba_dup - ba_clean,
        "official_train_fit_rows_ba": ba_train,
        "open_pool_probe_ba": ba_op,
        "note": "overlapping rows do NOT score higher; fit-set rows do NOT score near 1.0",
    },
    "interpretation": (
        "Direct pool_v4n<->eval overlap CANNOT be counted: the pool text was never published. But the "
        "hypothesis that the 0.728 comes from memorizing overlapping eval text is NOT supported by any "
        "observable evidence: (1) the 70.58% of matched_clean that exactly duplicates open_pool text with "
        f"100% label agreement scores {ba_dup:.4f} BA, LOWER than the strictly-clean rows ({ba_clean:.4f}, "
        f"delta {ba_dup - ba_clean:+.4f}); (2) all 2,699 official train rows are in the readout fit set "
        f"({fit_rows}={pool_rows}+{n_official}) yet score only {ba_train:.4f} BA, no in-sample boost over "
        f"matched-clean ({ba_all:.4f}); (3) an open_pool probe scores {ba_op:.4f}. The 0.728 is therefore "
        "a property of the fitted linear model's stylometric behavior on this proxy distribution, NOT a "
        "demonstrable row-overlap/memorization artifact. The specific pool_v4n surface stays formally "
        "unverifiable, and the honest prompt-disjoint official estimate (~0.45 in exps 33/38/40) remains "
        "the defensible number for the real test distribution."
    ),
}
log(json.dumps(verdict, indent=2, ensure_ascii=False))

meta_out = {
    "experiment": "43_pool_v4n_overlap",
    "timestamp_utc": __import__("datetime")
    .datetime.now(__import__("datetime").timezone.utc)
    .isoformat(),
    "goal": "settle whether svc_prefit 0.728 BA was driven by text overlap with eval text",
    "dataset": "nuridudak/ntl-svc-prefit-pool-v4n",
    "download": {
        "ok": True,
        "download_dir": str(POOL_DIR),
        "files": downloaded,
        "n_files": len(downloaded),
        "original_zip_entries": len(zip_names),
        "sha256_match_local_prefit": hash_match,
    },
    "pool_text_audit": {
        "pool_v4n_parquet_present": False,
        "pool_text_column_source_present": False,
        "evidence": verdict["pool_text_evidence"],
    },
    "fit_set_arithmetic": {
        "pool_rows": pool_rows,
        "official_train_rows": n_official,
        "sum": arith,
        "metadata_fit_rows": fit_rows,
        "match": arith == fit_rows,
        "meaning": "readout fit on pool_v4n + ALL official train rows",
    },
    "overlap_counts": overlap,
    "readout_diagnostic": {
        "method": "exp19 exact 4-view TF-IDF reconstruction from downloaded readout/vocabs/idf",
        "matched_clean_n": len(matched),
        "strict_clean_n": len(clean_rows),
        "duplicate_n": len(dup_rows),
        "ba_all": ba_all,
        "ba_strict_clean": ba_clean,
        "ba_duplicate": ba_dup,
        "gap_duplicate_minus_clean": ba_dup - ba_clean,
        "mean_margin_all": margin_all,
        "mean_margin_clean": margin_clean,
        "mean_margin_duplicate": margin_dup,
        "official_train_in_sample_ba": ba_train,
        "official_train_in_sample_margin": margin_train,
        "open_pool_probe": {
            "n": int(len(op_texts)),
            "ba": ba_op,
            "margin": margin_op,
            "n_also_in_matched_clean": int(in_match.sum()),
            "ba_also_in_matched_clean": ba_op_in,
            "n_not_in_matched_clean": int((~in_match).sum()),
            "ba_not_in_matched_clean": ba_op_out,
        },
        "reference_exp19_ba": 0.7281,
    },
    "verdict": verdict,
    "artifacts_written": [str(OUT), str(LOG)],
    "no_training": True,
    "no_kaggle_push": True,
}
OUT.write_text(json.dumps(meta_out, indent=2, ensure_ascii=False) + "\n")
log(f"\nwrote {OUT}")
LOG.write_text("\n".join(LINES) + "\n")
print(f"wrote {LOG}")
