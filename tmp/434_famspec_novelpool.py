#!/usr/bin/env python3
"""PRE-DECLARED test: does the *famspec mechanism* recreate orthogonality on novel text?

PURPOSE
-------
The single most orthogonal guard-passing signal of the campaign is
``famspec_center_k100`` (corr 0.0987 vs the 12-signal base, gate 0.754111,
gain +0.010456, F1/F2/F3 pass): a 5-family specialist head (equal 1/5 family
prior, within-family multiclass LogisticRegression) fitted on PB-115 features
that were centered by label-free text-inferred prompt groups. Every *novel
pool* signal tested so far used either a flat 18-way head (exp410, corr
0.56-0.66) or a family PRIOR (exp419, structurally unable to change the
within-family ranking). exp421 applied centering to a flat LinearSVC head on
the novel pool and reduced correlation 0.616 -> 0.501 but produced no F3 gain.

This experiment fits the ACTUAL famspec mechanism -- five family-specialist
heads over the 18 canonical classes, equal 1/5 prior, on label-free group-
CENTERED features -- on 103,369 verified-novel labeled rows (+ official FIT
fold rows), and scores each prompt-disjoint held-out official fold with
label-free k=100 text-inferred centering. An UNCENTERED control is identical in
every other respect so the centering delta is strictly attributable. The key
question: does this mechanism recreate the famspec orthogonality (F2) and a
real cross-fitted gate gain (F3) on genuinely novel passages?

PRE-DECLARED RECIPE (fixed before any result was seen; NO evaluation tuning)
---------------------------------------------------------------------------
For each prompt-disjoint utkarsh fold f in 0..4:

  1. FIT ROWS (pre-declared): all official rows with folds != f (prompt-
     disjoint from the held fold) PLUS all 103,369 novel-pool rows. The pool
     is verified decontaminated vs official train (novelpool_build_meta.json:
     excluded_official_train_md5 = 0, internal_duplicate_md5 = 0); we assert
     zero normalized-exact overlap again at load time.
  2. Fit TF-IDF word(1,2) + char_wb(3,5), sublinear_tf, min_df=2,
     max_features=50000 per view, on FIT-ONLY text; hstack to sparse CSR.
  3. Fit TruncatedSVD(n_components=256, n_iter=5, random_state=42) on the
     sparse FIT matrix (label-free), transform FIT -> Xtr and held fold -> Xte.
  4. TRAIN GROUPS (label-free, REAL keys): official FIT rows are grouped by
     their true ``prompt_id``; novel-pool rows by their true ``prompt_group``
     from ``assets/outputs/novelpool_qwen3emb_prompt_map.parquet`` (derived
     from the source ``prompt_canon`` / newauth ``prompt_id``). CAVEAT fixed in
     advance: 22,584 nlm_pool_v5 rows carry the literal key ``pq:nan`` in that
     map and therefore form one large group; they are kept verbatim, never
     re-grouped after seeing a score.
  5. CENTERED ARM: subtract each train group's mean from its own rows (the
     mean is computed on the unmodified Xtr, groups are disjoint). INFERENCE:
     k=100 groups inferred from HELD-OUT TEXT ALONE via the verbatim
     ``tmp/257::infer_groups`` (AST-extracted at runtime), subtract each
     group's mean from Xte.
  6. UNCENTERED CONTROL: identical TF-IDF/SVD/data/groups bookkeeping but NO
     centering at train or inference.
  7. HEAD (verbatim ``tmp/307::fit_predict('famspec', ...)``):
     StandardScaler on the arm's Xtr; for each of
     claude/gemini/glm/gpt/other fit LogisticRegression(C=0.05,
     class_weight='balanced', max_iter=2000, random_state=42) on the within-
     family relabelled classes; write ``within / 5`` into that family's 18-way
     columns (equal 1/5 family prior). Singleton families (none here) get a
     flat 1/5. OOF[te] = log(clipped probability) in canonical CLASSES order
     (imported from ``scripts/canonical_gate.CLASSES``, never retyped).
  8. Per-fold atomic checkpoint of both arms (temp file + os.replace).

No outer0 use, no test data, no weight tuning, no hyperparameter search.

ARGS
----
--data-dir   staged dir with novel_pool.parquet, train.csv, folds.npy,
             novelpool_qwen3emb_prompt_map.parquet (default /tmp/ntl/434_famspec/data)
--out-dir    atomic OOF npy + meta json destination (default /tmp/ntl/434_famspec/out)
--src-dir    project root holding scripts/ and tmp/ for canonical imports
             (default /tmp/ntl/434_famspec/project)
--arms       subset of {centered, uncentered} (default both)
--svd-dim    SVD components (pre-declared 256)
--max-features  per-view TF-IDF vocabulary cap (pre-declared 50000)
--k-groups   label-free inference group count (pre-declared 100)
--allow-local  escape hatch for smoke tests only; default refuses non-/tmp/ntl out

RETURN
------
Writes ``<arm>_oof.npy`` (2699,18) and ``<arm>_train_meta.json`` per arm plus
``run_meta.json`` to ``--out-dir``. Prints per-fold held-out argmax accuracy
(diagnostic only -- the gate uses k=2 cross-fitted BA). Exit 0 on success,
2 on a data/alignment error, 3 if local compute is not explicitly allowed.

EXAMPLES
--------
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \\
      /tmp/ntl/venv_512/bin/python tmp/434_famspec_novelpool.py \\
      --data-dir /tmp/ntl/434_famspec/data --out-dir /tmp/ntl/434_famspec/out \\
      --src-dir /tmp/ntl/434_famspec/project

    /tmp/ntl/venv_512/bin/python tmp/434_famspec_novelpool.py \\
      --arms centered --svd-dim 256 --k-groups 100 --allow-local
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize

ARMS = ("centered", "uncentered")
FAMILIES = ("claude", "gemini", "glm", "gpt", "other")
NAN_PROMPT_KEY = "pq:nan"  # pre-declared caveat: one large real-key group


# --------------------------------------------------------------------------- #
# atomic helpers
# --------------------------------------------------------------------------- #
def atomic_npy(dest: Path, arr: np.ndarray, require_finite: bool = True) -> Path:
    """Atomically persist a numpy array (temp file + os.replace).

    Args:
        dest: final ``.npy`` destination.
        arr: array to persist.
        require_finite: assert finiteness (True for final OOF, False for the
            resumable ``*.partial.npy`` whose not-yet-scored folds are NaN).

    Returns:
        The final destination path.

    Examples::

        >>> import tempfile
        >>> p = atomic_npy(Path(tempfile.gettempdir()) / '434_smoke.npy',
        ...                np.zeros((2, 3)))
        >>> np.load(p).shape
        (2, 3)
        >>> q = atomic_npy(Path(tempfile.gettempdir()) / '434_partial.npy',
        ...                np.array([np.nan]), require_finite=False)
        >>> np.isnan(np.load(q)[0])
        np.True_
        >>> atomic_npy(Path(tempfile.gettempdir()) / '434_bad.npy',
        ...            np.array([np.nan]))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ...
        ValueError: non-finite array for ...434_bad.npy
    """
    if require_finite and not np.isfinite(arr).all():
        raise ValueError(f"non-finite array for {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".npy.tmp")
    with temp.open("wb") as fh:
        np.save(fh, np.asarray(arr, dtype=np.float64))
    os.replace(temp, dest)
    return dest


def atomic_json(dest: Path, obj: dict[str, Any]) -> Path:
    """Atomically persist a JSON object (temp file + os.replace).

    Args:
        dest: final ``.json`` destination.
        obj: JSON-serialisable dictionary.

    Returns:
        The final destination path.

    Examples::

        >>> import tempfile
        >>> p = atomic_json(Path(tempfile.gettempdir()) / '434_smoke.json',
        ...                 {'ok': True})
        >>> json.loads(p.read_text())['ok']
        True
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".json.tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, dest)
    return dest


# --------------------------------------------------------------------------- #
# canonical imports (never retype class order / group recipe / head)
# --------------------------------------------------------------------------- #
def import_canonical(src_dir: Path) -> list[str]:
    """Import CLASSES verbatim from ``scripts/canonical_gate.py``.

    Args:
        src_dir: project root containing ``scripts/canonical_gate.py``.

    Returns:
        The canonical 18-class list (exact object from the canonical module).

    Examples::

        >>> classes = import_canonical(Path('/tmp/ntl/434_famspec/project'))  # doctest: +SKIP
        >>> len(classes)  # doctest: +SKIP
        18
    """
    scripts = src_dir / "scripts"
    if not (scripts / "canonical_gate.py").is_file():
        raise RuntimeError(f"canonical_gate.py not found under {scripts}")
    sys.path.insert(0, str(scripts))
    import canonical_gate as cg  # noqa: E402

    return list(cg.CLASSES)


def load_infer_groups(src_dir: Path) -> Callable[[list[str], int], list[np.ndarray]]:
    """Load the VERBATIM ``tmp/257::infer_groups`` without importing lightgbm.

    ``tmp/257_pb115_inferred_groups.py`` imports lightgbm at module level for
    unrelated helpers; the remote host lacks it. We AST-extract only the
    ``infer_groups`` definition from that exact file and exec it with its five
    real globals. No function body is retyped or altered.

    Args:
        src_dir: project root containing ``tmp/257_pb115_inferred_groups.py``.

    Returns:
        The original ``infer_groups(texts, k)`` callable.

    Examples::

        >>> fn = load_infer_groups(Path('/tmp/ntl/434_famspec/project'))  # doctest: +SKIP
        >>> groups = fn(['alpha beta', 'alpha gamma', 'zeta zeta'], 2)  # doctest: +SKIP
        >>> sum(len(g) for g in groups)  # doctest: +SKIP
        3
    """
    path = src_dir / "tmp" / "257_pb115_inferred_groups.py"
    if not path.is_file():
        raise RuntimeError(f"tmp/257 not found under {src_dir}")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    node = next(
        (
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "infer_groups"
        ),
        None,
    )
    if node is None:
        raise RuntimeError("infer_groups definition not found in tmp/257")
    module = ast.Module(body=[node], type_ignores=[])
    ns: dict[str, Any] = {
        "np": np,
        "TfidfVectorizer": TfidfVectorizer,
        "hstack": hstack,
        "normalize": normalize,
        "AgglomerativeClustering": AgglomerativeClustering,
    }
    exec(compile(module, str(path), "exec"), ns)  # noqa: S102 - trusted local source
    fn = ns["infer_groups"]
    if not callable(fn):
        raise RuntimeError("AST-extracted infer_groups is not callable")
    return fn


def family_groups(classes: list[str]) -> dict[str, list[int]]:
    """Verbatim ``tmp/307::_family_groups``: family name -> class indices.

    Prefix order is claude/gemini/glm/gpt/other; the residual (kimi, qwen)
    falls into ``other``. No singleton family exists in the canonical order.

    Args:
        classes: canonical 18-class order.

    Returns:
        Dict ``{'claude': [...], 'gemini': [...], 'glm': [...], 'gpt': [...],
        'other': [...]}`` of class indices.

    Examples::

        >>> f = family_groups(['claude-a', 'gemini-a', 'glm-a', 'gpt-a', 'kimi-a'])
        >>> f['other']
        [4]
        >>> family_groups(['claude-a', 'gemini-a', 'glm-a', 'gpt-a', 'qwen-a'])['gpt']
        [3]
    """
    families: dict[str, list[int]] = {f: [] for f in FAMILIES}
    for i, name in enumerate(classes):
        family = next((f for f in families if name.startswith(f)), "other")
        families[family].append(i)
    if any(len(v) == 0 for v in families.values()):
        raise RuntimeError("empty family in the pre-declared grouping")
    return families


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def normalize_text(text: str) -> str:
    """Verbatim exp412/413 normalized-text key.

    Args:
        text: raw passage string.

    Returns:
        Lowercase, non-alphanumeric runs collapsed to one space, stripped.

    Examples::

        >>> normalize_text('Hello,  WORLD!')
        'hello world'
        >>> normalize_text('  A—B  ')
        'a b'
    """
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def load_all(data_dir: Path, classes: list[str]) -> dict[str, Any]:
    """Load official train/folds, novel pool and its REAL prompt groups.

    The prompt-group map (built by tmp/413) is aligned by normalized text, not
    by file order, so the join is robust. Every novel row must map 1:1.

    Args:
        data_dir: staged data directory.
        classes: canonical class order (from canonical_gate).

    Returns:
        Dict with official texts/labels/folds/prompt keys and novel-pool
        texts/labels/real prompt-group keys.

    Examples::

        >>> d = load_all(Path('/tmp/ntl/434_famspec/data'), classes)  # doctest: +SKIP
        >>> len(d['y'])  # doctest: +SKIP
        2699
        >>> len(d['pool_groups']) == len(d['pool_text'])  # doctest: +SKIP
        True
    """
    train = pd.read_csv(data_dir / "train.csv")
    folds = np.load(data_dir / "folds.npy")
    n = len(train)
    if set(train["model"].unique()) - set(classes):
        raise RuntimeError("unknown official labels")
    if "prompt_id" not in train.columns:
        raise RuntimeError("train.csv has no prompt_id for real train groups")
    if folds.shape != (n,) or set(np.unique(folds)) != {0, 1, 2, 3, 4}:
        raise RuntimeError(f"bad folds {folds.shape} {np.unique(folds)}")
    y = np.array([classes.index(m) for m in train["model"]], dtype=int)
    off_text = train["text"].fillna("").astype(str).tolist()
    off_groups = train["prompt_id"].astype(str).tolist()
    off_keys = {normalize_text(t) for t in off_text}

    pool = pd.read_parquet(data_dir / "novel_pool.parquet", columns=["text", "model"])
    pmap = pd.read_parquet(
        data_dir / "novelpool_qwen3emb_prompt_map.parquet",
        columns=["normalized_text", "prompt_group"],
    )
    lookup = dict(
        zip(pmap["normalized_text"].astype(str), pmap["prompt_group"].astype(str), strict=True)
    )
    if len(lookup) != len(pmap):
        raise RuntimeError("prompt map has duplicate normalized_text keys")
    pool_text: list[str] = []
    pool_y: list[int] = []
    pool_groups: list[str] = []
    dropped = 0
    for text, model in zip(pool["text"].astype(str), pool["model"], strict=True):
        if model not in classes:
            raise RuntimeError(f"unknown novel-pool label {model}")
        key = normalize_text(text)
        if not key or key in off_keys:
            dropped += 1
            continue
        off_keys.add(key)
        if key not in lookup:
            raise RuntimeError(f"novel row has no prompt-group map entry: {key[:80]}")
        pool_text.append(text)
        pool_y.append(classes.index(model))
        pool_groups.append(lookup[key])
    if not pool_text:
        raise RuntimeError("empty novel pool")
    return {
        "off_text": off_text,
        "off_groups": off_groups,
        "y": y,
        "folds": folds,
        "N": n,
        "pool_text": pool_text,
        "pool_y": np.array(pool_y, dtype=int),
        "pool_groups": pool_groups,
        "pool_raw_rows": int(len(pool)),
        "pool_dropped_overlap": int(dropped),
        "pool_nan_group_rows": int(sum(g == NAN_PROMPT_KEY for g in pool_groups)),
        "pool_n_unique_groups": int(len(set(pool_groups))),
    }


# --------------------------------------------------------------------------- #
# verbatim tmp/307 famspec head
# --------------------------------------------------------------------------- #
def famspec_fit_predict(
    Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, classes: list[str]
) -> np.ndarray:
    """Fit the VERBATIM tmp/307 famspec head and return 18-way probabilities.

    Five independent within-family multiclass LogisticRegressions receive
    equal 1/5 family mass; StandardScaler is fitted on the arm's own Xtr.
    No hyperparameter differs from tmp/307.

    Args:
        Xtr: ``(n_fit, d)`` arm-specific fit features.
        ytr: integer 18-way labels in canonical order for the fit rows.
        Xte: ``(n_held, d)`` held-out features.
        classes: canonical class order.

    Returns:
        ``(n_held, 18)`` float probabilities summing to 1 per row.

    Examples::

        >>> classes = ['claude-a', 'claude-b', 'gpt-a', 'gpt-b',
        ...            'gemini-a', 'gemini-b', 'glm-a', 'glm-b',
        ...            'kimi-a', 'qwen-a']  # doctest: +SKIP
        >>> p = famspec_fit_predict(np.random.rand(40, 4), np.arange(40) % 10,
        ...                         np.random.rand(5, 4), classes)  # doctest: +SKIP
        >>> p.shape  # doctest: +SKIP
        (5, 10)
    """
    if len(classes) != 18:
        raise RuntimeError("famspec head requires the 18 canonical classes")
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    proba = np.zeros((len(Xte), len(classes)), dtype=float)
    families = family_groups(classes)
    for _fam, cols in families.items():
        mask = np.isin(ytr, cols)
        if len(cols) == 1:
            proba[:, cols[0]] = 1.0 / len(families)
            continue
        local = np.array([cols.index(v) for v in ytr[mask]])
        within = (
            LogisticRegression(
                C=0.05, class_weight="balanced", max_iter=2000, random_state=42
            )
            .fit(Xtr_s[mask], local)
            .predict_proba(Xte_s)
        )
        proba[:, cols] = within / len(families)
    if not np.isfinite(proba).all() or not np.allclose(proba.sum(1), 1.0, atol=1e-4):
        raise RuntimeError("famspec head produced invalid probabilities")
    return proba


# --------------------------------------------------------------------------- #
# core fold worker
# --------------------------------------------------------------------------- #
def fit_fold(
    f: int,
    d: dict[str, Any],
    arms: tuple[str, ...],
    infer_groups: Callable[[list[str], int], list[np.ndarray]],
    classes: list[str],
    svd_dim: int,
    max_features: int,
    k_groups: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Fit both pre-declared arms on fold f and return held-out OOF rows.

    TF-IDF/SVD and the real-key group assignments are computed ONCE per fold
    and shared across arms, so the only difference is the centering transform.

    Args:
        f: held-out utkarsh fold index (0..4).
        d: loaded data dict from :func:`load_all`.
        arms: subset of ``ARMS``.
        infer_groups: verbatim tmp/257 grouper.
        classes: canonical class order.
        svd_dim: SVD components.
        max_features: per-view TF-IDF cap.
        k_groups: label-free inference group count.

    Returns:
        ``(rows_per_arm, meta_per_arm)``; ``rows_per_arm[a]`` is a
        ``(n_held, 18)`` matrix of log-probabilities.

    Examples::

        >>> rows, meta = fit_fold(0, d, ('centered',), infer_groups,
        ...                       classes, 256, 50000, 100)  # doctest: +SKIP
        >>> rows['centered'].shape[1]  # doctest: +SKIP
        18
    """
    y, folds, off_text, off_groups = d["y"], d["folds"], d["off_text"], d["off_groups"]
    te = np.where(folds == f)[0]
    tr = np.where(folds != f)[0]
    train_text = [off_text[i] for i in tr] + d["pool_text"]
    train_y = np.concatenate([y[tr], d["pool_y"]])
    # REAL label-free group keys: official prompt_id + novel prompt_canon/prompt_id.
    train_keys = [off_groups[i] for i in tr] + d["pool_groups"]
    held_text = [off_text[i] for i in te]

    word = TfidfVectorizer(
        ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=max_features
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True,
        min_df=2,
        max_features=max_features,
    )
    X = hstack(
        [word.fit_transform(train_text), char.fit_transform(train_text)],
        format="csr",
        dtype=np.float32,
    )
    Xe = hstack(
        [word.transform(held_text), char.transform(held_text)],
        format="csr",
        dtype=np.float32,
    )
    svd = TruncatedSVD(n_components=svd_dim, n_iter=5, random_state=42)
    Xtr = svd.fit_transform(X).astype(np.float32)
    Xte = svd.transform(Xe).astype(np.float32)

    # REAL prompt groups on the fit side (label-free); disjoint partitions.
    key_arr = np.asarray(train_keys, dtype=object)
    tgroups = [np.where(key_arr == key)[0] for key in dict.fromkeys(train_keys)]
    # Held-out groups come from TEXT ALONE via the verbatim tmp/257 grouper.
    hgroups = [g for g in infer_groups(held_text, k_groups) if len(g) >= 2]

    out_rows: dict[str, np.ndarray] = {}
    out_meta: dict[str, Any] = {}
    for arm in arms:
        a_tr, a_te = Xtr.copy(), Xte.copy()
        if arm == "centered":
            for g in tgroups:
                if len(g) >= 2:
                    a_tr[g] -= Xtr[g].mean(0, keepdims=True)  # mean from ORIGINAL
            for g in hgroups:
                a_te[g] -= Xte[g].mean(0, keepdims=True)
        proba = famspec_fit_predict(a_tr, train_y, a_te, classes)
        logits = np.log(np.clip(proba, 1e-12, 1.0))
        out_rows[arm] = logits
        out_meta[arm] = {
            "n_held": int(len(te)),
            "n_fit": int(len(train_text)),
            "n_official_fit": int(len(tr)),
            "n_novel_pool": int(len(d["pool_text"])),
            "n_features_raw": int(X.shape[1]),
            "svd_dim": int(svd_dim),
            "train_group_count": int(len(tgroups)),
            "train_group_sizes_min": int(min(len(g) for g in tgroups)),
            "train_group_sizes_max": int(max(len(g) for g in tgroups)),
            "train_nan_group_rows": int(
                sum(len(g) for g in tgroups if key_arr[g[0]] == NAN_PROMPT_KEY)
            ),
            "infer_group_count": int(len(hgroups)),
            "infer_group_sizes_min": int(min((len(g) for g in hgroups), default=0)),
            "infer_group_sizes_max": int(max((len(g) for g in hgroups), default=0)),
            "argmax_accuracy": float((logits.argmax(1) == y[te]).mean()),
            "centered": bool(arm == "centered"),
        }
        del a_tr, a_te, proba, logits
    del X, Xe, Xtr, Xte, svd
    return out_rows, out_meta


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    """CLI driver: resume per-fold checkpoints and write both OOF matrices.

    Args:
        argv: optional CLI args (see module docstring).

    Returns:
        0 on success, 2 on a data/alignment error, 3 if local compute is not
        explicitly allowed.

    Examples::

        >>> main([])  # doctest: +SKIP
        0
        >>> main(['--arms', 'centered'])  # doctest: +SKIP
        0
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=Path("/tmp/ntl/434_famspec/data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/ntl/434_famspec/out"))
    ap.add_argument("--src-dir", type=Path, default=Path("/tmp/ntl/434_famspec/project"))
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--svd-dim", type=int, default=256)
    ap.add_argument("--max-features", type=int, default=50000)
    ap.add_argument("--k-groups", type=int, default=100)
    ap.add_argument("--allow-local", action="store_true")
    args = ap.parse_args(argv)
    if not args.allow_local and not str(args.out_dir).startswith("/tmp/ntl/"):
        print(
            "ERROR: heavy fit must run on an xssh host under /tmp/ntl/ "
            "(--allow-local only for smoke tests)",
            file=sys.stderr,
        )
        return 3

    t0 = time.time()
    try:
        classes = import_canonical(args.src_dir)
        infer_groups = load_infer_groups(args.src_dir)
        d = load_all(args.data_dir, classes)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    args.out_dir.mkdir(parents=True, exist_ok=True)
    arms = tuple(args.arms)
    print(
        f"loaded official={d['N']} pool={len(d['pool_text'])} "
        f"pool_unique_real_groups={d['pool_n_unique_groups']} "
        f"pq:nan_rows={d['pool_nan_group_rows']} "
        f"dropped_overlap={d['pool_dropped_overlap']} classes={len(classes)}",
        flush=True,
    )

    oofs: dict[str, np.ndarray] = {}
    fold_meta: dict[str, dict[str, Any]] = {}
    for arm in arms:
        partial = args.out_dir / f"434_{arm}_oof.partial.npy"
        oofs[arm] = (
            np.load(partial)
            if partial.exists()
            else np.full((d["N"], len(classes)), np.nan, dtype=np.float64)
        )
        if oofs[arm].shape != (d["N"], len(classes)):
            raise RuntimeError(f"{arm}: bad checkpoint shape {oofs[arm].shape}")

    for f in range(5):
        if all(np.isfinite(oofs[a][np.where(d["folds"] == f)[0]]).all() for a in arms):
            print(f"fold{f} CACHED (all arms)", flush=True)
            continue
        rows, meta = fit_fold(
            f,
            d,
            arms,
            infer_groups,
            classes,
            args.svd_dim,
            args.max_features,
            args.k_groups,
        )
        for arm in arms:
            te = np.where(d["folds"] == f)[0]
            oofs[arm][te] = rows[arm]
            atomic_npy(
                args.out_dir / f"434_{arm}_oof.partial.npy",
                oofs[arm],
                require_finite=False,
            )
        fold_meta[str(f)] = meta
        print(
            f"fold{f} "
            + " | ".join(
                f"{a} n={meta[a]['n_held']} tgroups={meta[a]['train_group_count']} "
                f"tmax={meta[a]['train_group_sizes_max']} "
                f"hgroups={meta[a]['infer_group_count']} "
                f"acc={meta[a]['argmax_accuracy']:.6f}"
                for a in arms
            )
            + f" elapsed={time.time() - t0:.1f}s",
            flush=True,
        )
        del rows

    run_meta: dict[str, Any] = {
        "experiment": "434_famspec_novelpool",
        "hypothesis": (
            "the famspec mechanism (5 family-specialist LR heads, equal 1/5 "
            "prior, on label-free group-centered features) recreated on the "
            "103369-row verified novel pool restores orthogonality + F3 gain"
        ),
        "pre_declared": True,
        "no_eval_tuning": True,
        "recipe": {
            "fit_rows": "official folds!=f + all 103369 novel-pool rows",
            "tfidf": "word(1,2)+char_wb(3,5), sublinear_tf, min_df=2, max_features_per_view=50000",
            "svd": "TruncatedSVD(256, n_iter=5, seed=42), label-free, fit on fit rows only",
            "train_grouping": "REAL keys: official prompt_id + novel prompt_group (prompt_canon/newauth prompt_id)",
            "infer_grouping": "verbatim tmp/257::infer_groups(held_text,100) on held-out TEXT ALONE",
            "head": "verbatim tmp/307 famspec: StandardScaler + 5 within-family LR(C=0.05,balanced,2000,seed42), within/5 per family",
            "output": "log(clipped probability) in canonical CLASSES order",
            "k_groups": args.k_groups,
            "svd_dim": args.svd_dim,
            "max_features_per_view": args.max_features,
            "arms": list(arms),
        },
        "caveats": [
            "22584 nlm_pool_v5 rows carry literal prompt key 'pq:nan' -> one large real-key group; kept verbatim, never re-grouped after seeing a score",
            "famspec argmax accuracy is intrinsically low because of the equal 1/5 family prior; gate uses k=2 cross-fitted BA, not argmax",
            "no test data, no outer0 use, no weight/hyperparameter tuning",
        ],
        "reference_famspec_center_k100": {
            "outer0": 0.12430426716141002,
            "corr": 0.0986961840100773,
            "gate": 0.7541106081900353,
            "gain": 0.010456055396695807,
        },
        "canonical_classes": classes,
        "family_groups": family_groups(classes),
        "pool_raw_rows": d["pool_raw_rows"],
        "pool_rows_used": len(d["pool_text"]),
        "pool_dropped_overlap": d["pool_dropped_overlap"],
        "pool_n_unique_groups": d["pool_n_unique_groups"],
        "pool_nan_group_rows": d["pool_nan_group_rows"],
        "folds": fold_meta,
        "elapsed_s": round(time.time() - t0, 1),
    }
    for arm in arms:
        if not np.isfinite(oofs[arm]).all():
            raise RuntimeError(f"{arm}: non-finite OOF cells")
        atomic_npy(args.out_dir / f"434_{arm}_oof.npy", oofs[arm])
        atomic_json(
            args.out_dir / f"434_{arm}_train_meta.json",
            {"arm": arm, "centered": arm == "centered", "run_meta": run_meta},
        )
    atomic_json(args.out_dir / "434_run_meta.json", run_meta)
    print(f"DONE arms={arms} -> {args.out_dir} elapsed={time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    raise SystemExit(main())
