#!/usr/bin/env python3
"""PRE-DECLARED test: does label-free group-centering make the novel-pool TF-IDF signal orthogonal?

MOTIVATION
----------
The only recent signal with near-zero correlation to the 12-signal base stack
(``canonical_gate`` F2 = 0.0987) and a real gate gain (+0.010456) is
``famspec_center_k100``. Its distinguishing mechanism is LABEL-FREE GROUP
CENTERING: subtract the mean feature vector of each text-inferred prompt group
before applying a fitted head (recipe ``tmp/383_famspec_centered.py``, groups
from ``tmp/257_pb115_inferred_groups.py::infer_groups``, k=100). Every novel-pool
signal so far (tmp/410 TF-IDF corr 0.56-0.66, tmp/419 family prior corr
0.49-0.76) used RAW, uncentered features. This experiment applies the exact same
label-free transform to the verified novel pool (``novel_pool.parquet``, 103,369
rows) and asks whether the centered signal becomes orthogonal (F2 < 0.88) and
guard-passing (F1 < 0.75, F3 > +0.005). An UNCENTERED control shares every
other component so the centering delta is strictly attributable.

PRE-DECLARED RECIPE (no evaluation tuning, no outer0 use, no test data)
-----------------------------------------------------------------------
For each prompt-disjoint utkarsh fold f in 0..4:

  1. TRAIN ROWS (pre-declared): all 2699 official rows EXCEPT fold f
     (``folds != f``) PLUS all 103,369 novel-pool rows. The pool was verified
     decontaminated vs official train (``novelpool_build_meta.json``:
     excluded_official_train_md5 = 0); we additionally drop any normalized
     exact match (expected 0).
  2. Fit TF-IDF word(1,2) + char_wb(3,5), sublinear_tf, min_df=2,
     max_features=50000 per view, on TRAIN-ONLY text; hstack to sparse CSR.
  3. Fit TruncatedSVD(n_components=256, n_iter=5, random_state=42) on the
     sparse TRAIN matrix (label-free dimensionality reduction that makes dense
     group-centering tractable: 105k x 256 instead of 105k x 100k). Transform
     train -> Xtr (256-d float32) and held-out official fold -> Xte.
  4. CENTERED ARM -- training groups: scalable label-free text clustering with
     MiniBatchKMeans(n_clusters=100, random_state=42, n_init=3); the novel pool
     has no prompt-key column (only text/model/source), so 100 text-inferred
     groups is the k=100 analogue of famspec's prompt groups. Subtract each
     group's feature mean from its own rows (label-free statistic). Fit
     LinearSVC(C=0.5, class_weight='balanced', random_state=42, max_iter=3000).
     INFERENCE: infer k=100 groups on the held-out fold TEXT ALONE via the
     verbatim ``tmp/257::infer_groups`` (TF-IDF word+char, cosine,
     average-linkage; its source is AST-extracted at runtime so lightgbm is not
     required), subtract each group's mean from Xte, apply the head.
  5. UNCENTERED CONTROL -- identical TF-IDF/SVD/data/head, NO centering at
     train or inference.
  6. OOF[te] = log_softmax(decision_function(Xte)) in canonical CLASSES order
     (imported from ``scripts/canonical_gate.CLASSES``, never retyped). Both
     arms are checkpointed per fold with temp-file + os.replace.

CAVEAT (documented, not tuned): training groups contain ~1055 rows while
inference groups (100 clusters on a ~540-row fold) contain ~5 rows. This
granularity mismatch is an intrinsic consequence of applying one k=100 to a
103k-row pool and to a 540-row fold; it is pre-declared and NOT adjusted after
seeing any score.

ARGS
----
  --data-dir   staged data dir with novel_pool.parquet, train.csv, folds.npy
               (default /tmp/ntl/ntl421/data)
  --out-dir    atomic OOF npy + meta json destination (default /tmp/ntl/ntl421/out)
  --src-dir    project root holding scripts/ and tmp/ for canonical imports
               (default /tmp/ntl/ntl421/project)
  --arms       subset of {centered, uncentered} (default both)
  --svd-dim    SVD components (pre-declared 256)
  --max-features  per-view TF-IDF vocabulary cap (pre-declared 50000)
  --k-groups   label-free group count at train and inference (pre-declared 100)

RETURN
------
Writes ``<arm>_oof.npy`` (2699,18) and ``<arm>_train_meta.json`` per arm to
``--out-dir``, plus a joint ``run_meta.json``; prints per-fold held-out argmax
accuracy. Exit 0 on success, 2 on a data/alignment error.

EXAMPLES
--------
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \\
      /tmp/ntl/venv/bin/python tmp/421_novel_center_k100_oof.py \\
      --data-dir /tmp/ntl/ntl421/data --out-dir /tmp/ntl/ntl421/out \\
      --src-dir /tmp/ntl/ntl421/project

    /tmp/ntl/venv/bin/python tmp/421_novel_center_k100_oof.py \\
      --arms centered --svd-dim 256 --k-groups 100
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy.special import log_softmax
from sklearn.cluster import AgglomerativeClustering, MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.preprocessing import normalize

ARMS = ("centered", "uncentered")


# --------------------------------------------------------------------------- #
# atomic helpers
# --------------------------------------------------------------------------- #
def atomic_npy(dest: Path, arr: np.ndarray) -> None:
    """Atomically persist a numpy array (temp file + os.replace).

    Examples::

        >>> atomic_npy(Path('/tmp/x.npy'), np.zeros((2, 2)))  # doctest: +SKIP
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".npy.tmp")
    with temp.open("wb") as fh:
        np.save(fh, arr)
    temp.replace(dest)


def atomic_json(dest: Path, obj: dict[str, Any]) -> None:
    """Atomically persist a JSON object (temp file + os.replace).

    Examples::

        >>> atomic_json(Path('/tmp/x.json'), {'a': 1})  # doctest: +SKIP
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".json.tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    temp.replace(dest)


# --------------------------------------------------------------------------- #
# canonical imports (never retype class order / group recipe)
# --------------------------------------------------------------------------- #
def import_canonical(src_dir: Path) -> list[str]:
    """Import CLASSES from ``scripts/canonical_gate.py`` under ``src_dir``.

    Args:
        src_dir: project root that contains ``scripts/canonical_gate.py``.

    Returns:
        The canonical 18-class list (exact object from the canonical module).

    Examples::

        >>> classes = import_canonical(Path('/tmp/ntl/ntl421/project'))  # doctest: +SKIP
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
    ``infer_groups`` function definition from that exact file and exec it with
    its four real globals. No function body is retyped or altered.

    Args:
        src_dir: project root containing ``tmp/257_pb115_inferred_groups.py``.

    Returns:
        The original ``infer_groups(texts, k)`` callable.

    Examples::

        >>> fn = load_infer_groups(Path('/tmp/ntl/ntl421/project'))  # doctest: +SKIP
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


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def norm_key(text: str) -> str:
    """Whitespace-normalized exact-match key used for decontamination.

    Examples::

        >>> norm_key('  a   b ')
        'a b'
    """
    return " ".join(str(text).split()).strip()


def load_all(data_dir: Path, classes: list[str]) -> dict[str, Any]:
    """Load official train/folds and the verified novel pool.

    Args:
        data_dir: staged data directory.
        classes: canonical class order (from canonical_gate).

    Returns:
        Dict with official texts/labels/folds and novel-pool texts/labels,
        including the count of normalized-exact overlaps dropped (expected 0).

    Examples::

        >>> d = load_all(Path('/tmp/ntl/ntl421/data'), classes)  # doctest: +SKIP
        >>> len(d['y'])  # doctest: +SKIP
        2699
    """
    train = pd.read_csv(data_dir / "train.csv")
    folds = np.load(data_dir / "folds.npy")
    n = len(train)
    if set(train["model"].unique()) - set(classes):
        raise RuntimeError("unknown official labels")
    if folds.shape != (n,) or set(np.unique(folds)) != {0, 1, 2, 3, 4}:
        raise RuntimeError(f"bad folds {folds.shape} {np.unique(folds)}")
    y = np.array([classes.index(m) for m in train["model"]], dtype=int)
    off_text = train["text"].fillna("").astype(str).tolist()
    off_keys = {norm_key(t) for t in off_text}

    pool = pd.read_parquet(data_dir / "novel_pool.parquet", columns=["text", "model"])
    pool_text: list[str] = []
    pool_y: list[int] = []
    dropped = 0
    for text, model in zip(pool["text"].astype(str), pool["model"], strict=True):
        if model not in classes:
            raise RuntimeError(f"unknown novel-pool label {model}")
        key = norm_key(text)
        if not key or key in off_keys:
            dropped += 1
            continue
        off_keys.add(key)
        pool_text.append(text)
        pool_y.append(classes.index(model))
    if not pool_text:
        raise RuntimeError("empty novel pool")
    return {
        "off_text": off_text,
        "y": y,
        "folds": folds,
        "N": n,
        "pool_text": pool_text,
        "pool_y": np.array(pool_y, dtype=int),
        "pool_raw_rows": int(len(pool)),
        "pool_dropped_overlap": int(dropped),
    }


# --------------------------------------------------------------------------- #
# core fold worker
# --------------------------------------------------------------------------- #
def fit_fold(
    f: int,
    d: dict[str, Any],
    arms: tuple[str, ...],
    infer_groups: Callable[[list[str], int], list[np.ndarray]],
    svd_dim: int,
    max_features: int,
    k_groups: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Fit both pre-declared arms on fold f and return held-out OOF rows.

    Args:
        f: held-out utkarsh fold index (0..4).
        d: loaded data dict from :func:`load_all`.
        arms: subset of ``ARMS``.
        infer_groups: verbatim tmp/257 grouper.
        svd_dim: SVD components.
        max_features: per-view TF-IDF cap.
        k_groups: label-free group count.

    Returns:
        ``(rows_per_arm, meta_per_arm)``. ``rows_per_arm[a]`` is a
        ``(n_held, 18)`` log-softmax matrix; meta records counts/accuracy.

    Examples::

        >>> rows, meta = fit_fold(0, d, ('centered',), infer_groups, 256, 50000, 100)  # doctest: +SKIP
        >>> rows['centered'].shape[1]  # doctest: +SKIP
        18
    """
    y, folds, off_text = d["y"], d["folds"], d["off_text"]
    te = np.where(folds == f)[0]
    tr = np.where(folds != f)[0]
    train_text = [off_text[i] for i in tr] + d["pool_text"]
    train_y = np.concatenate([y[tr], d["pool_y"]])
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

    # inference groups come from held-out TEXT ALONE (verbatim tmp/257)
    hgroups = [g for g in infer_groups(held_text, k_groups) if len(g) >= 2]

    # training groups: scalable label-free text clustering on the dense SVD
    km = MiniBatchKMeans(
        n_clusters=k_groups, random_state=42, n_init=3, batch_size=4096
    ).fit(Xtr)
    tgroups = [np.where(km.labels_ == j)[0] for j in range(k_groups)]

    out_rows: dict[str, np.ndarray] = {}
    out_meta: dict[str, Any] = {}
    for arm in arms:
        a_tr, a_te = Xtr.copy(), Xte.copy()
        if arm == "centered":
            for g in tgroups:
                if len(g) >= 2:
                    a_tr[g] -= a_tr[g].mean(0, keepdims=True)
            for g in hgroups:
                a_te[g] -= a_te[g].mean(0, keepdims=True)
        clf = LinearSVC(
            C=0.5, class_weight="balanced", random_state=42, max_iter=3000
        ).fit(a_tr, train_y)
        logits = log_softmax(clf.decision_function(a_te), axis=1)
        out_rows[arm] = logits
        out_meta[arm] = {
            "n_held": int(len(te)),
            "n_train": int(len(train_text)),
            "n_features_raw": int(X.shape[1]),
            "svd_dim": int(svd_dim),
            "train_group_count": int(len(tgroups)),
            "train_group_sizes": [int(len(g)) for g in tgroups],
            "infer_group_count": int(len(hgroups)),
            "infer_group_sizes": [int(len(g)) for g in hgroups],
            "argmax_accuracy": float((logits.argmax(1) == y[te]).mean()),
            "centered": bool(arm == "centered"),
        }
        del a_tr, a_te, clf
    del X, Xe, Xtr, Xte, svd, km
    return out_rows, out_meta


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    """CLI driver: resume per-fold checkpoints and write both OOF matrices.

    Args:
        argv: optional CLI args (see module docstring).

    Returns:
        0 on success, 2 on a data error.

    Examples::

        >>> main([])  # doctest: +SKIP
        0
        >>> main(['--arms', 'centered'])  # doctest: +SKIP
        0
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=Path("/tmp/ntl/ntl421/data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/ntl/ntl421/out"))
    ap.add_argument("--src-dir", type=Path, default=Path("/tmp/ntl/ntl421/project"))
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--svd-dim", type=int, default=256)
    ap.add_argument("--max-features", type=int, default=50000)
    ap.add_argument("--k-groups", type=int, default=100)
    args = ap.parse_args(argv)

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
        f"dropped_overlap={d['pool_dropped_overlap']} classes={len(classes)}",
        flush=True,
    )

    oofs: dict[str, np.ndarray] = {}
    fold_meta: dict[str, dict[str, Any]] = {}
    for arm in arms:
        partial = args.out_dir / f"{arm}_oof.partial.npy"
        oofs[arm] = (
            np.load(partial)
            if partial.exists()
            else np.full((d["N"], len(classes)), np.nan, dtype=np.float32)
        )
        if oofs[arm].shape != (d["N"], len(classes)):
            raise RuntimeError(f"{arm}: bad checkpoint shape {oofs[arm].shape}")

    for f in range(5):
        if all(np.isfinite(oofs[a][np.where(d["folds"] == f)[0]]).all() for a in arms):
            print(f"fold{f} CACHED (all arms)", flush=True)
            continue
        rows, meta = fit_fold(
            f, d, arms, infer_groups, args.svd_dim, args.max_features, args.k_groups
        )
        for arm in arms:
            te = np.where(d["folds"] == f)[0]
            oofs[arm][te] = rows[arm]
            atomic_npy(args.out_dir / f"{arm}_oof.partial.npy", oofs[arm])
        fold_meta[str(f)] = meta
        print(
            f"fold{f} "
            + " | ".join(
                f"{a} n={meta[a]['n_held']} tgroups={meta[a]['train_group_count']} "
                f"hgroups={meta[a]['infer_group_count']} "
                f"acc={meta[a]['argmax_accuracy']:.6f}"
                for a in arms
            )
            + f" elapsed={time.time() - t0:.1f}s",
            flush=True,
        )
        del rows

    run_meta: dict[str, Any] = {
        "experiment": "421_novel_center_k100",
        "hypothesis": "label-free group centering makes novel-pool TF-IDF orthogonal + guard-passing",
        "recipe": {
            "train_rows": "official folds!=f + all 103369 novel-pool rows",
            "tfidf": "word(1,2)+char_wb(3,5), sublinear_tf, min_df=2, max_features_per_view",
            "svd": "TruncatedSVD(n_components, n_iter=5, random_state=42), label-free",
            "train_grouping": "MiniBatchKMeans(n_clusters=k, seed=42) on SVD features (no prompt key available)",
            "infer_grouping": "verbatim tmp/257::infer_groups(text,k) on held-out text alone",
            "head": "LinearSVC(C=0.5, class_weight=balanced, seed=42, max_iter=3000)",
            "output": "log_softmax(decision_function) in canonical CLASSES order",
            "k_groups": args.k_groups,
            "svd_dim": args.svd_dim,
            "max_features_per_view": args.max_features,
            "arms": list(arms),
        },
        "caveat": (
            "training groups ~1055 rows vs inference groups ~5 rows at k=100; "
            "granularity mismatch is pre-declared, never tuned on a score"
        ),
        "canonical_classes": classes,
        "pool_raw_rows": d["pool_raw_rows"],
        "pool_rows_used": len(d["pool_text"]),
        "pool_dropped_overlap": d["pool_dropped_overlap"],
        "folds": fold_meta,
        "elapsed_s": round(time.time() - t0, 1),
    }
    for arm in arms:
        if not np.isfinite(oofs[arm]).all():
            raise RuntimeError(f"{arm}: non-finite OOF cells")
        atomic_npy(args.out_dir / f"{arm}_oof.npy", oofs[arm])
        atomic_json(
            args.out_dir / f"{arm}_train_meta.json",
            {
                "arm": arm,
                "centered": arm == "centered",
                "oof_shape": list(oofs[arm].shape),
                "run_meta": run_meta,
            },
        )
    atomic_json(args.out_dir / "run_meta.json", run_meta)
    print(f"DONE arms={arms} -> {args.out_dir} elapsed={time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    raise SystemExit(main())
