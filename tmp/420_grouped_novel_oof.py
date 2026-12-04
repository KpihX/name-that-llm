#!/usr/bin/env python3
"""Fold-held, deployment-matched PROMPT-GROUPED sampling OOF on the novel pool.

PURPOSE
-------
Every earlier fold-held model was trained either on the fully factorial 18-model
per-prompt official train or on a FLAT (class-capped / row-shuffled) public pool.
The hidden test is different: it contains only 1-3 passages per *unseen* prompt.
This script tests the genuinely new hypothesis that a classifier trained on
batches which MIRROR that regime -- k=2 (and k=3) passages drawn per real novel
prompt group, no replacement -- produces a stronger and/or more orthogonal
signal than a FLAT sampler of identical row count.

Four arms are PRE-DECLARED (no tuning on any evaluation fold, no outer0 use, no
test data, no label from a held-out official fold ever enters a fit):

    grouped_k2 : official-fit rows + k=2 sampled passages from each eligible
                 novel prompt group (seed = SEED_BASE + fold).
    flat_k2    : official-fit rows + EXACTLY the same number of novel rows drawn
                 uniformly at random from the same eligible universe (same seed).
    grouped_k3 : same as grouped_k2 with k=3.
    flat_k3    : row-count-matched flat control for grouped_k3.

The eligible universe is the subset of the 103,369-row novel pool whose prompt
group is real (not the sentinel ``pq:nan`` used by the source that has no
prompt id) and has at least 2 passages. For each utkarsh prompt-disjoint fold
f in 0..4 a TF-IDF word(1,2) + char_wb(3,5) representation and a LinearSVC
(C=0.5, class_weight='balanced') are fitted strictly on rows OUTSIDE fold f,
then used to score the 539/540 held-out official rows. Output is a (2699, 18)
OOF matrix in canonical CLASSES order (imported, never retyped), with
log-softmax decision values, directly consumable by
``scripts/canonical_gate.py:guarded_accept``.

Heavy work runs on ONE idle xssh host (mouette) under /tmp/ntl/ only; the local
workstation is orchestration-only. Each fold is atomically checkpointed
(temp file + os.replace) so a crash/reboot resumes without recomputing.

ARGS
----
    --data-dir      dir with train.csv, folds.npy, canonical_gate.py (imported
                    for CLASSES). Default /tmp/ntl/ntl420/data
    --novel         novel_pool.parquet (103,369 rows). Default sibling of data.
    --prompt-map    aligned normalized_text/prompt_group parquet (built by 413).
    --out-dir       destination for atomic OOF npy + meta json.
    --arms          subset of ARMS (default all four).
    --max-features  cap per TF-IDF view (default 100000, matches tmp/410).
    --seed-base     grouped/flat sampling seed base (default 4200).
    --fold          optional single fold to run (others left NaN); used for
                    parallel dispatch, then --assemble combines fold files.
    --assemble      if set, only assemble existing per-arm partial OOF files.
    --verify-only   load and validate alignment/eligibility, no fitting.

RETURN
------
Writes ``<arm>_oof.npy`` (2699,18) and ``<arm>_meta.json`` per arm to --out-dir;
prints per-fold held-out accuracy and sampled row counts. Exit 0 on success,
2 on a data/alignment error.

EXAMPLES
--------
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \\
      /tmp/ntl/venv_512/bin/python -u tmp/420_grouped_novel_oof.py \\
      --data-dir /tmp/ntl/ntl420/data --out-dir /tmp/ntl/ntl420/out

    /tmp/ntl/venv_512/bin/python -u tmp/420_grouped_novel_oof.py \\
      --arms grouped_k2 flat_k2 --fold 0 --max-features 100000

    /tmp/ntl/venv_512/bin/python -u tmp/420_grouped_novel_oof.py \\
      --assemble --out-dir /tmp/ntl/ntl420/out
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy.special import log_softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

ARMS = ("grouped_k2", "flat_k2", "grouped_k3", "flat_k3")
GROUPED_ARMS = {"grouped_k2": 2, "grouped_k3": 3}
FLAT_MATCH = {"flat_k2": "grouped_k2", "flat_k3": "grouped_k3"}
NAN_PROMPT = "pq:nan"


# --------------------------------------------------------------------------- #
# Atomic I/O                                                                   #
# --------------------------------------------------------------------------- #
def atomic_npy(dest: Path, arr: np.ndarray) -> None:
    """Atomically persist a numpy array (temp file + os.replace).

    Args:
        dest: destination ``.npy`` path (parent created if absent).
        arr: array to save.

    Returns:
        None.

    Examples::

        >>> atomic_npy(Path('/tmp/x.npy'), np.zeros((2, 3)))  # doctest: +SKIP
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".npy.tmp")
    with tmp.open("wb") as fh:
        np.save(fh, arr)
    tmp.replace(dest)


def atomic_json(dest: Path, obj: dict[str, Any]) -> None:
    """Atomically persist a JSON object (temp file + os.replace).

    Args:
        dest: destination ``.json`` path.
        obj: JSON-serializable dict.

    Returns:
        None.

    Examples::

        >>> atomic_json(Path('/tmp/x.json'), {'a': 1})  # doctest: +SKIP
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)


def norm_key(text: str) -> str:
    """Lowercase alphanumeric normalization used by the 413 prompt map.

    Args:
        text: raw passage.

    Returns:
        Normalized key.

    Examples::

        >>> norm_key('A—B  C')
        'a b c'
    """
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


# --------------------------------------------------------------------------- #
# Input loading / eligibility                                                  #
# --------------------------------------------------------------------------- #
def load_inputs(data_dir: Path, novel_path: Path, map_path: Path):
    """Load official train/folds, novel pool and aligned prompt groups.

    The canonical 18-class order is imported from ``canonical_gate.py`` (staged
    in ``data_dir``), never retyped. The 413 prompt map is verified to align
    positionally with the novel parquet via normalized text before it is used.

    Args:
        data_dir: holds train.csv, folds.npy, canonical_gate.py.
        novel_path: novel_pool.parquet (text/model/source).
        map_path: normalized_text/prompt_group/source parquet from tmp/413.

    Returns:
        Dict with official texts/labels/folds/ids, novel texts/labels, prompt
        group array, eligibility mask and the canonical class list.

    Examples::

        >>> d = load_inputs(Path('/tmp/ntl/ntl420/data'),
        ...                 Path('/tmp/ntl/ntl420/data/novel_pool.parquet'),
        ...                 Path('/tmp/ntl/ntl420/data/prompt_map.parquet'))  # doctest: +SKIP
        >>> d['N']  # doctest: +SKIP
        2699
    """
    sys.path.insert(0, str(data_dir))
    try:
        from canonical_gate import CLASSES  # noqa: E402  (canonical, imported)
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("canonical_gate.py must be staged in data_dir") from exc
    k = len(CLASSES)

    train = pd.read_csv(data_dir / "train.csv")
    unknown = set(train["model"].unique()) - set(CLASSES)
    if unknown:
        raise RuntimeError(f"unknown official labels: {unknown}")
    folds = np.load(data_dir / "folds.npy")
    n = len(train)
    if folds.shape != (n,) or set(np.unique(folds)) != {0, 1, 2, 3, 4}:
        raise RuntimeError(f"bad folds {folds.shape} {np.unique(folds)}")
    y = np.array([CLASSES.index(m) for m in train["model"]], dtype=int)
    off_text = train["text"].astype(str).tolist()

    novel = pd.read_parquet(novel_path, columns=["text", "model"])
    pmap = pd.read_parquet(map_path, columns=["normalized_text", "prompt_group"])
    if len(novel) != len(pmap):
        raise RuntimeError(f"novel/map length mismatch {len(novel)} != {len(pmap)}")
    nt = [norm_key(t) for t in novel["text"]]
    mt = pmap["normalized_text"].tolist()
    bad = sum(1 for a, b in zip(nt, mt) if a != b)
    if bad:
        raise RuntimeError(f"novel/map positional misalignment: {bad}/{len(nt)} rows")
    novel_y = np.array([CLASSES.index(m) for m in novel["model"]], dtype=int)
    pg = pmap["prompt_group"].astype(str).values

    sizes = pd.Series(pg).value_counts()
    valid_pg = set(sizes[(sizes >= 2) & (sizes.index != NAN_PROMPT)].index)
    eligible = np.array([p in valid_pg for p in pg], dtype=bool)
    return {
        "CLASSES": CLASSES,
        "K": k,
        "N": n,
        "off_text": off_text,
        "y": y,
        "folds": folds,
        "novel_text": novel["text"].astype(str).tolist(),
        "novel_y": novel_y,
        "prompt_group": pg,
        "eligible": eligible,
        "groups": {p: np.where(pg == p)[0] for p in valid_pg},
        "n_novel": len(novel),
        "n_eligible": int(eligible.sum()),
        "n_groups": len(valid_pg),
        "size_hist": {
            str(s): int((sizes == s).sum())
            for s in sorted(sizes[(sizes >= 2) & (sizes.index != NAN_PROMPT)].unique())
        },
    }


def sample_arm(arm: str, d: dict[str, Any], fold: int, seed_base: int):
    """Return the sampled novel row indices for one arm and one fold.

    ``grouped_k*`` draws min(k, size) passages without replacement from each
    eligible prompt group. ``flat_k*`` draws the SAME number of rows uniformly
    from the eligible universe. Both use seed = seed_base + fold so the two
    arms are paired and the grouped-vs-flat delta is attributable to structure.

    Args:
        arm: one of ARMS.
        d: loaded data dict from :func:`load_inputs`.
        fold: utkarsh fold index (fixes the seed).
        seed_base: base sampling seed.

    Returns:
        (selected_indices, target_count) where target_count is the number of
        novel rows added to the official fit set.

    Examples::

        >>> idx, n = sample_arm('grouped_k2', d, 0, 4200)  # doctest: +SKIP
        >>> n == 2 * d['n_groups'] - d['size_hist'].get('2', 0)  # doctest: +SKIP
        True
    """
    rng = np.random.default_rng(seed_base + fold)
    if arm in GROUPED_ARMS:
        k = GROUPED_ARMS[arm]
        sel: list[int] = []
        for idx in d["groups"].values():
            sel.extend(rng.choice(idx, size=min(k, len(idx)), replace=False).tolist())
        sel_arr = np.array(sel, dtype=int)
    elif arm in FLAT_MATCH:
        target = sample_arm(FLAT_MATCH[arm], d, fold, seed_base)[1]
        pool = np.where(d["eligible"])[0]
        sel_arr = np.array(rng.choice(pool, size=target, replace=False), dtype=int)
    else:
        raise RuntimeError(f"unknown arm {arm}")
    return sel_arr, int(len(sel_arr))


# --------------------------------------------------------------------------- #
# Fold fit                                                                     #
# --------------------------------------------------------------------------- #
def fit_fold(arm: str, d: dict[str, Any], fold: int, seed_base: int,
             max_features: int) -> dict[str, Any]:
    """Fit one arm on official-fit + sampled novel rows, score the held fold.

    Args:
        arm: one of ARMS.
        d: loaded data dict.
        fold: held-out fold index.
        seed_base: sampling seed base.
        max_features: per-view TF-IDF vocabulary cap.

    Returns:
        Meta dict with sampled counts and held-out argmax accuracy; writes the
        held-fold log-softmax OOF slice to ``<out>/<arm>_f<fold>.npy`` (atomic).

    Examples::

        >>> m = fit_fold('grouped_k2', d, 0, 4200, 100000)  # doctest: +SKIP
        >>> 'acc' in m  # doctest: +SKIP
        True
    """
    out_dir = Path(os.environ["NTL420_OUT"])
    te = np.where(d["folds"] == fold)[0]
    tr = np.where(d["folds"] != fold)[0]
    sel, n_added = sample_arm(arm, d, fold, seed_base)

    texts = [d["off_text"][i] for i in tr] + [d["novel_text"][i] for i in sel]
    yy = np.concatenate([d["y"][tr], d["novel_y"][sel]])
    if len(texts) != len(yy):
        raise RuntimeError("text/label length mismatch")

    wv = TfidfVectorizer(
        ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=max_features
    )
    cv = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
        min_df=2, max_features=max_features,
    )
    X = hstack([wv.fit_transform(texts), cv.fit_transform(texts)],
               format="csr", dtype=np.float32)
    clf = LinearSVC(C=0.5, class_weight="balanced", random_state=42,
                    max_iter=3000).fit(X, yy)
    Xe = hstack([
        wv.transform([d["off_text"][i] for i in te]),
        cv.transform([d["off_text"][i] for i in te]),
    ], format="csr", dtype=np.float32)
    pred = log_softmax(clf.decision_function(Xe), axis=1)
    acc = float((pred.argmax(1) == d["y"][te]).mean())
    atomic_npy(out_dir / f"{arm}_f{fold}.npy", pred)
    del X, Xe, wv, cv, clf
    return {
        "fold": int(fold), "n_held": int(len(te)), "n_official_fit": int(len(tr)),
        "n_novel_added": n_added, "n_fit_total": int(len(texts)),
        "features": int(pred.shape[1]), "acc": acc,
    }


# --------------------------------------------------------------------------- #
# Assembly                                                                     #
# --------------------------------------------------------------------------- #
def assemble(d: dict[str, Any], arms: list[str], out_dir: Path) -> dict[str, Any]:
    """Combine per-fold OOF slices into atomic (2699,K) matrices and meta.

    Args:
        d: loaded data dict.
        arms: arms to assemble.
        out_dir: destination directory.

    Returns:
        Summary dict with per-arm shapes, global argmax accuracy and provenance.

    Examples::

        >>> s = assemble(d, ['grouped_k2'], Path('/tmp/out'))  # doctest: +SKIP
        >>> s['grouped_k2']['shape']  # doctest: +SKIP
        [2699, 18]
    """
    summary: dict[str, Any] = {}
    for arm in arms:
        oof = np.full((d["N"], d["K"]), np.nan, dtype=np.float64)
        for f in range(5):
            te = np.where(d["folds"] == f)[0]
            fp = out_dir / f"{arm}_f{f}.npy"
            if not fp.exists():
                raise RuntimeError(f"missing fold slice {fp}")
            sl = np.load(fp)
            if sl.shape != (len(te), d["K"]):
                raise RuntimeError(f"bad fold slice {fp}: {sl.shape}")
            oof[te] = sl
        if not np.isfinite(oof).all():
            raise RuntimeError(f"{arm}: non-finite OOF cells")
        atomic_npy(out_dir / f"{arm}_oof.npy", oof)
        summary[arm] = {
            "shape": list(oof.shape),
            "argmax_accuracy": float((oof.argmax(1) == d["y"]).mean()),
            "source": f"{out_dir / (arm + '_oof.npy')}",
        }
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: load data, fit requested arms/folds, assemble, report.

    Args:
        argv: optional CLI args (see module docstring).

    Returns:
        0 on success, 2 on a data error.

    Examples::

        >>> main(['--verify-only'])  # doctest: +SKIP
        0
        >>> main(['--assemble'])  # doctest: +SKIP
        0
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=Path("/tmp/ntl/ntl420/data"))
    ap.add_argument("--novel", type=Path, default=None)
    ap.add_argument("--prompt-map", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/ntl/ntl420/out"))
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--max-features", type=int, default=100000)
    ap.add_argument("--seed-base", type=int, default=4200)
    ap.add_argument("--fold", type=int, default=None, choices=[0, 1, 2, 3, 4])
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args(argv)

    novel = args.novel or args.data_dir / "novel_pool.parquet"
    pmap = args.prompt_map or args.data_dir / "prompt_map.parquet"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["NTL420_OUT"] = str(args.out_dir)
    try:
        d = load_inputs(args.data_dir, novel, pmap)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(
        f"loaded official={d['N']} novel={d['n_novel']} eligible={d['n_eligible']} "
        f"groups={d['n_groups']} size_hist={d['size_hist']}", flush=True,
    )
    if args.verify_only:
        for arm in args.arms:
            for f in range(5):
                sel, n = sample_arm(arm, d, f, args.seed_base)
                print(f"verify {arm} fold{f}: n_novel={n} unique={len(set(sel.tolist()))}", flush=True)
        return 0

    t0 = time.time()
    if not args.assemble:
        folds = [args.fold] if args.fold is not None else list(range(5))
        for arm in args.arms:
            for f in folds:
                sl = args.out_dir / f"{arm}_f{f}.npy"
                if sl.exists():
                    print(f"{arm} fold{f} CACHED", flush=True)
                    continue
                m = fit_fold(arm, d, f, args.seed_base, args.max_features)
                print(
                    f"{arm} fold{f} held={m['n_held']} fit={m['n_fit_total']} "
                    f"novel={m['n_novel_added']} feat={m['features']} "
                    f"acc={m['acc']:.6f} elapsed={time.time() - t0:.1f}s", flush=True,
                )
                atomic_json(
                    args.out_dir / f"{arm}_f{f}_meta.json",
                    {"arm": arm, "seed_base": args.seed_base,
                     "max_features": args.max_features, **m},
                )

    if args.fold is None or args.assemble:
        summary = assemble(d, args.arms, args.out_dir)
        meta = {
            "experiment": "420_grouped_novel_oof",
            "hypothesis": "prompt-grouped k=2/3 sampling mirrors 1-3-passage hidden test",
            "arms": list(args.arms),
            "seed_base": args.seed_base,
            "max_features_per_view": args.max_features,
            "classifier": "LinearSVC(C=0.5, class_weight=balanced, max_iter=3000, seed=42)",
            "vectorizer": "word(1,2)+char_wb(3,5), sublinear_tf, min_df=2, per-fold fit",
            "sampling": "grouped: min(k,size) per real prompt group; flat: same count uniform",
            "eligible_novel": d["n_eligible"], "n_groups": d["n_groups"],
            "size_hist": d["size_hist"], "n_novel_total": d["n_novel"],
            "classes_source": "scripts/canonical_gate.CLASSES (imported)",
            "provenance": "log_softmax(decision_function); official held-fold labels never in fit; "
                          "novel pool decontaminated vs official (novelpool_build_meta.json)",
            "summary": summary,
            "elapsed_s": round(time.time() - t0, 1),
        }
        atomic_json(args.out_dir / "420_meta.json", meta)
        print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    raise SystemExit(main())
