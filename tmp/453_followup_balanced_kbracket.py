#!/usr/bin/env python3
"""Two pre-declared follow-ups to exp446 on the unseen-prompt novel-pool proxy (exp453).

Purpose
-------
exp446 showed that adding 94,795 novel rows to official-fit + 100k old-pool rows
lifts unseen-prompt k=2 group accuracy 0.405 -> 0.539 but degrades rare-class
recall (rare mean 0.231 -> 0.184; kimi-k3 0.091 -> 0.068).  This script runs the
two follow-ups declared in ``446_novelpool_train_arms_report.json``, with NO
tuning on the held-out eval prompts:

TEST 1 (class-balanced arm): re-run arm (c) ``official_fit + old100k + novel``
with per-class subsampling so every one of the 18 canonical classes contributes
at most ``min_class_count`` rows, where ``min_class_count`` is deterministic:
the smallest per-class row count of the UNBALANCED (c) fit frame.  With the
staged data this is 2,487 (qwen3.8-max), so the capped frame has 18 x 2487 =
44,766 rows.  A fixed ``--balance-seed 453`` draws the surviving rows uniformly
without replacement inside each class.  Reported: k=2 group accuracy, pooled
balanced accuracy, rare-class recall and the delta vs the unbalanced (c) arm.
A row-count-matched UNBALANCED uniform subsample of the same (c) frame is also
scored, explicitly flagged ``pre_declared: false``, to expose the obvious
confound: class balancing also removes 77% of the training rows.

TEST 2 (k bracket): score the FOUR original exp446 arms at k=1 and k=3 as well
as k=2 on the exact same held-out prompts and the exact same 3 score seeds.
The generalized ``score_k`` reduces bit-for-bit to exp446's ``score_k2`` at
k=2; a reproduction check against the staged 446 report is emitted.

All protocol choices are inherited from exp446/415: 2,000 prompts with >=2 rows
drawn with ``np.random.default_rng(446)``; all their rows untouched eval;
old pool = 100k rows sampled with seed 42; score seeds (0, 8000, 16000);
TF-IDF word(1,2) min_df=3 max_features=200k + char_wb(3,5) min_df=3
max_features=300k; SGDClassifier(loss="modified_huber", alpha=1e-5,
max_iter=12, average=True, random_state=0).  Classes come from the staged
``scripts/canonical_gate.py`` / CLASSES, never from a locally re-typed list.

This is a CPU-only DEPLOYMENT PROXY.  It is NOT a canonical-gate candidate,
makes no LB/top-3 claim, and performs no Kaggle write.  Heavy work must run on
ONE idle xssh host under /tmp/ntl/453; the local workstation is orchestration
only.  Artifacts are written atomically (temp file + os.replace) and the report
is checkpointed after every fitted arm.

Args
----
--data-dir      staged inputs dir (default /tmp/ntl/453/data): train.csv,
                folds.npy, scripts/canonical_gate.py, classes.json,
                novel_promptkeys.parquet, control_old_pool.parquet, 446_report.json.
--out-dir       atomic artifact dir (default /tmp/ntl/453/out).
--eval-prompts  held novel prompts (default 2000, pre-declared).
--hold-seed     prompt-holdout RNG seed (default 446, pre-declared).
--old-rows      old-pool control rows (default 100000, pre-declared).
--old-seed      old-pool subsample seed (default 42, pre-declared).
--score-seeds   exactly 3 k-sampling seeds (default 0 8000 16000).
--ks            k values to score (default 1 2 3).
--balance-seed  per-class subsample seed for TEST 1 (default 453, pre-declared).
--cap           optional explicit class-cap override; 0 (default) = deterministic
                min per-class count of the unbalanced (c) fit frame.

Return
------
0 on success.  Writes ``453_report.json`` (checkpointed after each arm) and
``453_summary.json`` atomically under --out-dir.  A second ``status: COMPLETE``
sentinel is the report itself; no watcher should use pgrep on this script name.

Examples::

    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \\
      /tmp/ntl/453/venv/bin/python -u /tmp/ntl/453/453_followup_balanced_kbracket.py \\
      --data-dir /tmp/ntl/453/data --out-dir /tmp/ntl/453/out

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location(  # doctest: +SKIP
    ...     'e453', 'tmp/453_followup_balanced_kbracket.py')
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import re
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import hstack
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score, recall_score

warnings.filterwarnings("ignore", category=ConvergenceWarning)

DEFAULTS_DATA = Path("/tmp/ntl/453/data")
DEFAULTS_OUT = Path("/tmp/ntl/453/out")
RARE_CLASSES = ("glm-5.3", "glm-5.3-flash", "kimi-k3", "qwen3.8-max")
ARM_ORDER = ("official_only", "official_plus_old100k", "official_plus_old100k_plus_novel", "official_plus_novel")
BALANCED_ARM = "c_class_balanced"
CONTROL_ARM = "c_row_matched_random_control"  # diagnostic only, NOT pre-declared


def load_classes(data_dir: Path) -> list[str]:
    """Import the canonical 18-class order from the staged canonical_gate.py.

    Args:
        data_dir: staged data directory containing ``scripts/canonical_gate.py``
            and optionally ``classes.json`` for a consistency check.

    Returns:
        The canonical class list, in gate order.

    Raises:
        RuntimeError: if fewer than 18 classes or ``classes.json`` disagrees.

    Examples::

        >>> load_classes(Path('/tmp/ntl/453/data'))  # doctest: +SKIP
        ['claude-fable-5', ..., 'qwen3.8-max']
    """
    path = data_dir / "scripts" / "canonical_gate.py"
    spec = importlib.util.spec_from_file_location("canonical_gate_453", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import canonical class order from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    classes = list(mod.CLASSES)
    if len(classes) != 18:
        raise RuntimeError(f"expected 18 canonical classes, got {len(classes)}")
    check = data_dir / "classes.json"
    if check.exists() and list(json.loads(check.read_text())) != classes:
        raise RuntimeError("staged classes.json disagrees with canonical_gate.py:CLASSES")
    return classes


def norm_md5(text: str) -> str:
    """Exact-duplicate identity used by exp412/446 (MD5 of normalised text).

    Args:
        text: raw passage string.

    Returns:
        32-char hex MD5 digest of lowercase, collapsed-whitespace text.

    Examples::

        >>> len(norm_md5('A  b!')) == 32
        True
        >>> norm_md5(' A  b! ') == norm_md5('a b')
        True
    """
    return hashlib.md5(re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip().encode("utf-8")).hexdigest()


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    """Persist a JSON artifact atomically via temp file + os.replace.

    Args:
        path: destination path (parents created if needed).
        obj: JSON-serialisable dict.

    Returns:
        None.

    Examples::

        >>> atomic_json(Path('/tmp/x453.json'), {'ok': True})  # doctest: +SKIP
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def build_holdout(novel: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Reconstruct the exact untouched 2,000-prompt eval set from exp446.

    Args:
        novel: all novel rows, including ``prompt_key``.
        args: parsed CLI namespace carrying ``eval_prompts`` and ``hold_seed``.

    Returns:
        ``(eval_frame, train_novel_frame, holdout_stats)`` with zero prompt-key
        overlap (aborts otherwise).

    Examples::

        >>> n = pd.DataFrame({'prompt_key': ['a', 'a', 'b', 'c'], 'text': list('wxyz')})
        >>> ns = argparse.Namespace(eval_prompts=1, hold_seed=446)
        >>> e, t, s = build_holdout(n, ns)
        >>> s['overlap_eval_train_prompt_keys']
        0
    """
    sizes = novel.groupby("prompt_key").size()
    eligible = np.array(sorted(sizes.index[sizes >= 2]))
    if len(eligible) < args.eval_prompts:
        raise RuntimeError(f"only {len(eligible)} eligible prompts, need {args.eval_prompts}")
    rng = np.random.default_rng(args.hold_seed)
    held = set(rng.choice(eligible, size=args.eval_prompts, replace=False).tolist())
    is_held = novel["prompt_key"].isin(held)
    ev = novel.loc[is_held].reset_index(drop=True)
    tr = novel.loc[~is_held].reset_index(drop=True)
    stats = {
        "eligible_prompts_ge2": int(len(eligible)),
        "held_prompts": int(ev["prompt_key"].nunique()),
        "held_rows": int(len(ev)),
        "train_novel_rows": int(len(tr)),
        "train_novel_prompts": int(tr["prompt_key"].nunique()),
        "hold_seed": int(args.hold_seed),
        "overlap_eval_train_prompt_keys": int(len(set(ev["prompt_key"]) & set(tr["prompt_key"]))),
    }
    if stats["overlap_eval_train_prompt_keys"]:
        raise RuntimeError("eval/train novel prompt keys overlap; abort")
    return ev, tr, stats


def fit_scores(train_texts: pd.Series, train_labels: np.ndarray, eval_texts: pd.Series) -> np.ndarray:
    """Fit the fixed exp415/446 TF-IDF+SGD backbone and score all eval rows.

    Args:
        train_texts: fit passages.
        train_labels: integer class indices in canonical order.
        eval_texts: untouched eval passages.

    Returns:
        ``(n_eval, 18)`` decision-function score matrix.

    Examples::

        >>> tt = pd.Series(['alpha beta', 'gamma delta'] * 3)
        >>> y = np.array([0, 1] * 3)
        >>> fit_scores(tt, y, pd.Series(['alpha beta'])).shape  # binary SGD -> 1-D
        (1,)
    """
    wv = TfidfVectorizer(
        ngram_range=(1, 2), min_df=3, max_features=200_000,
        sublinear_tf=True, strip_accents="unicode",
    )
    cv = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3,
        max_features=300_000, sublinear_tf=True,
    )
    xtr = hstack([wv.fit_transform(train_texts), cv.fit_transform(train_texts)], format="csr")
    clf = SGDClassifier(
        loss="modified_huber", alpha=1e-5, max_iter=12,
        average=True, random_state=0,
    )
    clf.fit(xtr, train_labels)
    scores = clf.decision_function(
        hstack([wv.transform(eval_texts), cv.transform(eval_texts)], format="csr")
    )
    del xtr, wv, cv, clf
    gc.collect()
    return np.asarray(scores)


def score_k(
    scores: np.ndarray, truth: np.ndarray, prompt: pd.Series, seeds: tuple[int, ...], k: int
) -> dict[str, Any]:
    """Sample k rows per true prompt group and score the pre-declared seeds.

    At k=2 the RNG/key iteration/assignment logic is identical to exp446's
    ``score_k2``.  At k=1 Hungarian is degenerate (1x1 assignment), so it
    equals argmax accuracy; at k=3 only prompts with >=3 rows are scored.

    Args:
        scores: (N, 18) decision scores on eval rows.
        truth: (N,) external true class indices.
        prompt: per-row true prompt key.
        seeds: fixed sampling seeds (0, 8000, 16000 by default).
        k: passages per prompt group (1, 2 or 3 here).

    Returns:
        Dict with ``eval_prompts_scored``, per-seed and mean
        ``group_acc_414compatible``, ``hungarian_group_acc`` and
        ``pooled_balanced_accuracy`` plus ``sampled_rows``.

    Examples::

        >>> s = np.array([[0.9, 0.1], [0.2, 0.8], [0.1, 0.9],
        ...               [0.7, 0.3], [0.2, 0.8], [0.9, 0.1]])
        >>> p = pd.Series(['a', 'a', 'a', 'b', 'b', 'b'])
        >>> yt = np.array([0, 1, 1, 0, 1, 0])
        >>> r = score_k(s, yt, p, (0,), 2)
        >>> round(r['seed0']['group_acc_414compatible'], 3)
        1.0
        >>> score_k(s, yt, p, (0,), 3)['eval_prompts_scored']
        2
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    rows_by: dict[Any, list[int]] = {}
    for idx, key in enumerate(prompt):
        rows_by.setdefault(key, []).append(idx)
    keys = np.array(sorted(kk for kk, rows in rows_by.items() if len(rows) >= k))
    if len(keys) == 0:
        raise RuntimeError(f"no eval prompt has >= {k} rows; cannot score k={k}")
    out: dict[str, Any] = {"eval_prompts_scored": int(len(keys)), "k": int(k)}
    accs, bals, hung = [], [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        pick_rows: list[int] = []
        g_acc: list[float] = []
        g_hung: list[float] = []
        for key in keys:
            rows = np.asarray(rows_by[key], dtype=int)
            pick = rng.choice(rows, size=k, replace=False)
            pick_rows.extend(pick.tolist())
            sub = scores[pick]
            yt = truth[pick]
            pred = sub.argmax(1)
            g_acc.append(float((pred == yt).mean()))
            r, c = linear_sum_assignment(-sub)
            g_hung.append(float((c == yt[r]).mean()))
        pooled = np.asarray(pick_rows, dtype=int)
        bals.append(float(balanced_accuracy_score(truth[pooled], scores[pooled].argmax(1))))
        accs.append(float(np.mean(g_acc)))
        hung.append(float(np.mean(g_hung)))
        out[f"seed{seed}"] = {
            "group_acc_414compatible": accs[-1],
            "hungarian_group_acc": hung[-1],
            "pooled_balanced_accuracy": bals[-1],
            "sampled_rows": int(len(pooled)),
        }
    out["mean"] = {
        "group_acc_414compatible": float(np.mean(accs)),
        "hungarian_group_acc": float(np.mean(hung)),
        "pooled_balanced_accuracy": float(np.mean(bals)),
    }
    return out


def recall_by_class(scores: np.ndarray, truth: np.ndarray, classes: list[str]) -> dict[str, Any]:
    """Per-class recall on ALL eval rows (exp446 convention) plus rare skew.

    Args:
        scores: (N, 18) decision scores.
        truth: (N,) true class indices.
        classes: canonical class names.

    Returns:
        Dict with per-class recall/support, rare mean recall and gap to
        overall accuracy.

    Examples::

        >>> s = np.array([[0.9, 0.1], [0.2, 0.8]])
        >>> r = recall_by_class(s, np.array([0, 1]), ['a', 'b'])
        >>> r['per_class_recall'] == {'a': 1.0, 'b': 1.0}
        True
        >>> r['rare_classes'][0]
        'glm-5.3'
    """
    pred = scores.argmax(1)
    rec = recall_score(truth, pred, labels=np.arange(len(classes)), average=None, zero_division=0)
    support = np.bincount(truth, minlength=len(classes))
    per = {c: float(rec[i]) for i, c in enumerate(classes)}
    rare_idx = [i for i, c in enumerate(classes) if c in RARE_CLASSES]
    rare_mean = float(np.mean(rec[rare_idx]))
    overall = float((pred == truth).mean())
    return {
        "per_class_recall": per,
        "per_class_support": {c: int(support[i]) for i, c in enumerate(classes)},
        "rare_classes": list(RARE_CLASSES),
        "rare_mean_recall": rare_mean,
        "overall_accuracy": overall,
        "rare_mean_minus_overall": rare_mean - overall,
        "recall_max_minus_min": float(rec.max() - rec.min()),
        "predicted_class_counts": {c: int((pred == i).sum()) for i, c in enumerate(classes)},
    }


def class_capped_frame(
    frame: pd.DataFrame, classes: list[str], cap: int, seed: int
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Cap every canonical class at ``cap`` rows by uniform subsampling.

    Args:
        frame: the unbalanced (c) fit frame (text, model, ...).
        classes: canonical class order.
        cap: maximum rows per class (must be >= 1).
        seed: RNG seed for the per-class without-replacement draw.

    Returns:
        ``(capped_frame, stats)``; stats records before/after counts per class,
        total rows removed and the deterministic cap rule.

    Examples::

        >>> f = pd.DataFrame({'model': ['a'] * 3 + ['b'] * 2, 'text': list('xyzpq')})
        >>> out, st = class_capped_frame(f, ['a', 'b'], 2, 453)
        >>> len(out), st['per_class_before']
        (4, {'a': 3, 'b': 2})
    """
    if cap < 1:
        raise ValueError("cap must be >= 1")
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []
    before: dict[str, int] = {}
    after: dict[str, int] = {}
    for c in classes:
        idx = np.flatnonzero(frame["model"].to_numpy() == c)
        before[c] = int(len(idx))
        keep = idx if len(idx) <= cap else np.sort(rng.choice(idx, size=cap, replace=False))
        after[c] = int(len(keep))
        parts.append(frame.iloc[keep])
    out = pd.concat(parts, ignore_index=True)
    stats = {
        "cap": int(cap),
        "cap_rule": "min per-class count of the unbalanced (c) fit frame (deterministic, no eval used)",
        "subsample_seed": int(seed),
        "per_class_before": before,
        "per_class_after": after,
        "total_rows_before": int(len(frame)),
        "total_rows_after": int(len(out)),
        "rows_removed": int(len(frame) - len(out)),
    }
    return out, stats


def row_matched_control(frame: pd.DataFrame, n_rows: int, seed: int) -> pd.DataFrame:
    """Uniform row-count-matched subsample, an explicitly non-pre-declared control.

    Args:
        frame: the unbalanced (c) fit frame.
        n_rows: target row count (same as the class-capped frame).
        seed: fixed RNG seed.

    Returns:
        Subsampled frame with ``n_rows`` rows in original order.

    Examples::

        >>> f = pd.DataFrame({'x': range(10)})
        >>> len(row_matched_control(f, 4, 453))
        4
    """
    if n_rows > len(frame):
        raise ValueError("n_rows exceeds frame size")
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(frame), size=n_rows, replace=False))
    return frame.iloc[idx].reset_index(drop=True)


def k_bracket_table(report: dict[str, Any], arms: tuple[str, ...], ks: tuple[int, ...]) -> dict[str, Any]:
    """Build the TEST 2 per-arm / per-k comparison table.

    Args:
        report: in-memory report with populated ``arms`` entries.
        arms: arm names in report order.
        ks: k values to tabulate.

    Returns:
        Dict with each arm's per-k mean metrics and the k=1->k=3 deltas.

    Examples::

        >>> mm = lambda v: {'group_acc_414compatible': v, 'hungarian_group_acc': v,
        ...                 'pooled_balanced_accuracy': v}
        >>> r = {'arms': {'a': {'k': {'1': {'mean': mm(.4), 'eval_prompts_scored': 10},
        ...                              '2': {'mean': mm(.5), 'eval_prompts_scored': 10},
        ...                              '3': {'mean': mm(.6), 'eval_prompts_scored': 8}}}}}
        >>> t = k_bracket_table(r, ('a',), (1, 2, 3))
        >>> round(t['a']['k1_to_k3_group_acc_delta'], 3)
        0.2
    """
    table: dict[str, Any] = {}
    for name in arms:
        ka = report["arms"][name]["k"]
        entry: dict[str, Any] = {}
        for k in ks:
            m = ka[str(k)]["mean"]
            entry[f"k{k}"] = {
                "group_acc_414compatible": m["group_acc_414compatible"],
                "hungarian_group_acc": m["hungarian_group_acc"],
                "pooled_balanced_accuracy": m["pooled_balanced_accuracy"],
                "eval_prompts_scored": ka[str(k)]["eval_prompts_scored"],
            }
        if 1 in ks and 3 in ks:
            entry["k1_to_k3_group_acc_delta"] = (
                entry["k3"]["group_acc_414compatible"] - entry["k1"]["group_acc_414compatible"]
            )
            entry["k1_to_k3_pooled_ba_delta"] = (
                entry["k3"]["pooled_balanced_accuracy"] - entry["k1"]["pooled_balanced_accuracy"]
            )
        table[name] = entry
    return table


def main(argv: list[str] | None = None) -> int:
    """Run TEST 1 + TEST 2 and persist the checkpointed atomic reports.

    Args:
        argv: optional CLI argument list.

    Returns:
        0 on success, 2 on a data/protocol error.

    Examples::

        >>> main(['--help'])  # doctest: +SKIP
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", type=Path, default=DEFAULTS_DATA)
    p.add_argument("--out-dir", type=Path, default=DEFAULTS_OUT)
    p.add_argument("--eval-prompts", type=int, default=2000)
    p.add_argument("--hold-seed", type=int, default=446)
    p.add_argument("--old-rows", type=int, default=100_000)
    p.add_argument("--old-seed", type=int, default=42)
    p.add_argument("--score-seeds", type=int, nargs="+", default=[0, 8000, 16000])
    p.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--balance-seed", type=int, default=453)
    p.add_argument("--cap", type=int, default=0, help="0 = deterministic min per-class count")
    args = p.parse_args(argv)
    if len(args.score_seeds) != 3:
        raise ValueError("exactly 3 fixed score seeds are required by the pre-declared protocol")
    if 2 not in args.ks:
        raise ValueError("k=2 is mandatory (pre-declared TEST 1 metric / exp446 reproduction)")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    t0 = time.time()
    data, out = args.data_dir, args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    classes = load_classes(data)
    c2i = {c: i for i, c in enumerate(classes)}

    train = pd.read_csv(data / "train.csv")
    folds = np.load(data / "folds.npy")
    if len(folds) != len(train):
        raise RuntimeError("folds.npy length != official train length")
    official = train.loc[folds != 0].reset_index(drop=True)  # exp414/415 FIT rows
    novel = pd.read_parquet(data / "novel_promptkeys.parquet")
    old = pd.read_parquet(data / "control_old_pool.parquet")
    if len(old) < args.old_rows:
        raise RuntimeError("staged old control smaller than --old-rows")
    old = old.sample(n=args.old_rows, random_state=args.old_seed).reset_index(drop=True)

    ev, novel_tr, hold = build_holdout(novel, args)
    ev_md5 = set(ev["norm_md5"])
    overlap_novel_train = int(novel_tr["norm_md5"].isin(ev_md5).sum())
    overlap_old_eval = int(old["text"].map(norm_md5).isin(ev_md5).sum())
    overlap_official_eval = int(official["text"].map(norm_md5).isin(ev_md5).sum())
    overlap_official_novel = int(official["text"].map(norm_md5).isin(set(novel["norm_md5"])).sum())
    if overlap_novel_train or overlap_old_eval or overlap_official_eval:
        raise RuntimeError("exact normalized-text leakage into eval detected; abort")

    y_ev = np.array([c2i[m] for m in ev["model"]])
    prompts_ev = ev["prompt_key"].reset_index(drop=True)
    c_frame = pd.concat([official, old, novel_tr], ignore_index=True)
    cap = args.cap if args.cap > 0 else int(c_frame["model"].value_counts().reindex(classes).min())
    balanced_frame, cap_stats = class_capped_frame(c_frame, classes, cap, args.balance_seed)
    control_frame = row_matched_control(c_frame, len(balanced_frame), args.balance_seed)

    specs: dict[str, pd.DataFrame] = {
        "official_only": official,
        "official_plus_old100k": pd.concat([official, old], ignore_index=True),
        "official_plus_old100k_plus_novel": c_frame,
        "official_plus_novel": pd.concat([official, novel_tr], ignore_index=True),
        BALANCED_ARM: balanced_frame,
        CONTROL_ARM: control_frame,
    }
    pre_declared_arms = set(ARM_ORDER) | {BALANCED_ARM}

    report: dict[str, Any] = {
        "experiment": "453_followup_balanced_kbracket",
        "status": "RUNNING",
        "kind": "unseen-prompt deployment proxy (NOT a canonical gate, no LB claim, no submission)",
        "predeclaration": {
            "test1": (
                "arm (c) official_fit + old100k + novel with per-class cap = min per-class count "
                "of the unbalanced (c) fit frame; fixed draw seed; identical TF-IDF/SGD "
                "hyperparameters, held prompts and 3 score seeds as exp446"
            ),
            "test2": "four original exp446 arms scored at k=1, k=2 and k=3 on the same held prompts/seeds",
            "row_matched_control": "NOT pre-declared; diagnostic for the class-balance vs row-count confound",
        },
        "protocol": {
            "eval_prompts": args.eval_prompts,
            "hold_seed": args.hold_seed,
            "ks": list(args.ks),
            "score_seeds": list(args.score_seeds),
            "old_control_rows": args.old_rows,
            "old_control_seed": args.old_seed,
            "balance_seed": args.balance_seed,
            "hyperparameters": (
                "exact exp446/415: word(1,2) min_df=3 max_features=200k sublinear_tf strip_accents=unicode; "
                "char_wb(3,5) min_df=3 max_features=300k sublinear_tf; "
                "SGD modified_huber alpha=1e-5 max_iter=12 average=True rs=0"
            ),
            "metrics": {
                "group_acc_414compatible": "mean per-group accuracy (the metric tmp/414/415 called BA)",
                "pooled_balanced_accuracy": "sklearn balanced_accuracy_score on all sampled eval rows",
                "note": "oracle prompt groups; hidden test has no prompt_id and only 1-3 passages per prompt",
            },
        },
        "classes_source": "staged scripts/canonical_gate.py -> CLASSES",
        "rows": {
            "official_fit": int(len(official)),
            "old_control": int(len(old)),
            "novel_total": int(len(novel)),
            "novel_train_excl_held": int(len(novel_tr)),
            "eval_rows": int(len(ev)),
            **hold,
            "c_frame_rows": int(len(c_frame)),
            "balanced_rows": int(len(balanced_frame)),
            "row_matched_control_rows": int(len(control_frame)),
        },
        "decontamination": {
            "eval_md5_in_novel_train": overlap_novel_train,
            "eval_md5_in_old_control": overlap_old_eval,
            "eval_md5_in_official_fit": overlap_official_eval,
            "official_fit_md5_in_novel_pool": overlap_official_novel,
        },
        "class_cap": cap_stats,
        "arms": {},
    }
    atomic_json(out / "453_report.json", report)
    print(json.dumps(report["rows"]), flush=True)
    print(json.dumps(report["class_cap"]), flush=True)

    for name in ARM_ORDER + (BALANCED_ARM, CONTROL_ARM):
        frame = specs[name]
        labels = np.array([c2i[m] for m in frame["model"]])
        t_arm = time.time()
        scores = fit_scores(frame["text"], labels, ev["text"])
        kres = {str(k): score_k(scores, y_ev, prompts_ev, tuple(args.score_seeds), k) for k in args.ks}
        rec = recall_by_class(scores, y_ev, classes)
        report["arms"][name] = {
            "train_rows": int(len(frame)),
            "pre_declared": bool(name in pre_declared_arms),
            "k": kres,
            "all_eval_rows": {
                "accuracy": rec["overall_accuracy"],
                "balanced_accuracy": float(balanced_accuracy_score(y_ev, scores.argmax(1))),
            },
            "per_class": rec,
            "fit_seconds": round(time.time() - t_arm, 1),
        }
        k2 = kres["2"]["mean"]
        print(
            f"ARM {name}: rows={len(frame)} k2_group_acc={k2['group_acc_414compatible']:.6f} "
            f"k2_pooled_ba={k2['pooled_balanced_accuracy']:.6f} "
            f"rare_recall={rec['rare_mean_recall']:.6f} ({time.time() - t_arm:.1f}s)",
            flush=True,
        )
        atomic_json(out / "453_report.json", report)

    # Reproduction check against the staged exp446 report (same k=2 protocol).
    ref_path = data / "446_report.json"
    repro: dict[str, Any] = {"checked": False}
    if ref_path.exists():
        ref = json.loads(ref_path.read_text())
        diffs = {}
        for name in ARM_ORDER:
            for metric in ("group_acc_414compatible", "pooled_balanced_accuracy"):
                a = float(report["arms"][name]["k"]["2"]["mean"][metric])
                b = float(ref["arms"][name]["k2"]["mean"][metric])
                diffs[f"{name}:{metric}"] = a - b
        repro = {
            "checked": True,
            "max_abs_diff": float(max(abs(v) for v in diffs.values())),
            "per_arm_per_metric_diff": diffs,
            "tolerance": 1e-9,
            "reproduces_exp446": bool(max(abs(v) for v in diffs.values()) <= 1e-9),
        }
    report["k2_reproduction_vs_446"] = repro

    # TEST 1: balanced arm deltas vs the unbalanced (c) arm.
    def m(name: str, metric: str) -> float:
        return float(report["arms"][name]["k"]["2"]["mean"][metric])

    def rr(name: str) -> float:
        return float(report["arms"][name]["per_class"]["rare_mean_recall"])

    base, bal, ctl = "official_plus_old100k_plus_novel", BALANCED_ARM, CONTROL_ARM
    report["test1_class_balanced"] = {
        "cap": cap,
        "balanced_train_rows": int(len(balanced_frame)),
        "k2_group_acc": m(bal, "group_acc_414compatible"),
        "k2_pooled_balanced_accuracy": m(bal, "pooled_balanced_accuracy"),
        "rare_class_recall": rr(bal),
        "per_class_rare_recall": {
            c: report["arms"][bal]["per_class"]["per_class_recall"][c] for c in RARE_CLASSES
        },
        "delta_vs_unbalanced_c": {
            "k2_group_acc": m(bal, "group_acc_414compatible") - m(base, "group_acc_414compatible"),
            "k2_pooled_balanced_accuracy": m(bal, "pooled_balanced_accuracy") - m(base, "pooled_balanced_accuracy"),
            "rare_class_recall": rr(bal) - rr(base),
            "per_class_rare_recall": {
                c: report["arms"][bal]["per_class"]["per_class_recall"][c]
                - report["arms"][base]["per_class"]["per_class_recall"][c]
                for c in RARE_CLASSES
            },
        },
        "non_predeclared_diagnostic": {
            "row_matched_unbalanced_control_k2_group_acc": m(ctl, "group_acc_414compatible"),
            "row_matched_unbalanced_control_k2_pooled_ba": m(ctl, "pooled_balanced_accuracy"),
            "row_matched_unbalanced_control_rare_recall": rr(ctl),
            "balanced_minus_row_matched_group_acc": m(bal, "group_acc_414compatible")
            - m(ctl, "group_acc_414compatible"),
            "interpretation": (
                "cap removes ~77% of fit rows; this control separates class balancing "
                "from the row-count reduction. Not part of the pre-declared test."
            ),
        },
    }

    # TEST 2: k bracket for the four original arms.
    report["test2_k_bracket"] = k_bracket_table(report, ARM_ORDER, tuple(args.ks))
    report["test2_k_bracket"]["note"] = (
        "k=1 has degenerate Hungarian (=argmax). k=3 scores only prompts with >=3 rows. "
        "Real hidden test has 1-3 passages per prompt; k=18 factorial structure is absent."
    )

    t1 = report["test1_class_balanced"]
    over = t1["delta_vs_unbalanced_c"]
    report["verdict"] = {
        "test1_balanced_beats_unbalanced_on_k2_group_acc": bool(over["k2_group_acc"] > 0),
        "test1_balanced_recovers_rare_recall": bool(over["rare_class_recall"] > 0),
        "test1_k2_group_acc_delta": over["k2_group_acc"],
        "test1_rare_recall_delta": over["rare_class_recall"],
        "test2_k1_k2_k3_reported": True,
        "exp446_k2_reproduced": repro.get("reproduces_exp446", False),
        "honest_note": (
            "Deployment proxy on 2,000 unseen novel prompts with oracle prompt groups, "
            "one backbone and three sampling seeds. No canonical gate, no LB claim, "
            "no promotion, no Kaggle write. Balance-vs-row-count remains partly "
            "confounded; the non-pre-declared row-matched control quantifies it."
        ),
    }
    report["status"] = "COMPLETE"
    report["elapsed_seconds"] = round(time.time() - t0, 1)
    atomic_json(out / "453_report.json", report)
    summary = {
        "experiment": "453_followup_balanced_kbracket",
        "status": report["status"],
        "compute": "harpie (xssh), CPU-only, /tmp/ntl/453",
        "class_cap": cap,
        "class_balanced_arm": {
            "k2_group_acc": t1["k2_group_acc"],
            "k2_pooled_ba": t1["k2_pooled_balanced_accuracy"],
            "rare_mean_recall": t1["rare_class_recall"],
            "delta_group_acc_vs_unbalanced_c": over["k2_group_acc"],
            "delta_rare_recall_vs_unbalanced_c": over["rare_class_recall"],
        },
        "k_bracket": report["test2_k_bracket"],
        "reproduction_vs_446": repro,
        "verdict": report["verdict"],
    }
    atomic_json(out / "453_summary.json", summary)
    print("VERDICT " + json.dumps(report["verdict"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
