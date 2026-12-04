#!/usr/bin/env python3
"""Four pre-declared training arms on a truly unseen-prompt novel-pool proxy (exp446).

Purpose
-------
Deployment-relevant question never tested before: tmp/414 showed an official-FIT
TF-IDF+SGD backbone at ~0.200 novel-prompt accuracy and tmp/415 showed that
adding 100k OLD open-pool rows lifts it to ~0.406.  Does adding the 103,369-row
NOVEL pool (distinct generation sources) lift it further?

Protocol (pre-declared, no tuning on eval prompts):

1. EVAL: 2,000 prompts with >=2 rows are drawn uniformly from the 26,519 true
   novel-pool prompt keys with ``np.random.default_rng(446)``; ALL their rows are
   untouched evaluation data.  Everything else is training data.
2. Four fixed arms scored on the SAME eval rows:
   (a) official FIT only; (b) official FIT + 100k old-pool control;
   (c) official FIT + 100k old-pool + novel-minus-held; (d) official FIT +
   novel-minus-held only.
3. TF-IDF word(1,2)+char_wb(3,5) and SGDClassifier(modified_huber) use the exact
   tmp/415 hyperparameters.  k=2 scores are averaged over 3 fixed seeds using
   the true prompt keys.  Two metrics are reported: ``k2_group_acc_414compatible``
   (mean per-group accuracy: the metric tmp/414/415 called "BA") and
   ``k2_pooled_balanced_accuracy`` (sklearn balanced accuracy on the 4,000
   sampled rows, the literal deployment metric).  Both are pre-declared.
4. Per-class recall, including the rare glm/kimi/qwen classes, is reported.

This is a CPU-only deployment proxy.  It is NOT a canonical-gate candidate, not
a Kaggle submission, and carries no gate claim.  All heavy work must run on ONE
idle xssh host under /tmp/ntl/446; the local workstation is orchestration only.

Args
----
--data-dir     staged inputs directory (default /tmp/ntl/446/data).
--out-dir      atomic artifact directory (default /tmp/ntl/446/out).
--eval-prompts number of held-out prompts (default 2000, pre-declared).
--hold-seed    RNG seed for the prompt holdout (default 446, pre-declared).
--old-rows     old-control rows to use (default 100000, matching tmp/415).
--old-seed     RNG seed for the 100k old subsample (default 42, pre-declared).
--score-seeds  three k=2 sampling seeds (default 0 8000 16000, matching tmp/414).

Return
------
0 on success.  Writes ``446_report.json`` atomically (plus a partial checkpoint
after every arm) with per-arm metrics, deltas, per-class recall and provenance.

Examples::

    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \\
      /tmp/ntl/446/venv/bin/python -u /tmp/ntl/446/446_novel_training_arms.py \\
      --data-dir /tmp/ntl/446/data --out-dir /tmp/ntl/446/out

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location(  # doctest: +SKIP
    ...     'a446', 'tmp/446_novel_training_arms.py')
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

DEFAULTS_DATA = Path("/tmp/ntl/446/data")
DEFAULTS_OUT = Path("/tmp/ntl/446/out")
RARE_CLASSES = ("glm-5.3", "glm-5.3-flash", "kimi-k3", "qwen3.8-max")
ARM_ORDER = ("official_only", "official_plus_old100k", "official_plus_old100k_plus_novel", "official_plus_novel")


def load_classes(data_dir: Path) -> list[str]:
    """Import the canonical class order from the staged scripts/canonical_gate.py.

    Args:
        data_dir: staged data directory containing ``scripts/canonical_gate.py``.

    Returns:
        The canonical 18-class list, in gate order.

    Raises:
        RuntimeError: if a staged ``classes.json`` disagrees with the import.

    Examples::

        >>> load_classes(Path('/tmp/ntl/446/data'))  # doctest: +SKIP
        ['claude-fable-5', ..., 'qwen3.8-max']
    """
    path = data_dir / "scripts" / "canonical_gate.py"
    spec = importlib.util.spec_from_file_location("canonical_gate_446", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import canonical class order from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    classes = list(mod.CLASSES)
    if len(classes) != 18:
        raise RuntimeError(f"expected 18 canonical classes, got {len(classes)}")
    check = data_dir / "classes.json"
    if check.exists():
        staged = json.loads(check.read_text())
        if list(staged) != classes:
            raise RuntimeError("staged classes.json disagrees with scripts/canonical_gate.py:CLASSES")
    return classes


def norm_md5(text: str) -> str:
    """Exact-duplicate identity: MD5 of lowercased, non-alphanumeric-collapsed text.

    Args:
        text: raw passage.

    Returns:
        32-char hex digest.

    Examples::

        >>> len(norm_md5('A  b!')) == 32
        True
        >>> norm_md5(' A  b! ') == norm_md5('a b')
        True
    """
    return hashlib.md5(re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip().encode("utf-8")).hexdigest()


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    """Write a JSON artifact atomically via a temp file + os.replace.

    Args:
        path: destination path (created with parents if needed).
        obj: serialisable dict.

    Returns:
        None.

    Examples::

        >>> atomic_json(Path('/tmp/x446.json'), {'ok': True})  # doctest: +SKIP
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def build_holdout(novel: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Draw the untouched 2,000-prompt eval set and the remaining novel corpus.

    Args:
        novel: all novel rows, with a ``prompt_key`` column.
        args: parsed CLI namespace (pre-declared seeds/counts).

    Returns:
        ``(eval_frame, train_novel_frame, holdout_stats)``.

    Examples::

        >>> n = pd.DataFrame({'prompt_key': ['a', 'a', 'b', 'c'], 'text': list('wxyz')})
        >>> ns = argparse.Namespace(eval_prompts=1, hold_seed=446)
        >>> e, t, s = build_holdout(n, ns)
        >>> len(e) >= 2 and len(t) >= 1
        True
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
    """Fit the fixed tmp/415 TF-IDF+SGD backbone and score the eval rows.

    Args:
        train_texts: training passages.
        train_labels: integer class indices (canonical order).
        eval_texts: untouched eval passages.

    Returns:
        ``(n_eval, 18)`` decision-function score matrix.

    Examples::

        >>> tt = pd.Series(['alpha beta', 'gamma delta'] * 3)
        >>> y = np.array([0, 1] * 3)
        >>> fit_scores(tt, y, pd.Series(['alpha beta'])).shape
        (1, 18)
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


def score_k2(
    scores: np.ndarray, truth: np.ndarray, prompt: pd.Series, seeds: tuple[int, ...]
) -> dict[str, Any]:
    """Sample k=2 passages per true prompt group; score 3 fixed seeds.

    Args:
        scores: (N, 18) decision scores on eval rows.
        truth: (N,) external true class indices.
        prompt: per-row true prompt key.
        seeds: fixed sampling seeds (0, 8000, 16000 by default).

    Returns:
        Dict with per-seed ``group_acc`` (tmp/414-compatible mean per-group
        accuracy), ``hungarian_acc`` and ``pooled_balanced_accuracy``, plus
        their mean over seeds.

    Examples::

        >>> s = np.array([[0.9, 0.1], [0.2, 0.8], [0.1, 0.9], [0.7, 0.3]])
        >>> p = pd.Series(['a', 'a', 'b', 'b'])
        >>> r = score_k2(s, np.array([0, 1, 1, 0]), p, (0,))
        >>> round(r['seed0']['group_acc'], 3)
        1.0
    """
    rng_by: dict[Any, list[int]] = {}
    for idx, key in enumerate(prompt):
        rng_by.setdefault(key, []).append(idx)
    keys = np.array(sorted(k for k, rows in rng_by.items() if len(rows) >= 2))
    if len(keys) == 0:
        raise RuntimeError("no eval prompt has >=2 rows; cannot score k=2")
    out: dict[str, Any] = {"eval_prompts_scored": int(len(keys))}
    accs, bals, hung = [], [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        pick_rows: list[int] = []
        g_acc: list[float] = []
        g_hung: list[float] = []
        for key in keys:
            rows = rng_by[key]
            pick = rng.choice(np.asarray(rows), size=2, replace=False)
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
    """Per-class recall plus a rare-class skew summary on all eval rows.

    Args:
        scores: (N, 18) decision scores.
        truth: (N,) external true class indices.
        classes: canonical class names.

    Returns:
        Dict with per-class recall, per-class support, rare-class mean recall
        and its gap to overall accuracy.

    Examples::

        >>> s = np.array([[0.9, 0.1], [0.2, 0.8]])
        >>> r = recall_by_class(s, np.array([0, 1]), ['a', 'b'])
        >>> r['per_class_recall'] == {'a': 1.0, 'b': 1.0}
        True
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


def main(argv: list[str] | None = None) -> int:
    """Run the four pre-declared arms and persist the atomic report.

    Args:
        argv: optional argument list.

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
    args = p.parse_args(argv)
    if len(args.score_seeds) != 3:
        raise ValueError("exactly 3 fixed score seeds are required by the pre-declared protocol")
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
    report: dict[str, Any] = {
        "experiment": "446_novel_pool_training_arms",
        "status": "RUNNING",
        "purpose": "unseen-prompt deployment proxy; NOT a canonical-gate candidate and no gate claim",
        "protocol": {
            "eval_prompts": args.eval_prompts,
            "hold_seed": args.hold_seed,
            "k": 2,
            "score_seeds": list(args.score_seeds),
            "old_control_rows": args.old_rows,
            "old_control_seed": args.old_seed,
            "metrics": {
                "group_acc_414compatible": "mean per-group accuracy, exactly the metric tmp/414/415 called BA",
                "pooled_balanced_accuracy": "sklearn balanced_accuracy_score on all k=2 sampled eval rows",
            },
            "hyperparameters": "exact tmp/415: word(1,2) min_df=3 max_features=200k; char_wb(3,5) min_df=3 max_features=300k; SGD modified_huber alpha=1e-5 max_iter=12 average=True rs=0",
        },
        "classes_source": "staged scripts/canonical_gate.py -> CLASSES",
        "rows": {
            "official_fit": int(len(official)),
            "old_control": int(len(old)),
            "novel_total": int(len(novel)),
            "novel_train_excl_held": int(len(novel_tr)),
            "eval_rows": int(len(ev)),
            **hold,
        },
        "decontamination": {
            "eval_md5_in_novel_train": overlap_novel_train,
            "eval_md5_in_old_control": overlap_old_eval,
            "eval_md5_in_official_fit": overlap_official_eval,
            "official_fit_md5_in_novel_pool": overlap_official_novel,
        },
        "arms": {},
        "deltas": {},
    }
    atomic_json(out / "446_report.json", report)
    print(json.dumps(report["rows"]), flush=True)
    print(json.dumps(report["decontamination"]), flush=True)

    specs: dict[str, pd.DataFrame] = {
        "official_only": official,
        "official_plus_old100k": pd.concat([official, old], ignore_index=True),
        "official_plus_old100k_plus_novel": pd.concat([official, old, novel_tr], ignore_index=True),
        "official_plus_novel": pd.concat([official, novel_tr], ignore_index=True),
    }

    for name in ARM_ORDER:
        frame = specs[name]
        labels = np.array([c2i[m] for m in frame["model"]])
        t_arm = time.time()
        scores = fit_scores(frame["text"], labels, ev["text"])
        k2 = score_k2(scores, y_ev, prompts_ev, tuple(args.score_seeds))
        rec = recall_by_class(scores, y_ev, classes)
        report["arms"][name] = {
            "train_rows": int(len(frame)),
            "k2": k2,
            "all_eval_rows": {
                "accuracy": rec["overall_accuracy"],
                "balanced_accuracy": float(balanced_accuracy_score(y_ev, scores.argmax(1))),
            },
            "per_class": rec,
            "fit_seconds": round(time.time() - t_arm, 1),
        }
        print(
            f"ARM {name}: rows={len(frame)} k2_group_acc={k2['mean']['group_acc_414compatible']:.6f} "
            f"k2_pooled_ba={k2['mean']['pooled_balanced_accuracy']:.6f} "
            f"rare_recall={rec['rare_mean_recall']:.6f} ({time.time() - t_arm:.1f}s)",
            flush=True,
        )
        atomic_json(out / "446_report.json", report)

    def get(name: str, metric: str) -> float:
        return float(report["arms"][name]["k2"]["mean"][metric])

    for metric in ("group_acc_414compatible", "pooled_balanced_accuracy"):
        report["deltas"][metric] = {
            "novel_attributable_c_minus_b": get("official_plus_old100k_plus_novel", metric) - get("official_plus_old100k", metric),
            "old_pool_effect_b_minus_a": get("official_plus_old100k", metric) - get("official_only", metric),
            "novel_only_d_minus_a": get("official_plus_novel", metric) - get("official_only", metric),
            "combined_c_minus_a": get("official_plus_old100k_plus_novel", metric) - get("official_only", metric),
        }
    a = report["deltas"]["group_acc_414compatible"]["novel_attributable_c_minus_b"]
    b = report["deltas"]["pooled_balanced_accuracy"]["novel_attributable_c_minus_b"]
    report["verdict"] = {
        "novel_pool_delta_414comparable": a,
        "novel_pool_delta_pooled_ba": b,
        "positive_attributable_delta": bool(a > 0 and b > 0),
        "honest_note": (
            "Deployment proxy only, 2,000 unseen novel prompts, oracle prompt groups, "
            "one backbone/seed set. No canonical gate, no LB claim, no submission. "
            "A positive delta supports adding novel data; a null/negative delta does not."
        ),
    }
    report["status"] = "COMPLETE"
    report["elapsed_seconds"] = round(time.time() - t0, 1)
    atomic_json(out / "446_report.json", report)
    print("VERDICT " + json.dumps(report["verdict"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
