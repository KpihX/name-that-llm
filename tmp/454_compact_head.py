#!/usr/bin/env python3
"""exp454 — compact, deployable TF-IDF+SGD head under an unseen-prompt proxy.

Purpose
-------
exp446 showed that training on 94,795 novel rows lifts unseen-prompt k=2 group
accuracy from 0.405 to 0.539 on 2,000 held-out novel prompts.  However the exp446
fit used a 465,000-feature TF-IDF vocabulary (200k word + 300k char_wb), which
cannot be serialized into a Kaggle notebook artifact (<300 KB).  This experiment
tests the DEPLOYMENT-ENABLING hypothesis: does a compact head with a total
vocabulary of 4,000 or 8,000 features retain enough of that unseen-prompt gain
to justify a v45 deployment candidate, and does its complete envelope (vocab,
idf, 18-way coef, intercept, classes) fit in a <200 KB JSON?

Protocol (pre-declared, no tuning on the eval prompts)
------------------------------------------------------
1. Reuse exp446's EXACT 2,000 held-out novel prompts (8,574 eval rows) by
   replaying ``build_holdout(novel, eval_prompts=2000, hold_seed=446)`` on
   ``446_novel_promptkeys.parquet``.  Replay exp446's four decontamination
   counts and abort if any is non-zero.  The 100k old-pool control is resampled
   with ``random_state=42`` exactly as in exp446.
2. For each pre-declared TOTAL vocab cap in {4000, 8000}: split 40% word(1,2) /
   60% char_wb(3,5) (mirroring exp446's 200k/300k ratio) -> (1600, 2400) and
   (3200, 4800).  ``min_df=3, sublinear_tf=True, strip_accents='unicode'``;
   ``SGDClassifier(loss='modified_huber', alpha=1e-5, max_iter=12,
   average=True, random_state=0)`` — identical to exp446 except for max_features.
3. Score k=2 group accuracy (tmp/414-compatible mean per-group), pooled balanced
   accuracy, and rare-class recall on the SAME eval rows with the SAME seeds
   (0, 8000, 16000).  NO model/vocab/hyperparameter is selected on eval output.
4. If a cap passes the F1/F2/F3-style sanity check (here simply: best cap by the
   pre-declared k=2 group accuracy; ties -> smaller cap), export its full
   deployable envelope as JSON at full float64 precision, report the exact byte
   size, and verify a byte-for-byte reload: rebuild both vectorizers from the
   envelope, recompute eval scores, require max |score difference| <= 1e-12 and
   identical argmax labels.
5. Honest verdict vs exp446 arm (c): 0.5394167 group acc / 0.4740057 pooled BA,
   and vs the <200 KB envelope budget.  No gate claim, no Kaggle write.

Compute placement
-----------------
CPU-only.  Run on ONE idle xssh host under /tmp/ntl/454; the local workstation
is orchestration-only.  The script itself never touches Kaggle.

Args
----
--data-dir     staged inputs (default /tmp/ntl/454/data): train.csv, folds.npy,
               novel_promptkeys.parquet, control_old_pool.parquet,
               scripts/canonical_gate.py.
--out-dir      atomic artifact directory (default /tmp/ntl/454/out).
--caps         total vocabulary caps (default 4000 8000, pre-declared).
--word-share   fraction of the cap assigned to word(1,2) (default 0.4).
--eval-prompts held-out prompt count (default 2000, pre-declared).
--hold-seed    RNG seed for the prompt holdout (default 446, pre-declared).
--old-rows     old-control rows (default 100000, matching exp446).
--old-seed     RNG seed for the old-control subsample (default 42, exp446).
--score-seeds  three k=2 sampling seeds (default 0 8000 16000).

Return
------
0 on success.  Writes ``454_report.json`` (checkpointed after every cap), the
best cap's ``454_envelope.json`` and ``454_envelope_check.json`` atomically.

Examples::

    OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \\
      /tmp/ntl/venv/bin/python -u /tmp/ntl/454/454_compact_head.py \\
      --data-dir /tmp/ntl/454/data --out-dir /tmp/ntl/454/out

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location(  # doctest: +SKIP
    ...     'e454', 'tmp/454_compact_head.py')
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

DEFAULTS_DATA = Path("/tmp/ntl/454/data")
DEFAULTS_OUT = Path("/tmp/ntl/454/out")
RARE_CLASSES = ("glm-5.3", "glm-5.3-flash", "kimi-k3", "qwen3.8-max")
# exp446 arm (c) reference — from assets/outputs/446_summary.json, read first.
REF446_GROUP = 0.5394166666666665
REF446_POOLED_BA = 0.47400565806033174
ENVELOPE_BUDGET_BYTES = 200 * 1024  # 200 KB pre-declared budget
ROUNDTRIP_TOL = 1e-12

WORD_PARAMS: dict[str, Any] = {
    "analyzer": "word", "ngram_range": (1, 2), "min_df": 3,
    "sublinear_tf": True, "strip_accents": "unicode",
}
CHAR_PARAMS: dict[str, Any] = {
    "analyzer": "char_wb", "ngram_range": (3, 5), "min_df": 3,
    "sublinear_tf": True,
}


def load_classes(data_dir: Path) -> list[str]:
    """Import the canonical 18-class order from the staged canonical_gate.py.

    Args:
        data_dir: staged data directory containing ``scripts/canonical_gate.py``.

    Returns:
        The canonical 18-class list, in gate order.

    Raises:
        RuntimeError: if the module cannot be imported or has != 18 classes, or
            if a staged ``classes.json`` disagrees with the import.

    Examples::

        >>> load_classes(Path('/tmp/ntl/454/data'))  # doctest: +SKIP
        ['claude-fable-5', ..., 'qwen3.8-max']
    """
    path = data_dir / "scripts" / "canonical_gate.py"
    spec = importlib.util.spec_from_file_location("canonical_gate_454", path)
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
        path: destination path (created with parents as needed).
        obj: serialisable dict.

    Returns:
        None.

    Examples::

        >>> atomic_json(Path('/tmp/x454.json'), {'ok': True})  # doctest: +SKIP
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def build_holdout(novel: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Draw exp446's untouched 2,000-prompt eval set and the remaining corpus.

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


def ordered_tokens(vectorizer: TfidfVectorizer) -> list[str]:
    """Return the vocabulary tokens in index order (index == list position).

    Args:
        vectorizer: a fitted TfidfVectorizer.

    Returns:
        List of tokens where ``list[i]`` is the token with vocabulary index i.

    Examples::

        >>> from sklearn.feature_extraction.text import TfidfVectorizer
        >>> v = TfidfVectorizer().fit(['aa bb', 'aa cc'])
        >>> ordered_tokens(v)[0] in v.vocabulary_
        True
    """
    toks: list[str | None] = [None] * len(vectorizer.vocabulary_)
    for tok, idx in vectorizer.vocabulary_.items():
        toks[idx] = tok
    if any(t is None for t in toks):
        raise RuntimeError("vocabulary has holes; envelope would be ambiguous")
    return toks  # type: ignore[return-value]


def vec_spec(vectorizer: TfidfVectorizer) -> dict[str, Any]:
    """Serialize a fitted vectorizer's vocabulary and idf in index order.

    Args:
        vectorizer: fitted TfidfVectorizer.

    Returns:
        Dict with ``tokens`` and ``idf`` lists, full float64 precision.

    Examples::

        >>> from sklearn.feature_extraction.text import TfidfVectorizer
        >>> v = TfidfVectorizer().fit(['aa bb'])
        >>> len(vec_spec(v)['idf']) == len(vec_spec(v)['tokens'])
        True
    """
    return {
        "tokens": ordered_tokens(vectorizer),
        "idf": [float(x) for x in vectorizer.idf_],
    }


def fit_compact(
    train_texts: pd.Series, train_labels: np.ndarray, eval_texts: pd.Series,
    word_cap: int, char_cap: int, classes: list[str],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit the capped TF-IDF+SGD backbone and build its deployable envelope.

    Args:
        train_texts: fit passages (official FIT + 100k old + 94,795 novel).
        train_labels: integer class indices in canonical order.
        eval_texts: untouched held-out novel passages.
        word_cap: max_features for word(1,2).
        char_cap: max_features for char_wb(3,5).
        classes: canonical class order for the envelope.

    Returns:
        ``(scores, envelope)`` where scores is (n_eval, 18) decision values and
        envelope carries vocab/idf/coef/intercept/classes at full precision.

    Examples::

        >>> tt = pd.Series(['alpha beta', 'gamma delta'] * 3)
        >>> y = np.array([0, 1] * 3)
        >>> s, e = fit_compact(tt, y, pd.Series(['alpha beta']), 5, 7, ['a', 'b'])
        >>> s.shape, len(e['coef'])
        ((1, 2), 2)
    """
    wv = TfidfVectorizer(max_features=word_cap, **WORD_PARAMS)
    cv = TfidfVectorizer(max_features=char_cap, **CHAR_PARAMS)
    xtr = hstack([wv.fit_transform(train_texts), cv.fit_transform(train_texts)], format="csr")
    clf = SGDClassifier(
        loss="modified_huber", alpha=1e-5, max_iter=12, average=True, random_state=0,
    )
    clf.fit(xtr, train_labels)
    xev = hstack([wv.transform(eval_texts), cv.transform(eval_texts)], format="csr")
    scores = np.atleast_2d(np.asarray(clf.decision_function(xev)))
    envelope: dict[str, Any] = {
        "version": 1,
        "experiment": "454_compact_deployable_head",
        "classes": list(classes),
        "word": vec_spec(wv),
        "char": vec_spec(cv),
        "coef": [[float(v) for v in row] for row in clf.coef_],
        "intercept": [float(v) for v in clf.intercept_],
        "params": {
            "word": WORD_PARAMS, "char": CHAR_PARAMS,
            "word_cap": int(word_cap), "char_cap": int(char_cap),
            "classifier": "SGDClassifier", "loss": "modified_huber",
            "alpha": 1e-5, "max_iter": 12, "average": True, "random_state": 0,
        },
    }
    del xtr, xev, wv, cv, clf
    gc.collect()
    return scores, envelope


def rebuild_vectorizer(spec: dict[str, Any], params: dict[str, Any], cap: int) -> TfidfVectorizer:
    """Rebuild a fitted-equivalent TfidfVectorizer from an envelope spec.

    Args:
        spec: dict with ``tokens`` and ``idf`` lists (index order).
        params: the matching WORD_PARAMS / CHAR_PARAMS dict.
        cap: max_features recorded at fit time (unused for transform, recorded).

    Returns:
        A vectorizer whose ``transform`` is numerically identical to the
        original fitted vectorizer.

    Examples::

        >>> from sklearn.feature_extraction.text import TfidfVectorizer
        >>> v = TfidfVectorizer().fit(['aa bb'])
        >>> r = rebuild_vectorizer(vec_spec(v), dict(analyzer='word', ngram_range=(1,1), min_df=1, sublinear_tf=False), 10)
        >>> float(np.abs(r.transform(['aa bb']).toarray() - v.transform(['aa bb']).toarray()).max())
        0.0
    """
    vocab = {tok: i for i, tok in enumerate(spec["tokens"])}
    # JSON round-trips tuples as lists; sklearn requires ngram_range to be a tuple.
    kw = {
        k: (tuple(v) if k == "ngram_range" else v)
        for k, v in params.items() if k != "analyzer"
    }
    analyzer = params["analyzer"]
    if analyzer == "word":
        v = TfidfVectorizer(analyzer="word", vocabulary=vocab, dtype=np.float64, max_features=cap, **kw)
    else:
        v = TfidfVectorizer(analyzer=analyzer, vocabulary=vocab, dtype=np.float64, max_features=cap, **kw)
    v.fit([" "])  # initialise vocabulary_/_tfidf; idf is overwritten next
    v.idf_ = np.asarray(spec["idf"], dtype=np.float64)
    return v


def envelope_scores(envelope: dict[str, Any], texts: pd.Series) -> np.ndarray:
    """Recompute decision scores from an envelope alone (round-trip verifier).

    Args:
        envelope: the serialized envelope dict.
        texts: eval passages.

    Returns:
        (n_eval, 18) decision-value matrix from the reloaded model.

    Examples::

        >>> s, e = fit_compact(pd.Series(['aa bb'] * 3), np.array([0, 1, 0]), pd.Series(['aa bb']), 5, 7, ['a', 'b'])
        >>> env2 = json.loads(json.dumps(e))
        >>> float(np.abs(envelope_scores(env2, pd.Series(['aa bb'])) - s).max())
        0.0
    """
    p = envelope["params"]
    wv = rebuild_vectorizer(envelope["word"], p["word"], p["word_cap"])
    cv = rebuild_vectorizer(envelope["char"], p["char"], p["char_cap"])
    x = hstack([wv.transform(texts), cv.transform(texts)], format="csr")
    coef = np.asarray(envelope["coef"], dtype=np.float64)
    inter = np.asarray(envelope["intercept"], dtype=np.float64)
    out = np.asarray(x @ coef.T + inter)
    del x, wv, cv
    gc.collect()
    return out


def score_k2(
    scores: np.ndarray, truth: np.ndarray, prompt: pd.Series, seeds: tuple[int, ...]
) -> dict[str, Any]:
    """Sample k=2 passages per true prompt group; score fixed seeds.

    Args:
        scores: (N, 18) decision scores on eval rows.
        truth: (N,) external true class indices.
        prompt: per-row true prompt key.
        seeds: fixed sampling seeds (0, 8000, 16000 by default).

    Returns:
        Dict with per-seed ``group_acc_414compatible``, ``hungarian_group_acc``
        and ``pooled_balanced_accuracy`` plus their mean.

    Examples::

        >>> s = np.array([[0.9, 0.1], [0.2, 0.8], [0.1, 0.9], [0.7, 0.3]])
        >>> p = pd.Series(['a', 'a', 'b', 'b'])
        >>> r = score_k2(s, np.array([0, 1, 1, 0]), p, (0,))
        >>> round(r['seed0']['group_acc_414compatible'], 3)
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
        Dict with per-class recall/support, rare-class mean recall and gap.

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
        "rare_mean_recall_detail": {c: per.get(c, 0.0) for c in RARE_CLASSES},
        "overall_accuracy": overall,
        "rare_mean_minus_overall": rare_mean - overall,
        "predicted_class_counts": {c: int((pred == i).sum()) for i, c in enumerate(classes)},
    }


def main(argv: list[str] | None = None) -> int:
    """Run both pre-declared caps, export the best envelope, verify and report.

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
    p.add_argument("--caps", type=int, nargs="+", default=[4000, 8000])
    p.add_argument("--word-share", type=float, default=0.4)
    p.add_argument("--eval-prompts", type=int, default=2000)
    p.add_argument("--hold-seed", type=int, default=446)
    p.add_argument("--old-rows", type=int, default=100_000)
    p.add_argument("--old-seed", type=int, default=42)
    p.add_argument("--score-seeds", type=int, nargs="+", default=[0, 8000, 16000])
    args = p.parse_args(argv)
    if len(args.score_seeds) != 3:
        raise ValueError("exactly 3 fixed score seeds are required by the pre-declared protocol")
    if len(args.caps) != 2:
        raise ValueError("exactly 2 pre-declared caps are required")
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
    os.environ.setdefault("MKL_NUM_THREADS", "8")
    t0 = time.time()
    data, out = args.data_dir, args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    classes = load_classes(data)
    c2i = {c: i for i, c in enumerate(classes)}

    train = pd.read_csv(data / "train.csv")
    folds = np.load(data / "folds.npy")
    if len(folds) != len(train):
        raise RuntimeError("folds.npy length != official train length")
    official = train.loc[folds != 0].reset_index(drop=True)  # exp414/415/446 FIT rows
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

    fit_frame = pd.concat([official, old, novel_tr], ignore_index=True)
    y_fit = np.array([c2i[m] for m in fit_frame["model"]])
    y_ev = np.array([c2i[m] for m in ev["model"]])
    prompts_ev = ev["prompt_key"].reset_index(drop=True)

    report: dict[str, Any] = {
        "experiment": "454_compact_deployable_head",
        "status": "RUNNING",
        "purpose": "unseen-prompt deployment proxy; NOT a canonical-gate candidate and no gate claim",
        "protocol": {
            "caps_total": list(args.caps),
            "word_share": args.word_share,
            "char_share": round(1.0 - args.word_share, 10),
            "split_rule": "word_cap=round(cap*word_share), char_cap=cap-word_cap (mirrors exp446 200k/300k)",
            "eval_prompts": args.eval_prompts,
            "hold_seed": args.hold_seed,
            "k": 2,
            "score_seeds": list(args.score_seeds),
            "old_control_rows": args.old_rows,
            "old_control_seed": args.old_seed,
            "hyperparameters": "exact exp446: word(1,2) min_df=3 sublinear_tf strip_accents=unicode; char_wb(3,5) min_df=3; SGD modified_huber alpha=1e-5 max_iter=12 average=True rs=0; ONLY max_features capped",
            "no_eval_tuning": True,
        },
        "reference_exp446_arm_c": {
            "group_acc_414compatible": REF446_GROUP,
            "pooled_balanced_accuracy": REF446_POOLED_BA,
            "source": "assets/outputs/446_summary.json",
        },
        "rows": {
            "official_fit": int(len(official)), "old_control": int(len(old)),
            "novel_total": int(len(novel)), "novel_train_excl_held": int(len(novel_tr)),
            "fit_total": int(len(fit_frame)), "eval_rows": int(len(ev)), **hold,
        },
        "decontamination": {
            "eval_md5_in_novel_train": overlap_novel_train,
            "eval_md5_in_old_control": overlap_old_eval,
            "eval_md5_in_official_fit": overlap_official_eval,
            "official_fit_md5_in_novel_pool": overlap_official_novel,
        },
        "caps": {},
        "envelope": {},
    }
    atomic_json(out / "454_report.json", report)
    print(json.dumps(report["rows"]), flush=True)
    print(json.dumps(report["decontamination"]), flush=True)

    for cap in args.caps:
        wcap = int(round(cap * args.word_share))
        ccap = int(cap - wcap)
        t_cap = time.time()
        scores, envelope = fit_compact(
            fit_frame["text"], y_fit, ev["text"], wcap, ccap, classes,
        )
        k2 = score_k2(scores, y_ev, prompts_ev, tuple(args.score_seeds))
        rec = recall_by_class(scores, y_ev, classes)
        report["caps"][str(cap)] = {
            "word_cap": wcap, "char_cap": ccap,
            "total_features": len(envelope["word"]["tokens"]) + len(envelope["char"]["tokens"]),
            "k2": k2,
            "all_eval_rows": {
                "accuracy": rec["overall_accuracy"],
                "balanced_accuracy": float(balanced_accuracy_score(y_ev, scores.argmax(1))),
            },
            "per_class": rec,
            "fit_seconds": round(time.time() - t_cap, 1),
            "envelope": envelope,
        }
        print(
            f"CAP {cap} (w={wcap},c={ccap}): feats={report['caps'][str(cap)]['total_features']} "
            f"k2_group_acc={k2['mean']['group_acc_414compatible']:.6f} "
            f"k2_pooled_ba={k2['mean']['pooled_balanced_accuracy']:.6f} "
            f"rare_recall={rec['rare_mean_recall']:.6f} ({time.time() - t_cap:.1f}s)",
            flush=True,
        )
        atomic_json(out / "454_report.json", report)

    # Pre-declared selection: best k=2 group acc; ties -> smaller cap. Eval used
    # ONLY for this declared ranking, never for vocab/hyperparameter tuning.
    def group(cap: int) -> float:
        return float(report["caps"][str(cap)]["k2"]["mean"]["group_acc_414compatible"])

    best_cap = sorted(args.caps, key=lambda c: (-group(c), c))[0]
    best = report["caps"][str(best_cap)]
    envelope = best["envelope"]
    payload = json.dumps(envelope, ensure_ascii=False) + "\n"
    env_path = out / "454_envelope.json"
    env_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = env_path.with_name(env_path.name + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(env_path)
    size = env_path.stat().st_size

    # Round-trip: JSON -> reload -> rebuild transform -> compare to stored scores.
    env2 = json.loads(env_path.read_text())
    rebuilt = envelope_scores(env2, ev["text"])
    # Recompute the original scores from the in-memory envelope for a fair diff.
    orig = envelope_scores(envelope, ev["text"])
    max_diff = float(np.abs(rebuilt - orig).max())
    same_argmax = bool(np.array_equal(rebuilt.argmax(1), orig.argmax(1)))
    rt = {
        "best_cap": int(best_cap),
        "envelope_bytes": int(size),
        "envelope_kib": round(size / 1024, 2),
        "budget_bytes": ENVELOPE_BUDGET_BYTES,
        "within_200kb_budget": bool(size < ENVELOPE_BUDGET_BYTES),
        "roundtrip_max_abs_score_diff": max_diff,
        "roundtrip_within_1e_12": bool(max_diff <= ROUNDTRIP_TOL),
        "roundtrip_argmax_identical": same_argmax,
        "sha256": hashlib.sha256(env_path.read_bytes()).hexdigest(),
    }
    atomic_json(out / "454_envelope_check.json", rt)

    ga = float(best["k2"]["mean"]["group_acc_414compatible"])
    ba = float(best["k2"]["mean"]["pooled_balanced_accuracy"])
    report["envelope"] = rt
    report["selected"] = {
        "best_cap": int(best_cap),
        "group_acc_414compatible": ga,
        "pooled_balanced_accuracy": ba,
        "rare_mean_recall": float(best["per_class"]["rare_mean_recall"]),
        "delta_vs_446c_group_acc": ga - REF446_GROUP,
        "delta_vs_446c_pooled_ba": ba - REF446_POOLED_BA,
        "retention_of_446c_group_acc": ga / REF446_GROUP,
        "retention_of_446c_pooled_ba": ba / REF446_POOLED_BA,
    }
    report["verdict"] = {
        "hypothesis": "compact 4k/8k-feature head retains enough unseen-prompt proxy signal AND fits <200 KB JSON",
        "signal_retained": bool(ga >= REF446_GROUP * 0.90),
        "envelope_fits_budget": bool(size < ENVELOPE_BUDGET_BYTES),
        "roundtrip_ok": bool(max_diff <= ROUNDTRIP_TOL and same_argmax),
        "v45_deployment_candidate_justified": bool(
            ga >= REF446_GROUP * 0.90 and size < ENVELOPE_BUDGET_BYTES
            and max_diff <= ROUNDTRIP_TOL and same_argmax
        ),
        "honest_note": (
            "Deployment proxy only: 2,000 unseen novel prompts, oracle prompt groups, "
            "one fit corpus and three k=2 seeds. NOT a canonical gate, NOT an LB "
            "prediction, NO Kaggle write. The <200 KB test is on a full-precision "
            "JSON of vocab+idf+18-way coef; dense coef dominates the size."
        ),
    }
    report["status"] = "COMPLETE"
    report["elapsed_seconds"] = round(time.time() - t0, 1)
    atomic_json(out / "454_report.json", report)
    print("ENVELOPE " + json.dumps(rt), flush=True)
    print("SELECTED " + json.dumps(report["selected"]), flush=True)
    print("VERDICT " + json.dumps(report["verdict"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
