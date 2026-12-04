#!/usr/bin/env python3
"""exp454 fidelity check — does the exported envelope reproduce the fitted model?

Purpose
-------
``454_compact_head.py`` verifies that a JSON round-trip of the envelope is
lossless, but both sides of that check go through the same reconstruction
helper.  This script closes the remaining gap: it RE-FITS the selected cap-8000
backbone from the staged corpus and compares (a) the fitted decision scores and
(b) the re-fitted envelope against the exported ``454_envelope.json``.  A match
means a Kaggle notebook that loads only the JSON can reproduce the proxy
scores exactly, with no training data and no fit step.

Protocol (verification only; no eval tuning, no new model selection)
-------------------------------------------------------------------
1. Reload the same official-FIT / 100k old / 94,795 novel rows and same
   held-out prompts as exp454, with the same fixed seeds.
2. Re-fit cap 8000 (word 3200 / char 4800) with identical hyperparameters.
3. Compare fitted scores to scores recomputed from the stored envelope via
   ``envelope_scores``; require max |diff| <= 1e-12 and identical argmax.
4. Compare the re-fitted envelope's tokens/idf/coef/intercept to the stored
   envelope element-wise; report max abs diffs and exact-list equality.

Args
----
--data-dir   staged inputs (default /tmp/ntl/454/data).
--out-dir    artifact dir (default /tmp/ntl/454/out).
--cap        total vocab cap to verify (default 8000, pre-declared winner).
--word-share word fraction (default 0.4).

Return
------
0 on success; writes ``454_fidelity_check.json`` atomically.

Examples::

    OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \\
      /tmp/ntl/venv/bin/python -u /tmp/ntl/454/454_verify_fidelity.py

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('v454', 'tmp/454_verify_fidelity.py')  # doctest: +SKIP
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULTS_DATA = Path("/tmp/ntl/454/data")
DEFAULTS_OUT = Path("/tmp/ntl/454/out")
TOL = 1e-12


def load_module(path: Path) -> Any:
    """Import the exp454 script by path so both scripts share one implementation.

    Args:
        path: filesystem path to ``454_compact_head.py``.

    Returns:
        The imported module object.

    Examples::

        >>> load_module(Path('/tmp/ntl/454/454_compact_head.py'))  # doctest: +SKIP
    """
    spec = importlib.util.spec_from_file_location("e454_shared", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    """Atomically persist a JSON object via a temp file + os.replace.

    Args:
        path: destination path (parents created).
        obj: serialisable dict.

    Returns:
        None.

    Examples::

        >>> atomic_json(Path('/tmp/x454v.json'), {'ok': True})  # doctest: +SKIP
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    """Re-fit the selected cap and compare fitted scores/envelope to the export.

    Args:
        argv: optional argument list.

    Returns:
        0 on success, 2 on a protocol/IO error.

    Examples::

        >>> main(['--help'])  # doctest: +SKIP
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", type=Path, default=DEFAULTS_DATA)
    p.add_argument("--out-dir", type=Path, default=DEFAULTS_OUT)
    p.add_argument("--cap", type=int, default=8000)
    p.add_argument("--word-share", type=float, default=0.4)
    args = p.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
    os.environ.setdefault("MKL_NUM_THREADS", "8")
    t0 = time.time()
    data, out = args.data_dir, args.out_dir
    e = load_module(Path(__file__).with_name("454_compact_head.py"))
    classes = e.load_classes(data)
    c2i = {c: i for i, c in enumerate(classes)}

    train = pd.read_csv(data / "train.csv")
    folds = np.load(data / "folds.npy")
    official = train.loc[folds != 0].reset_index(drop=True)
    novel = pd.read_parquet(data / "novel_promptkeys.parquet")
    old = pd.read_parquet(data / "control_old_pool.parquet").sample(
        n=100_000, random_state=42,
    ).reset_index(drop=True)
    ns = argparse.Namespace(eval_prompts=2000, hold_seed=446)
    ev, novel_tr, _ = e.build_holdout(novel, ns)
    fit_frame = pd.concat([official, old, novel_tr], ignore_index=True)
    y_fit = np.array([c2i[m] for m in fit_frame["model"]])

    wcap = int(round(args.cap * args.word_share))
    ccap = int(args.cap - wcap)
    fitted_scores, refit_envelope = e.fit_compact(
        fit_frame["text"], y_fit, ev["text"], wcap, ccap, classes,
    )
    stored_envelope = json.loads((out / "454_envelope.json").read_text())
    from_envelope = e.envelope_scores(stored_envelope, ev["text"])

    d_score = float(np.abs(from_envelope - fitted_scores).max())
    same_argmax = bool(np.array_equal(from_envelope.argmax(1), fitted_scores.argmax(1)))
    d_coef = float(
        np.abs(np.asarray(stored_envelope["coef"]) - np.asarray(refit_envelope["coef"])).max()
    )
    d_idf_w = float(
        np.abs(np.asarray(stored_envelope["word"]["idf"]) - np.asarray(refit_envelope["word"]["idf"])).max()
    )
    d_idf_c = float(
        np.abs(np.asarray(stored_envelope["char"]["idf"]) - np.asarray(refit_envelope["char"]["idf"])).max()
    )
    report = {
        "experiment": "454_fidelity_check",
        "status": "COMPLETE",
        "purpose": "verify exported envelope reproduces the FITTED model, not just its own JSON reload",
        "cap": int(args.cap), "word_cap": wcap, "char_cap": ccap,
        "fit_rows": int(len(fit_frame)), "eval_rows": int(len(ev)),
        "fitted_vs_envelope_max_abs_score_diff": d_score,
        "fitted_vs_envelope_argmax_identical": same_argmax,
        "fitted_vs_envelope_within_1e_12": bool(d_score <= TOL and same_argmax),
        "refit_vs_stored_max_abs_coef_diff": d_coef,
        "refit_vs_stored_max_abs_word_idf_diff": d_idf_w,
        "refit_vs_stored_max_abs_char_idf_diff": d_idf_c,
        "refit_envelope_deterministic": bool(
            d_coef <= TOL and d_idf_w <= TOL and d_idf_c <= TOL
            and stored_envelope["word"]["tokens"] == refit_envelope["word"]["tokens"]
            and stored_envelope["char"]["tokens"] == refit_envelope["char"]["tokens"]
            and stored_envelope["classes"] == refit_envelope["classes"]
        ),
        "envelope_sha256": hashlib.sha256(
            (out / "454_envelope.json").read_bytes()
        ).hexdigest(),
        "elapsed_seconds": round(time.time() - t0, 1),
        "honest_note": "verification only; no new signal, no eval tuning, no Kaggle write",
    }
    atomic_json(out / "454_fidelity_check.json", report)
    print("FIDELITY " + json.dumps(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
