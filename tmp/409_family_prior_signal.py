#!/usr/bin/env python3
"""Prompt-OOF 6-class family posterior as a mass-preserving soft prior (NEW hypothesis).

PURPOSE
-------
Every signal family mined so far is either (a) correlated with the 12-signal base
stack and F3-negative, or (b) orthogonal but too weak to survive prompt-disjoint
stability.  This script tests a task that has NOT been tried locally: predict the
COARSE 6-way model family (claude / gemini / glm / gpt / kimi / qwen) with a single
logistic head fitted strictly inside each prompt-disjoint utkarsh fold on the 115
PB-115 likelihood features, then use that family posterior as a soft prior over
the frozen 18-way base stack.

Two pre-declared encodings of the same posterior are produced (no runtime tuning):

* ``fampost6``      - the pure family log-posterior broadcast to the 18 models of
                      each family.  Because q is constant inside a family, the
                      ratio p(c1)/p(c2) of two same-family models is unchanged:
                      the transform is exactly "mass-preserving within family".
                      This is the PRIMARY hypothesis: a coarse, orthogonal,
                      fold-held decision layer that famspec (within-family
                      18-way specialists) and the family-distinct decoder
                      (hand-coded diversity) never tested in this form.
* ``famprior_a{A}`` - product-of-experts: log p_base(c) + A * log q(fam(c)), for
                      A in {0.25, 0.5, 1.0, 2.0}, where p_base is the softmax of
                      the frozen BASE_REFERENCE_WEIGHTS stack (no fitted weight).
                      Within-family ratios are also preserved here.

The family posterior is the ONLY learned component: it is fitted on the coarsened
label (a deterministic function of y) on the four training folds of each utkarsh
split and applied to the held-out fold.  No evaluated-fold label, no test data,
no outer0 information enters the fit.  All guards and the strict stability run use
``scripts/canonical_gate.py`` / ``tmp/379_signal_stability.py`` verbatim.

ARGS
----
--phase       ``build`` (default) fits the family head, writes atomics and prints
              guards; ``guard`` reloads already-saved matrices and re-gates them.
--alpha       Comma-separated product-of-experts alphas (default 0.25,0.5,1,2).
--centered-k  Comma-separated label-free prompt-cluster counts for the centred
              feature variant (default empty; pre-declared sweep 100,150,180 is
              used when the flag is given with no value). Centring subtracts the
              mean PB-115 vector of each text-inferred group from all 2699 rows
              (no labels in the statistic), exactly as tmp/257::build_centered_pb115.
--out-dir     Output directory for the atomic .npy matrices (default assets/outputs).

RETURN
------
Process exit code (0 on success).  Writes, atomically (``.npy.tmp`` -> os.replace):

* ``assets/outputs/fampost6_oof.npy``          (2699, 18) log family posterior broadcast
* ``assets/outputs/famprior_a{A}_oof.npy``     (2699, 18) product-of-experts per alpha
* ``assets/outputs/family_prior_409_meta.json`` guard report + family-head diagnostics

EXAMPLES
--------
    >>> # build all matrices and print the F1/F2/F3 guard table
    >>> main(['--phase', 'build'])                              # doctest: +SKIP

    >>> # re-gate previously saved matrices without refitting anything
    >>> main(['--phase', 'guard', '--alpha', '0.5'])            # doctest: +SKIP

    >>> # the strict stability protocol is then run externally, verbatim:
    >>> # OMP_NUM_THREADS=1 .venv/bin/python tmp/379_signal_stability.py \\
    >>> #     --signal assets/outputs/fampost6_oof.npy --name fampost6
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"

# Public model-name taxonomy only: zero labels, zero fitted parameters.
# Identical to tmp/320_family_distinct_decoder.py::FAM_ID.
FAM_OF: dict[str, str] = {}
for _c in cg.CLASSES:
    if _c.startswith("claude-"):
        FAM_OF[_c] = "claude"
    elif _c.startswith("gemini-"):
        FAM_OF[_c] = "gemini"
    elif _c.startswith("glm-"):
        FAM_OF[_c] = "glm"
    elif _c.startswith("gpt-"):
        FAM_OF[_c] = "gpt"
    elif _c.startswith("kimi-"):
        FAM_OF[_c] = "kimi"
    elif _c.startswith("qwen"):
        FAM_OF[_c] = "qwen"
    else:
        raise ValueError(f"unknown family for class {_c}")
FAM_NAMES = ["claude", "gemini", "glm", "gpt", "kimi", "qwen"]
FAM_ID = np.array([FAM_NAMES.index(FAM_OF[c]) for c in cg.CLASSES], dtype=int)
NF = len(FAM_NAMES)


def atomic_npy(path: Path, arr: np.ndarray) -> Path:
    """Write a float array atomically (``.npy.tmp`` -> ``os.replace``).

    Args:
        path: final ``.npy`` destination.
        arr: finite float array to persist.

    Returns:
        The final path.

    Examples::

        >>> p = atomic_npy(Path('/tmp/x.npy'), np.zeros((2, 2)))  # doctest: +SKIP
        >>> p.exists()  # doctest: +SKIP
        True
        >>> np.load(atomic_npy(Path('/tmp/y.npy'), np.ones(3))).sum()  # doctest: +SKIP
        3.0
    """
    if not np.isfinite(arr).all():
        raise ValueError(f"non-finite array for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npy.tmp")
    with tmp.open("wb") as fh:
        np.save(fh, np.asarray(arr, dtype=np.float64))
    os.replace(tmp, path)
    return path


def atomic_json(path: Path, obj: dict[str, Any]) -> Path:
    """Write a JSON report atomically (``.json.tmp`` -> ``os.replace``).

    Args:
        path: final JSON destination.
        obj: JSON-serialisable dict.

    Returns:
        The final path.

    Examples::

        >>> atomic_json(Path('/tmp/r.json'), {'a': 1}).read_text()  # doctest: +SKIP
        '{\\n  "a": 1\\n}\\n'
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_features_409() -> np.ndarray:
    """Load the PB-115 115-feature matrix via the canonical tmp/249 loader.

    Args:
        None.

    Returns:
        Float array of shape ``(2699, 115)`` in official train row order.

    Examples::

        >>> load_features_409().shape  # doctest: +SKIP
        (2699, 115)
    """
    import importlib.util

    p = ROOT / "tmp" / "249_pb115_oof.py"
    spec = importlib.util.spec_from_file_location("pb115_loader_409", p)
    if spec is None or spec.loader is None:
        raise ImportError(str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    X = np.asarray(mod.load_features(), dtype=float)
    if X.shape != (2699, 115) or not np.isfinite(X).all():
        raise ValueError(f"bad PB-115 features {X.shape}")
    return X


def family_posterior_oof(
    X: np.ndarray, y: np.ndarray, folds: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit a 6-class family logistic head inside each prompt-disjoint fold.

    Args:
        X: (2699, 115) PB-115 features.
        y: (2699,) integer class labels in CLASSES order.
        folds: (2699,) utkarsh fold ids; fit on 4, predict the 5th.

    Returns:
        ``(q, diag)`` where ``q`` is a finite (2699, 6) OOF log-posterior in
        FAM_NAMES order and ``diag`` holds leak-free family-head diagnostics.

    Examples::

        >>> X = np.random.default_rng(0).normal(size=(20, 5))
        >>> y = np.arange(20) % 6
        >>> folds = np.arange(20) % 3
        >>> q, d = family_posterior_oof(X, y, folds)  # doctest: +SKIP
        >>> q.shape  # doctest: +SKIP
        (20, 6)
    """
    yf = FAM_ID[y]
    q = np.full((len(y), NF), np.nan, dtype=float)
    for f in range(5):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
            random_state=42,
        )
        clf.fit(sc.transform(X[tr]), yf[tr])
        q[te] = clf.predict_log_proba(sc.transform(X[te]))
    if not np.isfinite(q).all():
        raise ValueError("non-finite family posterior")
    pred = q.argmax(1)
    diag = {
        "family_acc": float(accuracy_score(yf, pred)),
        "family_ba": float(balanced_accuracy_score(yf, pred)),
        "family_recall": {
            FAM_NAMES[i]: float((pred[yf == i] == i).mean()) for i in range(NF)
        },
        "head": "LogisticRegression(C=1.0, class_weight=balanced, lbfgs, seed=42)",
        "features": "PB-115 (tmp/249 loader), StandardScaler fit on fit rows only",
        "folds": "5 prompt-disjoint utkarsh folds, fit 4 / predict 5th",
    }
    return q, diag


def base_logit_stack(ctx: dict[str, Any]) -> np.ndarray:
    """Frozen 18-way base logits: sum of BASE_REFERENCE_WEIGHTS * z(base signals).

    Args:
        ctx: canonical gate context.

    Returns:
        Finite (2699, 18) aggregate logit matrix (no fitted weight, no labels).

    Examples::

        >>> cg.context()['N']  # doctest: +SKIP
        2699
        >>> base_logit_stack(cg.context()).shape  # doctest: +SKIP
        (2699, 18)
    """
    z = cg.base_z(ctx)
    return sum(w * z[k] for k, w in cg.BASE_REFERENCE_WEIGHTS.items())


def broadcast_signal(q: np.ndarray) -> np.ndarray:
    """Broadcast the family log-posterior to all 18 model columns.

    Args:
        q: (2699, 6) OOF log-posterior in FAM_NAMES order.

    Returns:
        (2699, 18) log signal; constant within each family, hence exactly
        mass-preserving within family.

    Examples::

        >>> q = np.full((3, 6), -2.0)
        >>> b = broadcast_signal(q)
        >>> b.shape, np.unique(b[0]).size
        ((3, 18), 6)
    """
    return q[:, FAM_ID]


def product_signal(base: np.ndarray, q: np.ndarray, alpha: float) -> np.ndarray:
    """Product-of-experts: log p_base(c) + alpha * log q(fam(c)).

    Args:
        base: (2699, 18) frozen base logits.
        q: (2699, 6) OOF family log-posterior.
        alpha: pre-declared prior strength in {0.25, 0.5, 1.0, 2.0}.

    Returns:
        (2699, 18) log signal; same-family model ratios are unchanged.

    Examples::

        >>> base = np.zeros((2, 18))
        >>> q = np.full((2, 6), -1.0)
        >>> p = product_signal(base, q, 1.0)
        >>> bool(np.all(p == -1.0))
        True
    """
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    return base + alpha * broadcast_signal(q)


def main(argv: list[str] | None = None) -> int:
    """Build the family-prior matrices, gate them, and persist an atomic report.

    Args:
        argv: CLI args (``--phase``, ``--alpha``, ``--out-dir``).

    Returns:
        0 on success.

    Examples::

        >>> main(['--phase', 'guard', '--alpha', '0.5'])  # doctest: +SKIP
        0
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase", choices=("build", "guard"), default="build")
    ap.add_argument("--alpha", default="0.25,0.5,1.0,2.0")
    ap.add_argument(
        "--centered-k",
        nargs="?",
        const="100,150,180",
        default="",
        help="label-free group counts for the centred-feature variant",
    )
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args(argv)
    t0 = time.time()

    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(base["baseline_nm"] - cg.REF) >= 1e-9:
        raise RuntimeError(f"REF drift: {base['baseline_nm']}")
    alphas = [float(a) for a in args.alpha.split(",") if a.strip()]
    ks = [int(k) for k in args.centered_k.split(",") if k.strip()]
    report: dict[str, Any] = {
        "hypothesis": "6-class family posterior (PB-115, prompt-OOF) as a "
        "mass-preserving-within-family soft prior on the frozen 18-way stack",
        "phase": args.phase,
        "ref": cg.REF,
        "ref_reproduced": base["baseline_nm"],
        "family_taxonomy": {c: FAM_OF[c] for c in cg.CLASSES},
        "family_sizes": {f: int((FAM_ID == i).sum()) for i, f in enumerate(FAM_NAMES)},
        "alphas": alphas,
        "centered_ks": ks,
        "guards": {},
    }

    names: list[tuple[str, Path]] = [("fampost6", args.out_dir / "fampost6_oof.npy")]
    names += [(f"famprior_a{a:g}", args.out_dir / f"famprior_a{a:g}_oof.npy") for a in alphas]
    names += [(f"fampost6_ck{k}", args.out_dir / f"fampost6_ck{k}_oof.npy") for k in ks]

    if args.phase == "build":
        import importlib.util

        X = load_features_409()
        q, diag = family_posterior_oof(X, ctx["y"], ctx["folds"])
        report["family_head"] = diag
        print("family head: acc={family_acc:.4f} ba={family_ba:.4f}".format(**diag), flush=True)
        b = base_logit_stack(ctx)
        mats = {"fampost6": broadcast_signal(q)}
        for a in alphas:
            mats[f"famprior_a{a:g}"] = product_signal(b, q, a)
        if ks:
            spec = importlib.util.spec_from_file_location(
                "r257_409", ROOT / "tmp" / "257_pb115_inferred_groups.py"
            )
            if spec is None or spec.loader is None:
                raise ImportError("tmp/257_pb115_inferred_groups.py")
            r257 = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(r257)
            texts = ctx["train"]["text"].tolist()
            for k in ks:
                Xc = X.copy()
                for g in r257.infer_groups(texts, k):
                    Xc[g] -= X[g].mean(0)
                qc, dc = family_posterior_oof(Xc, ctx["y"], ctx["folds"])
                report[f"family_head_ck{k}"] = dc
                print(
                    f"centred k={k}: acc={dc['family_acc']:.4f} ba={dc['family_ba']:.4f}",
                    flush=True,
                )
                mats[f"fampost6_ck{k}"] = broadcast_signal(qc)
        for name, path in names:
            atomic_npy(path, mats[name])
    else:
        report["family_head"] = "not refit in guard phase"
        mats = {name: np.load(path) for name, path in names}

    for name, _path in names:
        arr = mats[name]
        if arr.shape != (ctx["N"], cg.K) or not np.isfinite(arr).all():
            raise ValueError(f"bad signal {name}: {arr.shape}")
        g = cg.guarded_accept(arr, name, ctx, base)
        report["guards"][name] = g
        print(
            f"{name:16s} F1={g['outer0']:.6f}({g['F1']}) "
            f"F2={g['corr']:.6f}({g['F2']}) F3={g['gain']:+.6f}({g['F3']}) "
            f"gate={g['gate']:.6f} all={g['all_guards_pass']}",
            flush=True,
        )

    report["elapsed_s"] = round(time.time() - t0, 1)
    dest = atomic_json(args.out_dir / "family_prior_409_meta.json", report)
    print(f"wrote {dest} in {report['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    raise SystemExit(main())
