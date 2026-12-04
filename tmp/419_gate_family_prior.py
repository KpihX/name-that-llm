#!/usr/bin/env python3
"""Gate the NOVEL-pool 6-way family prior with the untouched canonical k=2 CV.

PURPOSE
-------
Consumes the fold-held family log-posterior produced on an xssh host by
``tmp/419_fit_novel_family.py`` and tests exactly two PRE-DECLARED encodings
(no tuning after seeing any result), both mass-preserving inside a family:

* ``broadcast`` : log q(family(c)) broadcast to all 18 models of the family
  (the direct successor of exp409's ``fampost6``);
* ``poe_a0p5``  : product of experts ``log p_base(c) + 0.5 * log q(family(c))``,
  where ``p_base`` is the frozen ``BASE_REFERENCE_WEIGHTS`` 18-way stack from
  exp409 (sum of fixed weights times canonical z-scored base signals).

Every candidate is scored by ``scripts/canonical_gate.py::guarded_accept``
(F1 outer0 < 0.75, F2 corr < 0.88, F3 cross-fitted gain > +0.005, REF must
reproduce 0.7436545527933395) and by the strict
``tmp/379_signal_stability.py`` protocol (5 seed blocks + outer1..4, 16 draws).
Only a gate pass AND a stability pass justifies promotion; this script never
promotes anything and performs no Kaggle action.

ARGS
----
--q            : (2699,6) OOF family log-posterior copied from xssh scratch.
--arm          : short arm tag, e.g. ``novel_only`` (used in artifact names).
--alpha        : fixed PoE strength (default 0.5, pre-declared).
--no-stability : skip the (light, local) 379 stability runs for a quick probe.
--out-dir      : atomic artifact directory (default assets/outputs).

RETURN
------
0 on success.  Atomically writes:
  ``assets/outputs/419_fam_broadcast_<arm>.npy`` (2699,18)
  ``assets/outputs/419_fam_poe_a<A>_<arm>.npy``  (2699,18)
  ``assets/outputs/419_gate_<arm>.json``          guards + family diagnostics
  ``assets/outputs/419_<arm>_<signal>_stability_meta.json`` (unless disabled)

EXAMPLES
--------
    >>> # full gate + stability for the primary arm
    >>> # OMP_NUM_THREADS=1 .venv/bin/python tmp/419_gate_family_prior.py \\
    >>> #     --q assets/outputs/419_family_q_novel_only.npy \\
    >>> #     --arm novel_only                                  # doctest: +SKIP

    >>> # quick guard-only probe on the secondary arm
    >>> # .venv/bin/python tmp/419_gate_family_prior.py \\
    >>> #     --q assets/outputs/419_family_q_novel_plus_fit.npy \\
    >>> #     --arm novel_plus_fit --no-stability              # doctest: +SKIP
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"

# Identical public taxonomy to tmp/409 / scripts/canonical_gate.py.
FAM_NAMES = ["claude", "gemini", "glm", "gpt", "kimi", "qwen"]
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
        raise ValueError(f"unknown family for {_c}")
FAM_ID = np.array([FAM_NAMES.index(FAM_OF[c]) for c in cg.CLASSES], dtype=int)


def atomic_npy(path: Path, arr: np.ndarray) -> Path:
    """Write a finite float array atomically (``*.npy.tmp`` -> ``os.replace``).

    Args:
        path: final destination.
        arr: finite float array.

    Returns:
        The final path.

    Examples::

        >>> np.load(atomic_npy(Path('/tmp/419_b.npy'), np.ones(4))).sum()  # doctest: +SKIP
        4.0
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
    """Write a JSON report atomically (``*.json.tmp`` -> ``os.replace``).

    Args:
        path: final destination.
        obj: JSON-serialisable dictionary.

    Returns:
        The final path.

    Examples::

        >>> atomic_json(Path('/tmp/419_b.json'), {'ok': 1}).exists()  # doctest: +SKIP
        True
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def frozen_base_logits(ctx: dict[str, Any]) -> np.ndarray:
    """Frozen 18-way base stack (no fitted weight) used by exp409's PoE arm.

    Args:
        ctx: canonical gate context.

    Returns:
        Finite (2699, 18) logit matrix.

    Examples::

        >>> frozen_base_logits(cg.context()).shape  # doctest: +SKIP
        (2699, 18)
    """
    z = cg.base_z(ctx)
    return sum(w * z[k] for k, w in cg.BASE_REFERENCE_WEIGHTS.items())


def family_diagnostics(q: np.ndarray, ctx: dict[str, Any]) -> dict[str, Any]:
    """Leak-free family-head diagnostics on the official 2699 rows.

    Args:
        q: (2699, 6) OOF log-posterior in ``FAM_NAMES`` order.
        ctx: canonical gate context.

    Returns:
        Dictionary with OOF, outer0 and per-fold family accuracy / BA.

    Examples::

        >>> ctx = cg.context()  # doctest: +SKIP
        >>> d = family_diagnostics(np.tile([-0.1] * 6, (ctx['N'], 1)), ctx)  # doctest: +SKIP
        >>> 0.0 <= d['family_acc_oof'] <= 1.0  # doctest: +SKIP
        True
    """
    yf = FAM_ID[ctx["y"]]
    pred = q.argmax(1)
    per_fold = {
        int(f): float(accuracy_score(yf[ctx["folds"] == f], pred[ctx["folds"] == f]))
        for f in range(5)
    }
    return {
        "family_acc_oof": float(accuracy_score(yf, pred)),
        "family_ba_oof": float(balanced_accuracy_score(yf, pred)),
        "family_acc_outer0": float(accuracy_score(yf[ctx["m0"]], pred[ctx["m0"]])),
        "family_acc_per_fold": per_fold,
        "family_recall": {
            f: float((pred[yf == i] == i).mean()) for i, f in enumerate(FAM_NAMES)
        },
        "exp409_reference": {"acc": 0.443, "centred_acc": 0.499, "best_F3": 0.002143},
    }


def run_stability(signal_path: Path, name: str, meta_path: Path) -> dict[str, Any]:
    """Run the verbatim tmp/379 stability protocol as a subprocess.

    Args:
        signal_path: (2699,18) candidate npy.
        name: artefact-safe candidate name (prefixed with ``419_``).
        meta_path: atomic destination for the stability JSON.

    Returns:
        Parsed stability report.

    Examples::

        >>> r = run_stability(Path('/tmp/x.npy'), '419_x', Path('/tmp/r.json'))  # doctest: +SKIP
    """
    cmd = [
        str(ROOT / ".venv" / "bin" / "python"),
        str(ROOT / "tmp" / "379_signal_stability.py"),
        "--signal", str(signal_path), "--name", name, "--out", str(meta_path),
    ]
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not meta_path.exists():
        raise RuntimeError(f"stability failed ({proc.returncode}): {proc.stdout[-800:]} {proc.stderr[-800:]}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    """Build both encodings, run all guards/stability checks, persist the report.

    Args:
        argv: CLI args (see module docstring).

    Returns:
        0 on success, 2 on data/gate failure.

    Examples::

        >>> main(['--q', 'assets/outputs/419_family_q_novel_only.npy',
        ...       '--arm', 'novel_only', '--no-stability'])  # doctest: +SKIP
        0
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--q", type=Path, required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--no-stability", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args(argv)
    t0 = time.time()

    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(base["baseline_nm"] - cg.REF) >= 1e-9:
        raise RuntimeError(f"REF drift: {base['baseline_nm']}")
    q = np.load(args.q)
    if q.shape != (ctx["N"], len(FAM_NAMES)) or not np.isfinite(q).all():
        raise ValueError(f"bad family posterior {args.q}: {q.shape}")

    a_tag = f"a{args.alpha:g}".replace(".", "p")
    broadcast_name = f"419_fam_broadcast_{args.arm}"
    poe_name = f"419_fam_poe_{a_tag}_{args.arm}"
    fam = q[:, FAM_ID]
    poe = frozen_base_logits(ctx) + args.alpha * fam
    paths = {
        broadcast_name: atomic_npy(args.out_dir / f"{broadcast_name}.npy", fam),
        poe_name: atomic_npy(args.out_dir / f"{poe_name}.npy", poe),
    }

    report: dict[str, Any] = {
        "experiment": 419,
        "arm": args.arm,
        "q_source": str(args.q),
        "hypothesis": "novel-pool family posterior as a stronger mass-preserving "
        "prior than exp409's PB-115 family head",
        "ref": cg.REF,
        "ref_reproduced": base["baseline_nm"],
        "family": family_diagnostics(q, ctx),
        "encodings": {
            "broadcast": "log q(fam(c)) broadcast inside each family",
            "poe": f"log p_base(c) + {args.alpha:g} * log q(fam(c)), frozen base stack",
        },
        "guards": {},
        "stability": {},
    }
    for name, path in paths.items():
        g = cg.guarded_accept(np.load(path), name, ctx, base)
        report["guards"][name] = g
        print(
            f"{name:34s} F1={g['outer0']:.6f}({g['F1']}) "
            f"F2={g['corr']:.6f}({g['F2']}) F3={g['gain']:+.6f}({g['F3']}) "
            f"gate={g['gate']:.6f} all={g['all_guards_pass']}",
            flush=True,
        )
        if not args.no_stability:
            meta = args.out_dir / f"419_{args.arm}_{name}_stability_meta.json"
            s = run_stability(path, name, meta)
            report["stability"][name] = {
                "guard": s["guard"],
                "winners": s["winners"],
                "blocks_ge_bar": {k: v["blocks_ge_bar"] for k, v in s["combinations"].items()},
                "outer_blocks_ge3of4": {
                    k: v["outer_blocks_ge3of4"] for k, v in s["combinations"].items()
                },
                "stable": {k: v["stable"] for k, v in s["combinations"].items()},
                "canonical_mean": {
                    k: v["blocks"]["canonical_0_15"]["mean"]
                    for k, v in s["combinations"].items()
                },
                "meta": str(meta),
            }
            print(f"  stability winners={s['winners']}", flush=True)
    report["elapsed_s"] = round(time.time() - t0, 1)
    dest = atomic_json(args.out_dir / f"419_gate_{args.arm}.json", report)
    print(f"wrote {dest} in {report['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    try:
        raise SystemExit(main())
    except (cg.GateError, OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
