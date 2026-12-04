#!/usr/bin/env python3
"""Paired-seed k=2 bootstrap for the 439 label-free reliability variants.

Each variant's direct k=2 argmax BA is compared to ``base_reference`` and to the
declared beta=0 uniform-weight control using the SAME k=2 passage draws (paired
design). This quantifies whether the tiny +0.0018 delta of beta=2.0 is signal or
sampling noise. No labels are used in construction and nothing is promoted.

Examples::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/439_bootstrap_delta.py \
        --seeds 200 --out assets/outputs/439_bootstrap_delta_meta.json

    >>> ctx = cg.context()
    >>> m, a = k2_ba_seeds(cg.base_z(ctx)['TS'], ctx, [0, 1])
    >>> a.shape == (5, 2) and 0 < m < 1
    True
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
N_SEEDS = 200


def atomic_json(path: Path, obj: dict[str, Any]) -> Path:
    """Atomically write JSON via sibling temp file + os.replace.

    Args:
        path: destination path.
        obj: JSON-serializable dict.

    Returns:
        Destination path.

    Examples::

        >>> p = atomic_json(Path('/tmp/439_boot_demo.json'), {'a': 1})
        >>> p.exists()
        True
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)
    return path


def k2_ba_seeds(signal: np.ndarray, ctx: dict[str, Any], seeds: list[int]) -> tuple[float, np.ndarray]:
    """k=2 argmax BA over an explicit seed list, plus per-seed accuracies.

    Args:
        signal: (N, K) decision logits in CLASSES order.
        ctx: canonical gate context.
        seeds: random seeds for ``canonical_gate.sample``.

    Returns:
        Tuple ``(mean_ba, per_fold_seed_acc)``; mean_ba is the mean over all
        fold x seed combinations.

    Examples::

        >>> ctx = cg.context()
        >>> m, a = k2_ba_seeds(cg.base_z(ctx)['TS'], ctx, [0, 1])
        >>> a.shape == (5, 2)
        True
    """
    y, folds = ctx["y"], ctx["folds"]
    acc = np.zeros((5, len(seeds)))
    for f in range(5):
        te = np.where(folds == f)[0]
        logits = np.asarray(signal)[te]
        groups = cg.k2_groups(te, ctx)
        for j, sd in enumerate(seeds):
            s = cg.sample(groups, sd)
            loc = np.array([np.where(te == r)[0][0] for r in s])
            acc[f, j] = balanced_accuracy_score(y[s], logits[loc].argmax(1))
    return float(acc.mean()), acc


def main(argv: list[str] | None = None) -> int:
    """Run the paired bootstrap and persist the meta.

    Args:
        argv: CLI args (``--seeds``, ``--out``).

    Returns:
        Process exit code.

    Examples::

        >>> main(['--seeds', '4', '--out', '/tmp/439_boot_demo.json'])
        0
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--out", type=Path, default=OUT / "439_bootstrap_delta_meta.json")
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

    ctx = cg.context()
    b = cg.baseline(ctx)
    base_k2, base_acc = k2_ba_seeds(b["base_reference"], ctx, list(range(args.seeds)))
    ctrl = np.load(OUT / "439_beta00_oof.npy")
    ctrl_k2, ctrl_acc = k2_ba_seeds(ctrl, ctx, list(range(args.seeds)))

    rng = np.random.default_rng(439)
    meta: dict[str, Any] = {
        "experiment": "439_bootstrap_delta",
        "n_seeds": args.seeds,
        "paired": True,
        "base_reference_k2": base_k2,
        "beta00_control_k2": ctrl_k2,
        "variants": {},
    }
    for vname in sorted(OUT.glob("439_*_oof.npy")):
        name = vname.name.replace("_oof.npy", "")
        cand = np.load(vname)
        k2, acc = k2_ba_seeds(cand, ctx, list(range(args.seeds)))
        d_ref = acc - base_acc  # (5 folds, seeds) paired per fold-seed
        d_ctrl = acc - ctrl_acc
        boot_ref = np.array([rng.choice(d_ref.ravel(), size=d_ref.size, replace=True).mean()
                             for _ in range(400)])
        boot_ctrl = np.array([rng.choice(d_ctrl.ravel(), size=d_ctrl.size, replace=True).mean()
                              for _ in range(400)])
        meta["variants"][name] = {
            "k2": k2,
            "delta_vs_base_reference": k2 - base_k2,
            "delta_vs_beta00_control": k2 - ctrl_k2,
            "ci95_vs_base_reference": [float(np.quantile(boot_ref, 0.025)),
                                       float(np.quantile(boot_ref, 0.975))],
            "ci95_vs_beta00_control": [float(np.quantile(boot_ctrl, 0.025)),
                                       float(np.quantile(boot_ctrl, 0.975))],
        }
        print(f"{name:12s} k2={k2:.6f} dref={k2-base_k2:+.6f} "
              f"dctrl={k2-ctrl_k2:+.6f}", flush=True)
    atomic_json(args.out, meta)
    print(f"WROTE {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    raise SystemExit(main())
