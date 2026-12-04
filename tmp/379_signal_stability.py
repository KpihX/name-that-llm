#!/usr/bin/env python3
"""Generic fresh-seed + prompt-disjoint stability check for a new (2699,18) signal.

Reuses the exact canonical cross-fitted ``gate_nm`` machinery (tmp/257, tmp/246,
tmp/323) and tests the new signal standalone and inside pre-declared PB-115
templates. No tuning, no outer0 use, no test data. Light local CPU only.

Usage::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/379_signal_stability.py \
        --signal assets/outputs/qwen3emb06b_oof.npy --name qwen3emb

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('s', 'tmp/379_signal_stability.py')  # doctest: +SKIP
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
REF = 0.7436545527933395


def load_mod(alias: str, filename: str):
    """Import a numbered tmp script under a stable alias.

    Args:
        alias: module alias.
        filename: file name under tmp/.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('r323', '323_fresh_stable_gate.py')  # doctest: +SKIP
        >>> m.PASS_BAR  # doctest: +SKIP
        0.765
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    if spec is None or spec.loader is None:
        raise ImportError(filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> int:
    """Score the new signal and persist the atomic stability report.

    Args:
        argv: CLI args with ``--signal`` and ``--name``.

    Returns:
        Process exit code (0 on success).

    Examples::

        >>> main(['--signal', 'assets/outputs/x.npy', '--name', 'x'])  # doctest: +SKIP
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--signal", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    t0 = time.time()

    r323 = load_mod("r323_379", "323_fresh_stable_gate.py")
    sc = load_mod("sc_379", "250_signal_combo.py")
    r257 = load_mod("r257_379", "257_pb115_inferred_groups.py")
    r246 = load_mod("r246_379", "246_candidate_multisplit.py")

    ctx = cg.context()
    ref = float(cg.baseline(ctx)["baseline_nm"])
    if abs(ref - REF) >= 1e-9:
        raise RuntimeError(f"REF drift: {ref}")
    arr = np.load(args.signal)
    if arr.shape != (ctx["N"], cg.K) or not np.isfinite(arr).all():
        raise RuntimeError(f"bad signal {args.signal}: {arr.shape}")
    guard = cg.guarded_accept(arr, args.name)
    base, cands = cg.base_z(ctx), sc.load_candidates()
    cands[args.name] = cg.normz(arr)

    combos = {
        "standalone_in_base": [args.name],
        "pb115_new": ["pb115", args.name],
        "pb115_e2_new": ["pb115", "e2", args.name],
        "pb115_e2_p2x_new": ["pb115", "e2", "p2x_g1", args.name],
        "full_new": ["pb115", "lo", "lg", "e2", "p2x_g1", args.name],
    }
    report: dict[str, Any] = {
        "signal": args.name,
        "source": str(args.signal),
        "ref": REF,
        "ref_reproduced": ref,
        "pass_bar": r323.PASS_BAR,
        "guard": guard,
        "seed_blocks": {k: [v[0], v[-1]] for k, v in r323.SEED_BLOCKS.items()},
        "combinations": {},
    }
    for label, names in combos.items():
        z = dict(base)
        for n in names:
            z[n] = cands[n]
        W = r257.crossfit_weights(z, ctx, fit_rows=None)
        entry: dict[str, Any] = {
            "signals": names,
            "blocks": {
                b: r323.block_summary(r257.score_canonical(W, ctx, ctx["groups"], seeds))
                for b, seeds in r323.SEED_BLOCKS.items()
            },
        }
        outer: dict[str, Any] = {}
        for fold in r323.OUTER_FOLDS:
            rows = r246.outer_rows(ctx, fold)
            fit_rows = np.setdiff1d(np.arange(ctx["N"]), rows)
            Wo = r257.crossfit_weights(z, ctx, fit_rows)
            outer[fold] = {
                b: r246.k2_score_on_rows(Wo, ctx, rows, seed_offset=off, n_draws=16)
                for b, off in r323.OUTER_BLOCKS.items()
            }
        entry["outer"] = outer
        for b in r323.OUTER_BLOCKS:
            vals = [outer[f][b] for f in r323.OUTER_FOLDS]
            entry[f"outer_{b}"] = {
                "mean": float(np.mean(vals)),
                "npass_4": int(sum(v >= r323.PASS_BAR for v in vals)),
            }
        n_ge = int(sum(entry["blocks"][b]["mean"] >= r323.PASS_BAR for b in r323.SEED_BLOCKS))
        n_out = int(sum(entry[f"outer_{b}"]["npass_4"] >= 3 for b in r323.OUTER_BLOCKS))
        entry.update(
            {
                "blocks_ge_bar": n_ge,
                "outer_blocks_ge3of4": n_out,
                "stable": bool(n_ge >= 4 and n_out >= 2),
            }
        )
        report["combinations"][label] = entry
        print(
            f"{label:20s} canon={entry['blocks']['canonical_0_15']['mean']:.6f} "
            f"fresh8k={entry['blocks']['fresh_8000_8015']['mean']:.6f} "
            f"fresh16k={entry['blocks']['fresh_16000_16015']['mean']:.6f} "
            f"outer8k={entry['outer_fresh_8000_8015']['mean']:.6f}({entry['outer_fresh_8000_8015']['npass_4']}/4) "
            f"stable={entry['stable']}",
            flush=True,
        )
    report["winners"] = [k for k, v in report["combinations"].items() if v["stable"]]
    report["elapsed_s"] = round(time.time() - t0, 1)
    dest = args.out or OUT / f"{args.name}_stability_meta.json"
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(dest)
    print(f"WINNERS={report['winners']} -> {dest}", flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    raise SystemExit(main())
