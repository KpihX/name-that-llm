#!/usr/bin/env python3
"""Pre-declared stability test for a composite of low-correlation PB-115 heads.

Every individual head (pb115, hgb_l15, famspec_center_k100, pb115_mlp,
glm_marginal_0.60) passes F1/F2 and has corr < 0.4 to the base stack. Prior
work tested them one at a time or in triples; this is the first pre-declared
composite of all five, scored under the exact cross-fitted k=2 gate on five
seed blocks and prompt-disjoint outer1-4 on two FRESH blocks. No tuning.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('e', 'tmp/389_lowcorr_ensemble.py')  # doctest: +SKIP
"""

from __future__ import annotations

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
HEADS = ("pb115", "hgb_l15", "famspec_center_k100", "pb115_mlp", "glm")


def load_mod(alias: str, filename: str):
    """Import a numbered tmp experiment module.

    Args:
        alias: stable alias.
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


def main() -> None:
    """Score the pre-declared composite and persist the atomic report.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    r323 = load_mod("r323_389", "323_fresh_stable_gate.py")
    r257 = load_mod("r257_389", "257_pb115_inferred_groups.py")
    r246 = load_mod("r246_389", "246_candidate_multisplit.py")
    ctx = cg.context()
    ref = float(cg.baseline(ctx)["baseline_nm"])
    if abs(ref - REF) >= 1e-9:
        raise RuntimeError(f"REF drift {ref}")
    paths = {
        "pb115": OUT / "pb115_oof_logits.npy",
        "hgb_l15": OUT / "hgb_l15_oof.npy",
        "famspec_center_k100": OUT / "famspec_center_k100_oof.npy",
        "pb115_mlp": OUT / "pb115_mlp_oof.npy",
        "glm": OUT / "glm_marginal_0.60_oof.npy",
    }
    base = cg.base_z(ctx)
    z = dict(base)
    for name in HEADS:
        a = np.load(paths[name])
        z[name] = cg.normz(a)
    combos = {
        "all5": list(HEADS),
        "4_no_mlp": [h for h in HEADS if h != "pb115_mlp"],
        "4_no_glm": [h for h in HEADS if h != "glm"],
        "3_core": ["pb115", "hgb_l15", "famspec_center_k100"],
    }
    report: dict[str, Any] = {
        "heads": list(HEADS),
        "ref": REF,
        "ref_reproduced": ref,
        "pass_bar": r323.PASS_BAR,
        "combos": {},
    }
    for label, names in combos.items():
        Z = {k: z[k] for k in list(base) + names}
        W = r257.crossfit_weights(Z, ctx, fit_rows=None)
        entry: dict[str, Any] = {
            "signals": names,
            "blocks": {
                b: r323.block_summary(r257.score_canonical(W, ctx, ctx["groups"], seeds))
                for b, seeds in r323.SEED_BLOCKS.items()
            },
            "outer": {},
        }
        for fold in r323.OUTER_FOLDS:
            rows = r246.outer_rows(ctx, fold)
            fit_rows = np.setdiff1d(np.arange(ctx["N"]), rows)
            Wo = r257.crossfit_weights(Z, ctx, fit_rows)
            entry["outer"][fold] = {
                b: r246.k2_score_on_rows(Wo, ctx, rows, seed_offset=off, n_draws=16)
                for b, off in r323.OUTER_BLOCKS.items()
            }
        for b in r323.OUTER_BLOCKS:
            vals = [entry["outer"][f][b] for f in r323.OUTER_FOLDS]
            entry[f"outer_{b}"] = {
                "mean": float(np.mean(vals)),
                "npass_4": int(sum(v >= r323.PASS_BAR for v in vals)),
            }
        n_ge = int(sum(entry["blocks"][b]["mean"] >= r323.PASS_BAR for b in r323.SEED_BLOCKS))
        n_out = int(sum(entry[f"outer_{b}"]["npass_4"] >= 3 for b in r323.OUTER_BLOCKS))
        entry.update({"blocks_ge_bar": n_ge, "outer_blocks_ge3of4": n_out, "stable": bool(n_ge >= 4 and n_out >= 2)})
        report["combos"][label] = entry
        print(
            f"{label:10s} canon={entry['blocks']['canonical_0_15']['mean']:.6f} "
            f"fresh8k={entry['blocks']['fresh_8000_8015']['mean']:.6f} "
            f"fresh16k={entry['blocks']['fresh_16000_16015']['mean']:.6f} "
            f"outer8k={entry['outer_fresh_8000_8015']['mean']:.6f}({entry['outer_fresh_8000_8015']['npass_4']}/4) "
            f"stable={entry['stable']}",
            flush=True,
        )
    report["winners"] = [k for k, v in report["combos"].items() if v["stable"]]
    report["elapsed_s"] = round(time.time() - t0, 1)
    dest = OUT / "lowcorr_ensemble_meta.json"
    t = dest.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(dest)
    print(f"WINNERS={report['winners']} -> {dest}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
