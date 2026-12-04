#!/usr/bin/env python3
"""Fresh-seed + prompt-disjoint validation of the PB-115 MLP combo (tmp/373/374).

The in-fold canonical gate showed gains of +0.008..+0.011 when the fold-held
PB-115 MLP head is added to the standard templates. This script applies the
project's strict stability bar (STATE §62/§65): in-fold mean >= 0.765 on >= 4
of 5 seed blocks AND >= 3/4 prompt-disjoint outer folds >= 0.765 on >= 2
independent FRESH blocks. All combos are fixed here before any score; no
weight/seed/outer0 tuning, no test data, light local CPU only.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('v', 'tmp/375_pb115_mlp_validate.py')  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tmp"))
sys.path.insert(0, str(ROOT / "scripts"))

import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
REF = 0.7436545527933395


def load_mod(alias: str, filename: str):
    """Import a numbered tmp script by file path.

    Args:
        alias: stable module alias.
        filename: file name under tmp/.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('r323', '323_fresh_stable_gate.py')  # doctest: +SKIP
        >>> m.PASS_BAR  # doctest: +SKIP
        0.765
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    if spec is None or spec.loader is None:
        raise ImportError(filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


COMBOS = {
    "T2_pb115_e2_mlp": ["pb115", "e2", "mlp"],
    "T3_confirmed_mlp": ["pb115", "e2", "p2x_g1", "mlp"],
    "T4_full_mlp": ["pb115", "lo", "lg", "e2", "p2x_g1", "mlp"],
    "T5_full_q8n_mlp": ["pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain", "mlp"],
}


def main() -> None:
    """Score all pre-declared combos and persist the atomic stability report.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    r323 = load_mod("r323_for_375", "323_fresh_stable_gate.py")
    sc = load_mod("sc_for_375", "250_signal_combo.py")
    r257 = load_mod("r257_for_375", "257_pb115_inferred_groups.py")
    r246 = load_mod("r246_for_375", "246_candidate_multisplit.py")

    ctx = cg.context()
    ref = float(cg.baseline(ctx)["baseline_nm"])
    if abs(ref - REF) >= 1e-9:
        raise RuntimeError(f"REF drift: {ref} != {REF}")
    base, cands = cg.base_z(ctx), sc.load_candidates()
    cands["mlp"] = cg.normz(np.load(OUT / "pb115_mlp_oof.npy"))
    for name, arr in cands.items():
        if arr.shape != (ctx["N"], cg.K) or not np.isfinite(arr).all():
            raise RuntimeError(f"bad candidate {name}: {arr.shape}")

    report: dict[str, Any] = {
        "protocol": "predeclared_mlp_combos_exact_gate_nm_k2_infold_5_blocks_outer_2_fresh",
        "baseline_ref": REF,
        "baseline_reproduced": ref,
        "pass_bar": r323.PASS_BAR,
        "seed_blocks": {k: [v[0], v[-1]] for k, v in r323.SEED_BLOCKS.items()},
        "outer_blocks": {k: [v, v + 15] for k, v in r323.OUTER_BLOCKS.items()},
        "combinations": {},
    }

    for label, names in COMBOS.items():
        z = dict(base)
        for n in names:
            z[n] = cands[n]
        entry: dict[str, Any] = {"signals": names}
        W = r257.crossfit_weights(z, ctx, fit_rows=None)
        for block, seeds in r323.SEED_BLOCKS.items():
            entry[block] = r323.block_summary(r257.score_canonical(W, ctx, ctx["groups"], seeds))
        outer: dict[str, Any] = {}
        for fold in r323.OUTER_FOLDS:
            rows = r246.outer_rows(ctx, fold)
            fit_rows = np.setdiff1d(np.arange(ctx["N"]), rows)
            W_out = r257.crossfit_weights(z, ctx, fit_rows)
            outer[fold] = {
                "n_rows": int(len(rows)),
                **{
                    b: r246.k2_score_on_rows(W_out, ctx, rows, seed_offset=off, n_draws=16)
                    for b, off in r323.OUTER_BLOCKS.items()
                },
            }
        entry["outer_folds"] = outer
        for b in r323.OUTER_BLOCKS:
            vals = [outer[f][b] for f in r323.OUTER_FOLDS]
            entry[f"outer_{b}"] = {
                "mean": float(np.mean(vals)),
                "min": float(np.min(vals)),
                "npass_4": int(sum(v >= r323.PASS_BAR for v in vals)),
                "per_fold": {f: outer[f][b] for f in r323.OUTER_FOLDS},
            }
        n_ge = int(sum(entry[b]["mean"] >= r323.PASS_BAR for b in r323.SEED_BLOCKS))
        n_fresh = int(
            sum(entry[b]["mean"] >= r323.PASS_BAR for b in r323.SEED_BLOCKS if b.startswith("fresh_"))
        )
        n_outer = int(sum(entry[f"outer_{b}"]["npass_4"] >= 3 for b in r323.OUTER_BLOCKS))
        entry.update(
            {
                "blocks_ge_bar": n_ge,
                "fresh_blocks_ge_bar": n_fresh,
                "outer_blocks_ge3of4": n_outer,
                "stable_rule_pass": bool(n_ge >= 4 and n_outer >= 2),
            }
        )
        report["combinations"][label] = entry
        print(
            f"{label}: infold " + " ".join(f"{entry[b]['mean']:.6f}" for b in r323.SEED_BLOCKS)
            + f" | outer8k {entry['outer_fresh_8000_8015']['mean']:.6f} "
            f"({entry['outer_fresh_8000_8015']['npass_4']}/4) "
            f"| outer16k {entry['outer_fresh_16000_16015']['mean']:.6f} "
            f"({entry['outer_fresh_16000_16015']['npass_4']}/4) stable={entry['stable_rule_pass']}",
            flush=True,
        )

    report["elapsed_s"] = round(time.time() - t0, 1)
    report["winners"] = [k for k, v in report["combinations"].items() if v["stable_rule_pass"]]
    dest = OUT / "pb115_mlp_validate_meta.json"
    t = dest.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(dest)
    print(f"WINNERS={report['winners']} elapsed={report['elapsed_s']}s -> {dest}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
