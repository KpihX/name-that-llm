#!/usr/bin/env python3
"""Pre-declared stability test for a stack of all completed encoder families.

Qwen3Emb, BGE-base, MiniLM and DistilBERT each pass F1/F2 but fail F3 alone
(corr ~0.82 to base). This is the first test of their COMBINED cross-fitted
signal — four independent GPU-trained families averaged into one direction.
Exact k=2 gate, five seed blocks + outer1-4 on two FRESH blocks, no tuning.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('m', 'tmp/392_multibackbone_stack.py')  # doctest: +SKIP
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
FAMILIES = {
    "qwen3emb": "qwen3emb06b_oof.npy",
    "bge": "bge_base_oof.npy",
    "minilm": "minilm_oof.npy",
    "distil": "distil_oof.npy",
}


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
    """Score the multi-backbone composite and persist its atomic report.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    r323 = load_mod("r323_392", "323_fresh_stable_gate.py")
    r257 = load_mod("r257_392", "257_pb115_inferred_groups.py")
    r246 = load_mod("r246_392", "246_candidate_multisplit.py")
    ctx = cg.context()
    ref = float(cg.baseline(ctx)["baseline_nm"])
    if abs(ref - REF) >= 1e-9:
        raise RuntimeError(f"REF drift {ref}")
    base = cg.base_z(ctx)
    z = dict(base)
    for name, fn in FAMILIES.items():
        a = np.load(OUT / fn)
        z[name] = cg.normz(a)
    combos = {
        "4_families": list(FAMILIES),
        "qwen_bge": ["qwen3emb", "bge"],
        "minilm_distil": ["minilm", "distil"],
    }
    report: dict[str, Any] = {"ref": REF, "ref_reproduced": ref, "pass_bar": r323.PASS_BAR, "combos": {}}
    for label, names in combos.items():
        Z = {k: z[k] for k in list(base) + names}
        W = r257.crossfit_weights(Z, ctx, fit_rows=None)
        entry: dict[str, Any] = {
            "blocks": {
                b: r323.block_summary(r257.score_canonical(W, ctx, ctx["groups"], seeds))
                for b, seeds in r323.SEED_BLOCKS.items()
            },
            "outer": {},
        }
        for fold in r323.OUTER_FOLDS:
            rows = r246.outer_rows(ctx, fold)
            Wo = r257.crossfit_weights(Z, ctx, fit_rows=np.setdiff1d(np.arange(ctx["N"]), rows))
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
        n_in = int(sum(entry["blocks"][b]["mean"] >= r323.PASS_BAR for b in r323.SEED_BLOCKS))
        n_out = int(sum(entry[f"outer_{b}"]["npass_4"] >= 3 for b in r323.OUTER_BLOCKS))
        entry.update({"blocks_ge_bar": n_in, "outer_blocks_ge3of4": n_out, "stable": bool(n_in >= 4 and n_out >= 2)})
        report["combos"][label] = entry
        print(
            f"{label:15s} canon={entry['blocks']['canonical_0_15']['mean']:.6f} "
            f"fresh8k={entry['blocks']['fresh_8000_8015']['mean']:.6f} "
            f"outer8k={entry['outer_fresh_8000_8015']['mean']:.6f}({entry['outer_fresh_8000_8015']['npass_4']}/4) "
            f"stable={entry['stable']}",
            flush=True,
        )
    report["winners"] = [k for k, v in report["combos"].items() if v["stable"]]
    report["elapsed_s"] = round(time.time() - t0, 1)
    dest = OUT / "multibackbone_stack_meta.json"
    t = dest.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(dest)
    print(f"WINNERS={report['winners']} -> {dest}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
