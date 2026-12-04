#!/usr/bin/env python3
"""Prompt-disjoint (outer1-4) check of the best alternative-head combos.

The combos were selected by the in-fold canonical gate (§45) BEFORE this check;
no outer-fold result is used to choose or tune a combo. Weights are fit on the
union of the other four prompt folds and scored with fresh seeds 8000+ exactly
as in ``tmp/251_combo_multisplit.py`` (reused, not re-implemented).

Usage::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      .venv/bin/python tmp/309_pb115_alt_heads_multisplit.py \
      --out assets/outputs/pb115_alt_heads_multisplit_meta.json

Examples (API)::

    >>> COMBOS['best_in_fold'][:2]
    ['pb115', 'lo']
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import importlib.util  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
# Selected by in-fold gate rank only (top five + the two reference templates).
COMBOS: dict[str, list[str]] = {
    "best_in_fold": ["pb115", "lo", "lg", "e2", "p2x_g1", "hgb_l15", "famspec"],
    "second_in_fold": ["pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain", "hgb_l15"],
    "third_in_fold": ["pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain", "famspec", "hgb_l31"],
    "fourth_in_fold": ["pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain", "svc_cal"],
    "fifth_in_fold": ["pb115", "e2", "p2x_g1", "hgb_l15"],
    "ref_T3": ["pb115", "lo", "lg", "e2", "p2x_g1"],
    "ref_T4": ["pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain"],
}


def _load_local(name: str, filename: str) -> object:
    """Import a numbered tmp/ script with a non-identifier filename."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "tmp" / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {filename}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> int:
    """CLI: score the pre-selected combos on four prompt-disjoint outer folds."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT / "pb115_alt_heads_multisplit_meta.json")
    args = parser.parse_args(argv)

    ms = _load_local("ms", "246_candidate_multisplit.py")
    sc = _load_local("sc", "250_signal_combo.py")
    m251 = _load_local("m251", "251_combo_multisplit.py")
    heads = _load_local("heads", "308_pb115_alt_heads_combos.py")
    ctx = cg.context()
    base = cg.base_z(ctx)
    cands = sc.load_candidates()
    cands.update(heads.load_heads())  # type: ignore[attr-defined]

    report: dict[str, object] = {
        "protocol": "prompt_disjoint_outer1to4_k2_plain_argmax_fresh_seeds_8000",
        "selection": "combos selected by in-fold gate rank, not by these outer-fold scores",
        "baseline_ref": cg.REF,
        "combos": {},
    }
    for label, names in COMBOS.items():
        result = m251.evaluate(cands, names, ctx, base)  # type: ignore[attr-defined]
        report["combos"][label] = {"signals": names, **result}  # type: ignore[index]
        print(
            f"{label:18s} mean={result['mean']:.6f} min={result['min']:.6f} "
            f"npass={result['npass']}/4",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(f"{args.out.stem}.atomic.json")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(f"WROTE {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
