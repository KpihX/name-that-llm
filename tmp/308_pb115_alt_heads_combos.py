#!/usr/bin/env python3
"""Pre-declared canonical combinations of alternative PB-115 heads.

All six heads pass the F1 (outer0 < 0.75) and F2 (corr < 0.88) eligibility
checks, so the following combinations were declared BEFORE any gate was
computed. The five templates are the exact §39 / §44 verified PB115 recipes:

``T1`` = pb115
``T2`` = pb115 + e2 + p2x_g1               (all-provenance subset)
``T3`` = pb115 + lo + lg + e2 + p2x_g1     (ledger BASELINE cv 0.766704)
``T4`` = pb115 + lo + lg + e2 + p2x_g1 + q8n_plain   (best 0.768610)
``T5`` = pb115 + e2 + p2x_g1 + q8n_plain   (all-provenance + q8n)

For each head h: T1..T5 + h (30 gates), plus four pre-declared pairs of the
two strongest standalone heads (famspec + hgb_l31 / hgb_l15) on T2/T3/T4.
No outer0 tuning, no weight selection on an evaluated fold: every score is the
canonical ``cg.gate_nm`` protocol (TS pinned 0.45, 4 Nelder-Mead restarts,
16 k=2 draws per fold, weights fit on 4 folds and scored on the 5th).

Usage::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      .venv/bin/python tmp/308_pb115_alt_heads_combos.py \
      --out assets/outputs/pb115_alt_heads_combo_meta.json

Examples (API)::

    >>> TEMPLATES['T1']
    ['pb115']
    >>> len(COMBOS)
    34
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
HEADS = ("hgb_l15", "hgb_l31", "et500", "svc_cal", "rbf_pca", "famspec")
TEMPLATES: dict[str, list[str]] = {
    "T1": ["pb115"],
    "T2": ["pb115", "e2", "p2x_g1"],
    "T3": ["pb115", "lo", "lg", "e2", "p2x_g1"],
    "T4": ["pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain"],
    "T5": ["pb115", "e2", "p2x_g1", "q8n_plain"],
}
PAIRS: dict[str, list[str]] = {
    "T2+famspec+hgb_l31": ["pb115", "e2", "p2x_g1", "famspec", "hgb_l31"],
    "T3+famspec+hgb_l31": ["pb115", "lo", "lg", "e2", "p2x_g1", "famspec", "hgb_l31"],
    "T4+famspec+hgb_l31": ["pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain", "famspec", "hgb_l31"],
    "T3+hgb_l15+famspec": ["pb115", "lo", "lg", "e2", "p2x_g1", "hgb_l15", "famspec"],
}
COMBOS: dict[str, list[str]] = {
    f"{tid}+{h}": [*names, h] for tid, names in TEMPLATES.items() for h in HEADS
}
COMBOS.update(PAIRS)
BEST_IN_FOLD = 0.768610197667  # §39 verified in-fold reference to beat
LEDGER_BASELINE = 0.766704  # submission-ready config from §39


def _load_module(name: str, rel: str) -> object:
    """Load a numeric-filename helper module from tmp/ via importlib."""
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {rel}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_heads() -> dict[str, np.ndarray]:
    """Load the six alternative PF-115 heads as z-scored CLASSES-order signals.

    Returns:
        Dict mapping head name to a finite ``(2699, 18)`` z-scored matrix.

    Examples::

        >>> h = load_heads()
        >>> sorted(h)
        ['et500', 'famspec', 'hgb_l15', 'hgb_l31', 'rbf_pca', 'svc_cal']
    """
    m250 = _load_module("signal_combo", "tmp/250_signal_combo.py")
    return {h: m250._as_z(OUT / f"{h}_oof.npy") for h in HEADS}


def main(argv: list[str] | None = None) -> int:
    """CLI: score every pre-declared combo and write an atomic JSON report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT / "pb115_alt_heads_combo_meta.json")
    args = parser.parse_args(argv)

    ctx = cg.context()
    base = cg.base_z(ctx)
    cands = _load_module("signal_combo", "tmp/250_signal_combo.py").load_candidates()
    cands.update(load_heads())
    entries: dict[str, list[str]] = {
        "base12": [],
        **{f"{t}_ref": names for t, names in TEMPLATES.items()},
        **COMBOS,
    }
    report: dict[str, dict[str, object]] = {}
    for label, names in entries.items():
        z = dict(base)
        for key in names:
            z[key] = cands[key]
        score, folds = cg.gate_nm(z, ctx)
        report[label] = {
            "signals": names,
            "gate": score,
            "gain_vs_ref": score - cg.REF,
            "gain_vs_best_in_fold": score - BEST_IN_FOLD,
            "beats_best_in_fold": bool(score > BEST_IN_FOLD),
            "beats_ledger_baseline": bool(score > LEDGER_BASELINE),
            "per_fold": folds,
        }
        print(
            f"{label:26s} gate={score:.9f} vs_best={score - BEST_IN_FOLD:+.9f} "
            f"beats={score > BEST_IN_FOLD}",
            flush=True,
        )

    guards = {}
    for h in HEADS:
        guards[h] = json.loads((OUT / f"canonical_gate_{h}.json").read_text())["guard"]
    payload = {
        "reference": cg.REF,
        "best_in_fold": BEST_IN_FOLD,
        "ledger_baseline_cv": LEDGER_BASELINE,
        "protocol": "canonical gate_nm, prompt-grouped k=2 cross-fitted, no outer0 tuning",
        "guards": guards,
        "gates": report,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(f"{args.out.stem}.atomic.json")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(f"WROTE {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
