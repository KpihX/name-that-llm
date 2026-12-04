#!/usr/bin/env python3
"""Guards and pre-declared combinations for the cross-fitted sibling-gating signal.

Reuses ``scripts/canonical_gate.py`` and ``tmp/250_signal_combo.py`` verbatim. All
combos are fixed in advance; nothing is selected on outer0. Writes an atomic meta
JSON to assets/outputs/sibling_gate_combos_meta.json. No Kaggle action.

Usage::

    .venv/bin/python tmp/254_sibling_gate_combos.py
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
LEDGER_CV = 0.766704  # current BASELINE cv, docs/SUBMISSIONS.md §39


def _load_local(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tmp" / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sc = _load_local("sc250", "250_signal_combo.py")


def combos() -> dict[str, list[str]]:
    """Pre-declared candidate subsets over the 12-signal base."""
    return {
        "base12": [],
        "pb115": ["pb115"],
        "pb115+e2": ["pb115", "e2"],
        "pb115+e2+p2x_g1": ["pb115", "e2", "p2x_g1"],
        "pb115+e2+p2x_g1+sib": ["pb115", "e2", "p2x_g1", "sib"],
        "pb115+e2+p2x_g1+sib_resid": ["pb115", "e2", "p2x_g1", "sib_resid"],
        "pb115+lo+lg+e2+p2x_g1": ["pb115", "lo", "lg", "e2", "p2x_g1"],
        "pb115+lo+lg+e2+p2x_g1+sib": ["pb115", "lo", "lg", "e2", "p2x_g1", "sib"],
        "pb115+lo+lg+e2+p2x_g1+sib_resid": ["pb115", "lo", "lg", "e2", "p2x_g1", "sib_resid"],
        "pb115+lo+lg+e2+p2x_g1+q8n+sib": ["pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain", "sib"],
        "pb115+lo+lg+e2+p2x_g1+q8n+sib_resid": [
            "pb115",
            "lo",
            "lg",
            "e2",
            "p2x_g1",
            "q8n_plain",
            "sib_resid",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="run only these pre-declared labels (resume-friendly)",
    )
    args = ap.parse_args(argv)
    ctx = cg.context()
    base = cg.base_z(ctx)
    cands = sc.load_candidates()
    cands["sib"] = cg.normz(np.load(OUT / "sibling_gating_oof.npy"))
    cands["sib_resid"] = cg.normz(np.load(OUT / "sibling_gating_residual_oof.npy"))
    report_path = OUT / "sibling_gate_combos_meta.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
    else:
        report = {
            "protocol": "canonical k=2 cross-fitted gate, TS pinned 0.45, 16 draws/fold",
            "ref": cg.REF,
            "ledger_baseline_cv": LEDGER_CV,
            "guards": {},
            "combos": {},
        }
    if not report["guards"]:
        full = cg.baseline(ctx)
        for name in ("sib", "sib_resid"):
            raw = np.load(
                OUT
                / ("sibling_gating_oof.npy" if name == "sib" else "sibling_gating_residual_oof.npy")
            )
            report["guards"][name] = cg.guarded_accept(raw, name, ctx, full)
            g = report["guards"][name]
            print(
                f"GUARD {name:9s} F1={g['outer0']:.6f} F2={g['corr']:.6f} "
                f"F3={g['gain']:+.6f} gate={g['gate']:.6f} pass={g['all_guards_pass']}",
                flush=True,
            )

    for label, names in combos().items():
        if label in report["combos"]:
            print(f"SKIP {label} (already computed)", flush=True)
            continue
        score, folds = cg.gate_nm({**base, **{n: cands[n] for n in names}}, ctx)
        report["combos"][label] = {
            "signals": names,
            "gate": score,
            "gain_vs_ref": score - cg.REF,
            "beats_ledger_baseline": bool(score > LEDGER_CV),
            "per_fold": folds,
        }
        print(
            f"{label:40s} gate={score:.6f} gain={score - cg.REF:+.6f} "
            f"beats_ledger={score > LEDGER_CV}",
            flush=True,
        )
        # Persist incrementally so an interrupted run keeps its results.
        t = report_path.with_suffix(".json.tmp")
        t.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        t.replace(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
