#!/usr/bin/env python3
"""Pre-declared combos of the Dec-2 forensic/stylometry OOF signals.

None of the three new signals passes F3 standalone, so the combo sweep below
is EXPLORATORY (never a promotion): the §39 precedent shows an F3-failing
signal (q8n_plain, +0.004212 alone) can still add inside pb115+e2. All combos
are declared here before any number is read; nothing is tuned on outer0.

Usage::

    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
        tmp/312_forensic_stylometry_combos.py \
        --out assets/outputs/forensic_stylometry_combo_meta.json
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
TARGET = 0.76861  # §39 fully-confirmed reference (must be strictly exceeded)


def _load(name: str) -> np.ndarray:
    """Load one new OOF matrix and row-z-score it in CLASSES order."""
    path = OUT / f"{name}_oof_logits.npy"
    a = np.asarray(np.load(path), dtype=float)
    if a.shape != (cg.context()["N"], 18) or not np.isfinite(a).all():
        raise ValueError(f"bad OOF matrix {path}")
    return cg.normz(a)


def _module(path: Path, alias: str):
    """Import a numbered tmp script by absolute path (filename not importable)."""
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Reference-free combos (no new candidate) and the same templates WITH each new candidate.
TEMPLATES = {
    "pb115": ["pb115"],
    "pb115+e2": ["pb115", "e2"],
    "pb115+e2+p2x_g1": ["pb115", "e2", "p2x_g1"],
    "pb115+e2+p2x_g1+q8n": ["pb115", "e2", "p2x_g1", "q8n_plain"],
    "pb115+lo+lg+e2+p2x_g1": ["pb115", "lo", "lg", "e2", "p2x_g1"],
    "pb115+lo+lg+e2+p2x_g1+q8n": ["pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain"],
}
NEW = ("forensic", "stylometry", "forensic_stylometry")


def main(argv: list[str] | None = None) -> int:
    """CLI: score all pre-declared templates and persist an atomic JSON report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT / "forensic_stylometry_combo_meta.json")
    args = parser.parse_args(argv)

    ctx = cg.context()
    base = cg.base_z(ctx)
    combo_mod = _module(ROOT / "tmp" / "250_signal_combo.py", "sig_combo")
    cands = combo_mod.load_candidates()
    for name in NEW:
        cands[name] = _load(name)

    report = {
        "target": TARGET,
        "baseline_ref": cg.REF,
        "note": "exploratory only: none of the three new signals passes F3 standalone",
        "reference_templates": {},
        "new_signal_templates": {},
    }
    for label, names in TEMPLATES.items():
        score, folds = cg.gate_nm(dict(base, **{n: cands[n] for n in names}), ctx)
        report["reference_templates"][label] = {
            "signals": names,
            "gate": score,
            "per_fold": folds,
        }
        print(f"REF  {label:34s} gate={score:.9f}", flush=True)
    for new in NEW:
        report["new_signal_templates"][new] = {}
        for label, names in TEMPLATES.items():
            full = names + [new]
            score, folds = cg.gate_nm(dict(base, **{n: cands[n] for n in full}), ctx)
            ref = report["reference_templates"][label]["gate"]
            report["new_signal_templates"][new][label] = {
                "signals": full,
                "gate": score,
                "delta_vs_same_template_without_new": score - ref,
                "beats_target": bool(score > TARGET),
                "per_fold": folds,
            }
            print(
                f"{new:19s} +{label:28s} gate={score:.9f} "
                f"delta={score - ref:+.9f} beats_target={score > TARGET}",
                flush=True,
            )

    winners = [
        f"{new}+{label}"
        for new in NEW
        for label in TEMPLATES
        if report["new_signal_templates"][new][label]["beats_target"]
    ]
    report["any_beats_target"] = bool(winners)
    report["winners"] = winners
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(f"\nany_beats_target={bool(winners)} winners={winners} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
