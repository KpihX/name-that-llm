#!/usr/bin/env python3
"""Consolidate the 420 grouped-vs-flat gate/stability reports into one verdict.

PURPOSE
-------
Reads the atomic per-arm reports produced by tmp/420_eval_local.sh (canonical
k=2 cross-fitted gate + 379 fresh-seed/outer1-4 stability) and writes a single
atomic, honest verdict. Promotion is allowed ONLY if a grouped arm passes all
three guards F1/F2/F3 AND its stability report marks a pre-declared combination
stable. No tuning, no silent success, no Kaggle write.

ARGS
----
    --out   destination JSON (default assets/outputs/420_final_report.json)

RETURN
------
    Writes the consolidated report; prints the one-line verdict. Exit 0 on
    success, 2 if any required input report is missing.

EXAMPLES
--------
    >>> import json  # doctest: +SKIP
    >>> r = build(Path('assets/outputs'))  # doctest: +SKIP
    >>> r['verdict']  # doctest: +SKIP
    'NO_PROMOTION'
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
ARMS = ("grouped_k2", "flat_k2", "grouped_k3", "flat_k3")
GROUPED = ("grouped_k2", "grouped_k3")


def _load(path: Path) -> dict[str, Any]:
    """Load one JSON report, raising a clear error if absent."""
    if not path.exists():
        raise FileNotFoundError(str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(dest: Path, obj: dict[str, Any]) -> None:
    """Atomically persist a JSON object (temp file + os.replace)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dest)


def build(out_dir: Path = OUT) -> dict[str, Any]:
    """Build the consolidated verdict from per-arm gate + stability reports.

    Args:
        out_dir: directory holding the 420_* atomic reports.

    Returns:
        Dict with per-arm guard rows, grouped-vs-flat deltas, stability summary
        and the final ``verdict`` string.

    Examples::

        >>> r = build(Path('/tmp/reports'))  # doctest: +SKIP
        >>> r['verdict'] in {'PROMOTE', 'NO_PROMOTION'}  # doctest: +SKIP
        True
    """
    gates: dict[str, Any] = {}
    for arm in ARMS:
        gates[arm] = _load(out_dir / f"420_{arm}_gate.json").get("guard", {})
    stab: dict[str, Any] = {}
    for arm in GROUPED:
        p = out_dir / f"420_{arm}_stability_meta.json"
        stab[arm] = _load(p) if p.exists() else {}

    deltas: dict[str, Any] = {}
    for g, f in (("grouped_k2", "flat_k2"), ("grouped_k3", "flat_k3")):
        gq, fq = gates[g], gates[f]
        deltas[f"{g}_minus_{f}"] = {
            "outer0_acc_delta": (gq.get("outer0", 0.0) - fq.get("outer0", 0.0)),
            "corr_delta": (gq.get("corr", 0.0) - fq.get("corr", 0.0)),
            "gate_gain_delta": (gq.get("gain", 0.0) - fq.get("gain", 0.0)),
        }

    promotable: list[str] = []
    for arm in GROUPED:
        q = gates[arm]
        s = stab.get(arm, {})
        stable_combos = [k for k, v in s.get("combinations", {}).items() if v.get("stable")]
        if q.get("all_guards_pass") and stable_combos:
            promotable.append(arm)
    verdict = "PROMOTE" if promotable else "NO_PROMOTION"
    return {
        "experiment": "420_grouped_novel_oof",
        "gate_ref": 0.7436545527933395,
        "guards": gates,
        "grouped_vs_flat_deltas": deltas,
        "stability": {
            arm: {
                "guard": s.get("guard", {}),
                "winners": s.get("winners", []),
                "pass_bar": s.get("pass_bar"),
                "combinations": {
                    k: {
                        "stable": v.get("stable"),
                        "blocks_ge_bar": v.get("blocks_ge_bar"),
                        "outer_blocks_ge3of4": v.get("outer_blocks_ge3of4"),
                        "canon_mean": v.get("blocks", {}).get("canonical_0_15", {}).get("mean"),
                        "outer8k_mean": v.get("outer_fresh_8000_8015", {}).get("mean"),
                    }
                    for k, v in s.get("combinations", {}).items()
                },
            }
            for arm, s in stab.items()
        },
        "promotable": promotable,
        "verdict": verdict,
        "honest_note": (
            "A guard pass alone is not promotion: stability across fresh-seed "
            "blocks and outer1-4 is mandatory. Flat arm is the row-count-matched "
            "control; only a positive grouped-vs-flat gain is attributable to "
            "deployment-matched prompt grouping."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI: write the atomic consolidated 420 verdict report."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT / "420_final_report.json")
    args = ap.parse_args(argv)
    try:
        report = build(OUT)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=__import__("sys").stderr)
        return 2
    atomic_json(args.out, report)
    print(f"VERDICT={report['verdict']} promotable={report['promotable']} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
