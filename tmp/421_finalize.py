#!/usr/bin/env python3
"""Compile the 421 centered-vs-uncentered gate/stability reports into one verdict.

PURPOSE
-------
Reads the two ``canonical_gate`` JSON reports and the two ``379_signal_stability``
reports produced from ``421_centered_oof.npy`` / ``421_uncentered_oof.npy``,
computes the centering-attributable deltas, and writes a single atomic verdict
artifact. This script performs NO evaluation tuning: every threshold it reports
is the pre-declared canonical F1 (<0.75), F2 (<0.88), F3 (>+0.005) and the
pre-declared 379 stability rule (5 seed blocks + outer1-4).

ARGS
----
  --centered-gate    gate JSON for the centered arm
  --uncentered-gate  gate JSON for the uncentered control
  --centered-stab    stability JSON for the centered arm (optional)
  --uncentered-stab  stability JSON for the uncentered control (optional)
  --out              verdict artifact destination
                     (default assets/outputs/421_final_verdict.json)

RETURN
------
Writes the atomic verdict JSON and prints a compact summary. The verdict is
``supported`` only when the centered arm passes all three canonical guards,
has STRICTLY lower correlation and STRICTLY higher gate than the uncentered
control, and has at least one pre-declared stable 379 combination.

EXAMPLES
--------
    .venv/bin/python tmp/421_finalize.py \\
      --centered-gate assets/outputs/421_centered_gate.json \\
      --uncentered-gate assets/outputs/421_uncentered_gate.json

    .venv/bin/python tmp/421_finalize.py --out assets/outputs/421_verdict.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON report, raising a clear error on a missing file.

    Examples::

        >>> load_json(Path('/tmp/nope.json'))  # doctest: +SKIP
    """
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(dest: Path, obj: dict[str, Any]) -> None:
    """Atomically persist a JSON object.

    Examples::

        >>> atomic_json(Path('/tmp/x.json'), {'ok': True})  # doctest: +SKIP
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".json.tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    temp.replace(dest)


def main(argv: list[str] | None = None) -> int:
    """Build and persist the combined verdict.

    Args:
        argv: optional CLI args (see module docstring).

    Returns:
        0 on success, 2 on a missing/invalid input.

    Examples::

        >>> main([])  # doctest: +SKIP
        0
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--centered-gate", type=Path, default=OUT / "421_centered_gate.json")
    ap.add_argument("--uncentered-gate", type=Path, default=OUT / "421_uncentered_gate.json")
    ap.add_argument("--centered-stab", type=Path, default=OUT / "421_centered_stability_meta.json")
    ap.add_argument("--uncentered-stab", type=Path, default=OUT / "421_uncentered_stability_meta.json")
    ap.add_argument("--out", type=Path, default=OUT / "421_final_verdict.json")
    args = ap.parse_args(argv)

    try:
        gc = load_json(args.centered_gate)
        gu = load_json(args.uncentered_gate)
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    hc, hu = gc.get("guard", {}), gu.get("guard", {})
    if not hc or not hu:
        print("ERROR: gate reports lack 'guard' block", file=sys.stderr)
        return 2

    sc = load_json(args.centered_stab) if args.centered_stab.is_file() else {}
    su = load_json(args.uncentered_stab) if args.uncentered_stab.is_file() else {}
    winners_c = sc.get("winners", [])
    winners_u = su.get("winners", [])

    delta_corr = float(hu["corr"] - hc["corr"])
    delta_gain = float(hc["gain"] - hu["gain"])
    reasons: list[str] = []
    if not hc.get("all_guards_pass"):
        reasons.append("centered arm fails >=1 canonical guard (F1/F2/F3)")
    if not (hc["corr"] < hu["corr"]):
        reasons.append("centered correlation not strictly lower than uncentered control")
    if not (hc["gate"] > hu["gate"]):
        reasons.append("centered gate not strictly higher than uncentered control")
    if not winners_c:
        reasons.append("no pre-declared 379 stability winner for the centered arm")
    supported = not reasons

    verdict: dict[str, Any] = {
        "experiment": "421_novel_center_k100",
        "claim": (
            "label-free group centering of the novel-pool TF-IDF signal produces "
            "orthogonality and a guard-passing F3"
        ),
        "canonical_ref": gc.get("reference"),
        "baseline_reproduced": bool(
            abs(float(gc.get("baseline_nm", -1)) - float(gc.get("reference", -2))) < 1e-9
        ),
        "centered": {k: hc.get(k) for k in ("outer0", "corr", "gate", "gain", "F1", "F2", "F3", "all_guards_pass")},
        "uncentered_control": {k: hu.get(k) for k in ("outer0", "corr", "gate", "gain", "F1", "F2", "F3", "all_guards_pass")},
        "centering_attributable": {
            "corr_reduction_uncentered_minus_centered": delta_corr,
            "gate_gain_centered_minus_uncentered": delta_gain,
        },
        "stability": {
            "centered_winners": winners_c,
            "uncentered_winners": winners_u,
        },
        "verdict": "supported" if supported else "not_supported",
        "reasons": reasons,
        "promotion": "NONE - no push, no submit, docs/nbs/scripts untouched",
    }
    atomic_json(args.out, verdict)
    print(json.dumps(verdict, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
