#!/usr/bin/env python3
"""Gate + stability + honest verdict for exp434 (famspec mechanism on novel pool).

PURPOSE
-------
Consume the two atomic OOF matrices produced by ``tmp/434_famspec_novelpool.py``
(``centered`` and ``uncentered``), run the canonical F1/F2/F3 guard on each via
``scripts/canonical_gate.py --signal``, run the pre-declared 5-seed-block /
outer1-4 stability check via ``tmp/379_signal_stability.py`` on each, and write
one consolidated ``assets/outputs/434_final_verdict.json``. Purely local CPU;
no Kaggle writes, no docs/nbs/scripts modifications, no promotion.

PRE-DECLARED SUPPORT CRITERION (fixed before seeing any exp434 result)
---------------------------------------------------------------------
``supported = centered_guard.all_guards_pass AND any(centered_stability.winners)``.
The uncentered arm is the attribution control (centering delta = centered minus
uncentered correlation/gain). The reference signal is famspec_center_k100
(corr 0.0987, gate 0.754111, gain +0.010456); the key question is whether the
novel-pool implementation recreates its orthogonality (F2) and F3 gain.

ARGS
----
--out-dir    artifact directory (default assets/outputs)
--gate-only  skip the slower 379 stability check (smoke/debugging only)

RETURN
------
0 on success; 2 if an OOF artifact is missing/invalid; 3 if a subprocess gate
or stability command fails. Writes ``434_<arm>_gate.json``,
``434_<arm>_stability_meta.json`` and ``434_final_verdict.json`` atomically.

EXAMPLES
--------
    .venv/bin/python tmp/434_gate_and_report.py

    .venv/bin/python tmp/434_gate_and_report.py --gate-only

    >>> ROOT.name  # doctest: +SKIP
    'name-that-llm'
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "bin" / "python"
REF_GUARD = {
    "signal": "famspec_center_k100 (PB-115, original)",
    "outer0": 0.12430426716141002,
    "corr": 0.0986961840100773,
    "gate": 0.7541106081900353,
    "gain": 0.010456055396695807,
}


def atomic_json(dest: Path, obj: dict[str, Any]) -> Path:
    """Atomically persist a JSON object (temp file + os.replace).

    Args:
        dest: final ``.json`` destination.
        obj: JSON-serialisable dictionary.

    Returns:
        The final destination path.

    Examples::

        >>> import tempfile
        >>> p = atomic_json(Path(tempfile.gettempdir()) / '434_report_smoke.json',
        ...                 {'ok': 1})
        >>> json.loads(p.read_text())['ok']
        1
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".json.tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, dest)
    return dest


def run_command(cmd: list[str]) -> None:
    """Run a local subprocess, echo its output, raise on non-zero exit.

    Args:
        cmd: argv list (no shell).

    Returns:
        None.

    Raises:
        RuntimeError: if the subprocess exits non-zero.

    Examples::

        >>> run_command([sys.executable, '-c', 'pass']) is None
        True
        >>> run_command([sys.executable, '-c', 'import sys; sys.exit(2)'])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ...
        RuntimeError: command failed (2): ...
    """
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    if proc.stdout:
        print(proc.stdout[-4000:], flush=True)
    if proc.returncode != 0:
        print(proc.stderr[-2000:], file=sys.stderr, flush=True)
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}")


def main(argv: list[str] | None = None) -> int:
    """Gate, stability-check and report both exp434 arms.

    Args:
        argv: optional CLI args (see module docstring).

    Returns:
        0 on success, 2 for missing/invalid OOF, 3 for a failed gate.

    Examples::

        >>> main(['--gate-only'])  # doctest: +SKIP
        0
        >>> main([])  # doctest: +SKIP
        0
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=ROOT / "assets" / "outputs")
    ap.add_argument("--gate-only", action="store_true")
    ap.add_argument("--from-cache", action="store_true", help="reuse existing gate/stability JSONs")
    args = ap.parse_args(argv)
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    arms = ("centered", "uncentered")
    signals: dict[str, Path] = {}
    for arm in arms:
        p = out / f"434_{arm}_oof.npy"
        if not p.is_file():
            print(f"ERROR: missing OOF {p}", file=sys.stderr)
            return 2
        arr = np.load(p)
        if arr.shape != (2699, 18) or not np.isfinite(arr).all():
            print(f"ERROR: invalid OOF {p}: {arr.shape}", file=sys.stderr)
            return 2
        signals[arm] = p

    t0 = time.time()
    report: dict[str, Any] = {
        "experiment": "434_famspec_novelpool",
        "reference_famspec_center_k100": REF_GUARD,
        "support_criterion": "centered all_guards_pass AND >=1 stability winner",
        "arms": {},
    }
    try:
        for arm in arms:
            name = f"434_{arm}"
            gate_path = out / f"434_{arm}_gate.json"
            if not args.from_cache:
                run_command(
                    [
                        str(PY),
                        str(ROOT / "scripts" / "canonical_gate.py"),
                        "--signal",
                        str(signals[arm]),
                        "--name",
                        name,
                        "--out",
                        str(gate_path),
                    ]
                )
            if not gate_path.is_file():
                raise RuntimeError(f"missing gate report {gate_path}")
            gate = json.loads(gate_path.read_text())
            entry: dict[str, Any] = {
                "oof": str(signals[arm]),
                "guard": gate.get("guard"),
                "baseline_reproduced": bool(
                    abs(gate.get("baseline_nm", 0.0) - 0.7436545527933395) < 1e-9
                ),
            }
            if not args.gate_only:
                stab_path = out / f"434_{arm}_stability_meta.json"
                if not args.from_cache:
                    run_command(
                        [
                            str(PY),
                            str(ROOT / "tmp" / "379_signal_stability.py"),
                            "--signal",
                            str(signals[arm]),
                            "--name",
                            name,
                            "--out",
                            str(stab_path),
                        ]
                    )
                if not stab_path.is_file():
                    raise RuntimeError(f"missing stability report {stab_path}")
                stab = json.loads(stab_path.read_text())
                entry["stability"] = {
                    "ref": stab.get("ref"),
                    "ref_reproduced": stab.get("ref_reproduced"),
                    "winners": stab.get("winners"),
                    "combinations": {
                        k: {
                            "canonical": v["blocks"]["canonical_0_15"]["mean"],
                            "fresh8k": v["blocks"]["fresh_8000_8015"]["mean"],
                            "fresh16k": v["blocks"]["fresh_16000_16015"]["mean"],
                            "outer8k_mean": v["outer_fresh_8000_8015"]["mean"],
                            "outer8k_npass4": v["outer_fresh_8000_8015"]["npass_4"],
                            "stable": v["stable"],
                        }
                        for k, v in stab.get("combinations", {}).items()
                    },
                }
            report["arms"][arm] = entry
            print(
                f"{arm}: outer0={entry['guard']['outer0']:.6f} "
                f"corr={entry['guard']['corr']:.6f} "
                f"gain={entry['guard']['gain']:+.6f} "
                f"guards={entry['guard']['all_guards_pass']}",
                flush=True,
            )
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3

    gc, gu = report["arms"]["centered"]["guard"], report["arms"]["uncentered"]["guard"]
    report["centering_attributable"] = {
        "corr_reduction_uncentered_minus_centered": gu["corr"] - gc["corr"],
        "gate_gain_centered_minus_uncentered": gc["gain"] - gu["gain"],
        "outer0_delta_centered_minus_uncentered": gc["outer0"] - gu["outer0"],
    }
    report["orthogonality_vs_reference"] = {
        "ref_corr": REF_GUARD["corr"],
        "centered_corr": gc["corr"],
        "corr_gap_to_reference": gc["corr"] - REF_GUARD["corr"],
        "recreation_tolerance": 0.05,
        "recreated": bool(abs(gc["corr"] - REF_GUARD["corr"]) <= 0.05),
    }
    stab_pass = bool(
        not args.gate_only
        and report["arms"]["centered"].get("stability", {}).get("winners")
    )
    report["supported"] = bool(gc["all_guards_pass"] and stab_pass)
    reasons: list[str] = []
    if not gc["F1"]:
        reasons.append("F1 failed (outer0 >= 0.75)")
    if not gc["F2"]:
        reasons.append("F2 failed (corr >= 0.88)")
    if not gc["F3"]:
        reasons.append("F3 failed (gate gain <= +0.005)")
    if not stab_pass:
        reasons.append(
            "no pre-declared 379 stability winner (gate-only run counts as unverified)"
            if args.gate_only
            else "no pre-declared 379 stability winner for the centered arm"
        )
    report["verdict"] = "supported" if report["supported"] else "not_supported"
    report["reasons"] = reasons
    report["promotion"] = "NONE - research peer only; no docs/nbs/scripts/Kaggle writes"
    report["elapsed_s"] = round(time.time() - t0, 1)
    dest = atomic_json(out / "434_final_verdict.json", report)
    print(
        f"VERDICT={report['verdict']} support={report['supported']} "
        f"corr_gap={report['orthogonality_vs_reference']['corr_gap_to_reference']:+.6f} "
        f"-> {dest} elapsed={report['elapsed_s']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    raise SystemExit(main())
