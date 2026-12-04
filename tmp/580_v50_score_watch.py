#!/usr/bin/env python3
"""Watch any submission ref for a posted public score (marker only).

Checks the authoritative Kaggle CLI for ``--ref`` (default v50) and writes an
atomic marker with the exact status/score string. This script NEVER promotes
BASELINE and NEVER claims a score: promotion requires an independent browser
page read and the promotion operator in a separate agent turn (rule 3).

Prints one short machine-readable status line per cycle.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/580_v50_score_watch.py  # doctest: +SKIP
    pending
    >>> # v51: --ref 59365124 --marker v51_score_watch.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MARK = ROOT / "assets" / "outputs" / "v50_score_watch.json"
DEFAULT_REF = "59360654"
MARK = DEFAULT_MARK
REF = DEFAULT_REF


def write(status: str, **kw: object) -> None:
    """Atomically record the latest observed CLI state for the v50 ref.

    Args:
        status: ``pending``, ``scored`` or ``check_failed``.
        **kw: Extra JSON fields such as the exact score and CLI excerpt.

    Returns:
        None.

    Examples::

        >>> write("pending")  # doctest: +SKIP
    """
    rec = {"ref": REF, "status": status,
           "utc": datetime.now(UTC).isoformat(), **kw}
    tmp = MARK.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=2) + "\n")
    tmp.replace(MARK)


def main(argv: list[str] | None = None) -> None:
    """Query the CLI once and persist the observed score state for ``--ref``.

    Args:
        argv: CLI args with optional ``--ref`` and ``--marker``; defaults to
            the v50 ref/marker so existing automations keep working.

    Returns:
        None; prints ``pending``, ``scored <value>`` or ``check_failed``.

    Examples::

        >>> main([])  # doctest: +SKIP
        pending
    """
    global MARK, REF
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", default=DEFAULT_REF)
    ap.add_argument("--marker", default=DEFAULT_MARK.name)
    args = ap.parse_args(argv)
    REF = args.ref
    MARK = ROOT / "assets" / "outputs" / args.marker
    p = subprocess.run(
        "kaggle competitions submissions name-that-llm",
        shell=True, capture_output=True, text=True, cwd=ROOT,  # noqa: S602
    )
    if p.returncode != 0 or "Traceback" in p.stderr or "Authentication" in p.stderr:
        write("check_failed", error=p.stderr[-300:])
        print("check_failed")
        return
    rows = [ln for ln in p.stdout.splitlines() if REF in ln]
    if not rows:
        write("check_failed", error="ref not in CLI output")
        print("check_failed")
        return
    row = rows[0]
    # The description itself contains a decimal CV score (e.g. "k2 CV 0.761885"),
    # so a first-match regex would record the WRONG value. Parse whitespace
    # columns and take the token immediately after the status token instead.
    parts = row.split()
    score: float | None = None
    # Status is a single CLI token, e.g. "SubmissionStatus.COMPLETE".
    status_idx = next((i for i, tok in enumerate(parts) if tok.endswith("COMPLETE")), None)
    if status_idx is not None and status_idx + 1 < len(parts):
        try:
            candidate = float(parts[status_idx + 1])
        except ValueError:
            candidate = None
        if candidate is not None and 0.0 <= candidate < 1.0:
            score = candidate
    if score is not None:
        write("scored", public_score=score, cli_row=row.strip())
        print(f"scored {score}")
        return
    write("pending", cli_row=row.strip())
    print("pending")


if __name__ == "__main__":
    main()
