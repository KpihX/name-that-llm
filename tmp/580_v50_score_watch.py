#!/usr/bin/env python3
"""Watch v50 submission ref 59360654 for a posted public score (marker only).

Checks the authoritative Kaggle CLI for the v50 submission and writes an
atomic marker with the exact status/score string. This script NEVER promotes
BASELINE and NEVER claims a score: promotion requires an independent browser
page read and the ``preflight_kaggle.py --set-baseline`` gate in a separate
agent turn (project rule 3 / AGENTS.md §6).

Prints one short machine-readable status line per cycle.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/580_v50_score_watch.py  # doctest: +SKIP
    pending
"""

from __future__ import annotations

import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARK = ROOT / "assets" / "outputs" / "v50_score_watch.json"
REF = "59360654"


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


def main() -> None:
    """Query the CLI once and persist the observed v50 score state.

    Returns:
        None; prints ``pending``, ``scored <value>`` or ``check_failed``.

    Examples::

        >>> main()  # doctest: +SKIP
        pending
    """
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
    m_score = re.search(r"\b(0\.\d{3,})\b", row)
    if "COMPLETE" in row and m_score:
        score = float(m_score.group(1))
        write("scored", public_score=score, cli_row=row.strip())
        print(f"scored {score}")
        return
    write("pending", cli_row=row.strip())
    print("pending")


if __name__ == "__main__":
    main()
