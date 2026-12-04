#!/usr/bin/env python3
"""Verify k-context rotation preserved retired Session Log rows byte-identically.

Reads the k-context SKILL.md at HEAD (pre-rotation), the current live SKILL.md,
and references/log.md, then checks each retired row appears verbatim in the
archive and no longer in the live table.

Examples::

    >>> main()  # doctest: +SKIP
    4/4 rows identical
"""

from __future__ import annotations

import subprocess
from pathlib import Path

BASE = Path("/home/kpihx/.agents/skills/k-context")
KEYS = (
    "Orukeet en auto retenu",
    "faux diagnostic portail GNOME",
    "Hex 3.4.0 install",
    "Stockline AI: ISS-20261122-001",
)


def main() -> None:
    """Check all retired rows are archived verbatim and absent from live."""
    head = subprocess.run(
        ["git", "-C", str(BASE), "show", "HEAD:SKILL.md"],
        capture_output=True, text=True, check=True,
    ).stdout
    live = (BASE / "SKILL.md").read_text()
    log = (BASE / "references/log.md").read_text()
    ok = 0
    for key in KEYS:
        old = [line for line in head.splitlines() if key in line]
        archived = [line for line in log.splitlines() if key in line]
        still_live = [line for line in live.splitlines() if key in line]
        match = len(old) == 1 and len(archived) >= 1 and old[0] in archived
        clean = not still_live
        print(f"{key[:42]:42s} identical={match} removed_from_live={clean}")
        ok += int(match and clean)
    print(f"{ok}/{len(KEYS)} rows verified")


if __name__ == "__main__":
    main()
