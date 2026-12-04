#!/usr/bin/env python3
"""CLI-only watcher for the v43 submission score (ref 59280632).

Checks `kaggle competitions submissions name-that-llm` every 120 s and writes
an atomic JSON when the ref has a publicScore. No local compute, no Kaggle
writes, no question tool.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('s', 'tmp/387_v43_score_watch.py')  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REF = "59280632"
LOG = ROOT / "tmp" / "387_v43_score_watch.log"
OUT = ROOT / "assets" / "outputs" / "v43_lb_score.json"
ENV = {
    k: v
    for k, v in os.environ.items()
    if k not in {
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "https_proxy",
        "http_proxy",
        "ALL_PROXY",
    }
}
ENV["OMP_NUM_THREADS"] = "1"


def utc() -> str:
    """Return current UTC timestamp.

    Returns:
        ISO timestamp string.

    Examples::

        >>> len(utc()) > 19
        True
    """
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic(obj: dict[str, Any]) -> None:
    """Write the score artifact atomically.

    Args:
        obj: result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'test'})  # doctest: +SKIP
    """
    t = OUT.with_suffix(".json.tmp")
    t.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    t.replace(OUT)


def main() -> None:
    """Poll the CLI until the v43 ref is scored or the watcher times out.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    for i in range(1, 61):
        r = subprocess.run(
            ["kaggle", "competitions", "submissions", "name-that-llm"],
            cwd=ROOT,
            env=ENV,
            capture_output=True,
            text=True,
            timeout=120,
        )
        text = (r.stdout + r.stderr).strip()
        line = next((ln for ln in text.splitlines() if REF in ln), "")
        with LOG.open("a") as fh:
            fh.write(f"{utc()} check={i} {line}\n")
        m = re.search(r"\b(\d\.\d{3})\b", line)
        if m and "COMPLETE" in line.upper():
            atomic(
                {
                    "status": "SCORED",
                    "ref": REF,
                    "public_score": float(m.group(1)),
                    "raw_line": line,
                    "checked_at_utc": utc(),
                }
            )
            return
        time.sleep(120)
    atomic({"status": "timeout", "ref": REF, "checked_at_utc": utc()})


if __name__ == "__main__":
    main()
