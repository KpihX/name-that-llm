#!/usr/bin/env python3
"""CLI-only watcher: submit private kernel v43 (version 20) on COMPLETE.

Autonomous calibration-tier submission per the active objective. No local
compute, no question tool, no shell sleep (uses time.sleep inside Python).
Writes atomic JSON markers under assets/outputs/.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('w', 'tmp/386_v43_submit_watch.py')  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "tmp" / "386_v43_submit_watch.log"
MARK = ROOT / "assets" / "outputs" / "v43_submit_watch.json"
DONE = ROOT / "assets" / "outputs" / "v43_submit_verified.json"
KERNEL = "ivannkamdem/name-that-llm"
VERSION = "20"
DESCRIPTION = "Calibration alignment check v43 - centered family specialist head, k2 CV 0.754111"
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
    """Return the current UTC timestamp.

    Returns:
        ISO-8601 UTC string.

    Examples::

        >>> len(utc()) > 19
        True
    """
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def run(cmd: list[str], timeout: int = 120) -> str:
    """Run a Kaggle CLI command and return combined output.

    Args:
        cmd: command vector.
        timeout: seconds.

    Returns:
        Combined stdout/stderr string.

    Examples::

        >>> run(['kaggle', '--version']).strip()  # doctest: +SKIP
        '2.2.5'
    """
    r = subprocess.run(cmd, cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()


def atomic_json(path: Path, obj: dict) -> None:
    """Write JSON atomically.

    Args:
        path: destination path.
        obj: JSON-serializable object.

    Returns:
        None.

    Examples::

        >>> atomic_json(Path('/tmp/x.json'), {'a': 1})  # doctest: +SKIP
    """
    t = path.with_suffix(".json.tmp")
    t.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    t.replace(path)


def n_refs(text: str) -> int:
    """Count submission rows in the CLI table.

    Args:
        text: CLI output.

    Returns:
        Number of 8-digit refs found.

    Examples::

        >>> n_refs(' 58520656  file COMPLETE 0.696')
        1
    """
    return len(re.findall(r"^\s*\d{8}\s", text, flags=re.M))


def main() -> None:
    """Watch for COMPLETE, submit v20, verify a new ref.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    for i in range(1, 91):
        status = run(["kaggle", "kernels", "status", KERNEL])
        last = status.splitlines()[-1] if status else status
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a") as fh:
            fh.write(f"{utc()} check={i} status={last}\n")
        if "COMPLETE" in last.upper():
            if not MARK.exists():
                out = run(
                    [
                        "kaggle",
                        "competitions",
                        "submit",
                        "name-that-llm",
                        "-k",
                        KERNEL,
                        "-v",
                        VERSION,
                        "-f",
                        "submission.parquet",
                        "-m",
                        DESCRIPTION,
                    ]
                )
                atomic_json(MARK, {"status": "submit_attempted", "output": out, "at": utc()})
                with LOG.open("a") as fh:
                    fh.write(f"{utc()} SUBMIT={out}\n")
            subs = run(["kaggle", "competitions", "submissions", "name-that-llm"])
            count = n_refs(subs)
            with LOG.open("a") as fh:
                fh.write(f"{utc()} refs={count}\n")
            if count > 5:
                refs = re.findall(r"^\s*(\d{8})\s", subs, flags=re.M)
                atomic_json(DONE, {"status": "verified", "ref": refs[0], "at": utc()})
                return
        if "ERROR" in last.upper():
            atomic_json(DONE, {"status": "kernel_error", "detail": last, "at": utc()})
            return
        time.sleep(120)
    atomic_json(DONE, {"status": "timeout", "at": utc()})


if __name__ == "__main__":
    main()
