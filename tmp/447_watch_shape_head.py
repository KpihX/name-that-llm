#!/usr/bin/env python3
"""Wait for the barbue exp441 shape-head OOF, copy it, gate and check stability.

The remote script writes 441_oof.npy atomically under /tmp/ntl/ntl441/out.
This local watcher copies it to assets/outputs/441_novel_shape_oof.npy, runs the
canonical guard and strict stability, and writes one atomic summary. No local
heavy compute; no result is claimed until the file is finite (2699,18).

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/447_watch_shape_head.py  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
REMOTE = "/tmp/ntl/ntl441/out/441_oof.npy"
DEST = OUT / "441_novel_shape_oof.npy"
MARK = OUT / "441_shape_finalize_meta.json"
MAX_WAIT_S = 2 * 3600


def utc() -> str:
    """Return current UTC timestamp.

    Returns:
        ISO timestamp string.

    Examples::

        >>> len(utc()) >= 20
        True
    """
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def run(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
    """Run a command from the project root.

    Args:
        cmd: command vector.
        timeout: kill timeout in seconds.

    Returns:
        Completed process.

    Examples::

        >>> run(['true']).returncode  # doctest: +SKIP
        0
    """
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout, env=os.environ)


def atomic(obj: dict[str, Any]) -> None:
    """Write the final meta atomically.

    Args:
        obj: result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = MARK.with_suffix(".json.tmp")
    path.write_text(json.dumps(obj, indent=2) + "\n")
    path.replace(MARK)


def valid(path: Path) -> tuple[bool, tuple[int, int] | None]:
    """Validate an OOF matrix.

    Args:
        path: candidate ``.npy`` path.

    Returns:
        ``(ok, shape)`` for a finite (2699,18) matrix.

    Examples::

        >>> valid(Path('/nonexistent.npy'))[0]
        False
    """
    try:
        arr = np.load(path)
        if arr.shape != (2699, 18) or not np.isfinite(arr).all():
            return False, None
        return True, arr.shape
    except Exception:
        return False, None


def main() -> None:
    """Wait, copy, guard and stability-check.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    while time.time() - t0 < MAX_WAIT_S:
        probe = run(["xssh", "-m", "barbue", "run", f"test -s {REMOTE} && echo YES"], timeout=90)
        if "YES" in probe.stdout:
            copied = subprocess.run(
                ["xssh", "-m", "barbue", "run", f"cat {REMOTE}"],
                cwd=ROOT, capture_output=True, timeout=300, env=os.environ,
            )
            tmp = DEST.with_suffix(".npy.tmp")
            tmp.write_bytes(copied.stdout)
            ok, shape = valid(tmp)
            if ok:
                tmp.replace(DEST)
                break
            tmp.unlink(missing_ok=True)
        time.sleep(120)
    else:
        atomic({"status": "timeout", "at": utc()})
        return
    results: dict[str, Any] = {"status": "done", "at": utc(), "shape": list(shape), "steps": {}}
    steps = [
        ("guard", [".venv/bin/python", "scripts/canonical_gate.py", "--signal", str(DEST), "--name", "novel_shape", "--out", str(OUT / "canonical_gate_441_shape.json")]),
        ("stability", [".venv/bin/python", "tmp/379_signal_stability.py", "--signal", str(DEST), "--name", "novel_shape"]),
    ]
    for label, cmd in steps:
        res = run(cmd, timeout=1200)
        results["steps"][label] = {"rc": res.returncode, "tail": (res.stdout + res.stderr)[-2000:]}
    atomic(results)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
