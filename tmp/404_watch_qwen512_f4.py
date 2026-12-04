#!/usr/bin/env python3
"""Extended CLI-only watcher for 512-context fold 4 and full-family finalization.

The first watcher (`tmp/399`, started 04:22Z) times out ~06:35Z, before fold 4
(`sole`, step 5000/9540 at 06:07Z) is expected to finish (~06:39Z). This second
watcher waits only for fold 4, then runs the same atomic assembly + canonical
guard + stability chain, writing a separate meta so no result is lost.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('w', 'tmp/404_watch_qwen512_f4.py')  # doctest: +SKIP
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
LOG = ROOT / "tmp" / "404_watch_qwen512_f4.log"
MARK = OUT / "qwen512_finalize_watch2_meta.json"
HOST = "sole"
REMOTE = "/tmp/ntl/ntl06b/out512_f4/qwen3emb06b_oof_f4.npy"
DEST = OUT / "qwen512_oof_f4.npy"
MAX_WAIT = 5400


def utc() -> str:
    """Return current UTC timestamp.

    Returns:
        ISO timestamp.

    Examples::

        >>> len(utc()) > 19
        True
    """
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    """Append a line to the watcher log.

    Args:
        msg: line to append.

    Returns:
        None.

    Examples::

        >>> log('test')  # doctest: +SKIP
    """
    with LOG.open("a") as fh:
        fh.write(f"{utc()} {msg}\n")


def atomic(obj: dict[str, Any]) -> None:
    """Write the final meta atomically.

    Args:
        obj: result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'test'})  # doctest: +SKIP
    """
    t = MARK.with_suffix(".json.tmp")
    t.write_text(json.dumps(obj, indent=2) + "\n")
    t.replace(MARK)


def run(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
    """Run a command with captured output.

    Args:
        cmd: command vector.
        timeout: seconds.

    Returns:
        Completed process.

    Examples::

        >>> run(['true']).returncode  # doctest: +SKIP
        0
    """
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout, env=os.environ)


def main() -> None:
    """Wait for fold 4, copy it, assemble and gate the full family.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    while not DEST.exists() and time.time() - t0 < MAX_WAIT:
        r = run(["xssh", "-m", HOST, "run", f"test -s {REMOTE} && echo YES"], timeout=60)
        if "YES" in r.stdout:
            c = subprocess.run(
                ["xssh", "-m", HOST, "run", f"cat {REMOTE}"],
                cwd=ROOT,
                capture_output=True,
                timeout=300,
            )
            tmp = DEST.with_suffix(".npy.tmp")
            tmp.write_bytes(c.stdout)
            try:
                a = np.load(tmp)
                if a.ndim != 2 or a.shape[1] != 18 or not np.isfinite(a).all():
                    raise ValueError(f"bad shape {a.shape}")
            except Exception as exc:
                log(f"invalid copy: {exc}")
                continue
            tmp.replace(DEST)
            log(f"fold4 copied {a.shape}")
            break
        log(f"waiting elapsed={int(time.time()-t0)}s")
        time.sleep(60)
    if not DEST.exists():
        atomic({"status": "timeout", "at": utc()})
        return
    results: dict[str, Any] = {}
    steps = [
        ("assemble", [".venv/bin/python", "tmp/384_assemble_generic.py", "--prefix", "qwen512", "--name", "qwen512"]),
        ("guard", [".venv/bin/python", "scripts/canonical_gate.py", "--signal", str(OUT / "qwen512_oof.npy"), "--name", "qwen512", "--out", str(OUT / "canonical_gate_qwen512.json")]),
        ("stability", [".venv/bin/python", "tmp/379_signal_stability.py", "--signal", str(OUT / "qwen512_oof.npy"), "--name", "qwen512"]),
    ]
    for label, cmd in steps:
        r = run(cmd, timeout=900)
        results[label] = {"rc": r.returncode, "tail": (r.stdout + r.stderr)[-3000:]}
        log(f"{label} rc={r.returncode}")
    results.update({"status": "done", "at": utc()})
    atomic(results)
    log("DONE")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
