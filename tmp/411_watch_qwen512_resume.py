#!/usr/bin/env python3
"""Watch the three resumed 512-context Qwen3Emb folds, copy, assemble, gate, validate.

The 256-context family is already closed (F3-negative). This watcher handles the
512-context variant whose folds 1/2/4 were resumed in this window: fold 1 freshly
on murene (coucou was occupied by another user's Jupyter job), fold 2 on mouette
from its epoch-1 checkpoint, fold 4 on sole from its epoch-1 checkpoint. Folds 0
and 3 were already pulled into assets/outputs/ during the previous window.

Nothing is claimed until all five atomic OOF files exist, are finite, have 18
columns, and the canonical REF reproduces bit-exactly. The final meta is written
atomically (.tmp + os.replace), so an interrupted watch leaves no half result.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/411_watch_qwen512_resume.py  # doctest: +SKIP
    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('w', 'tmp/411_watch_qwen512_resume.py')  # doctest: +SKIP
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
LOG = ROOT / "tmp" / "411_watch_qwen512_resume.log"
MARK = OUT / "qwen512_resume_finalize_meta.json"

# fold -> (host, remote path). Folds 0 and 3 are already local.
SOURCES: dict[int, tuple[str, str]] = {
    1: ("murene", "/tmp/ntl/ntl06b/out512/qwen3emb06b_oof_f1.npy"),
    2: ("mouette", "/tmp/ntl/ntl06b/out512/qwen3emb06b_oof_f2.npy"),
    4: ("sole", "/tmp/ntl/ntl06b/out512_f4/qwen3emb06b_oof_f4.npy"),
}
LOCAL_FOLDS = (0, 3)
MAX_WAIT_S = 4 * 3600
POLL_S = 120


def utc() -> str:
    """Return the current UTC timestamp.

    Returns:
        ISO-8601 UTC timestamp string.

    Examples::

        >>> len(utc()) >= 20
        True
        >>> 'T' in utc()
        True
    """
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    """Append one timestamped line to the watcher log.

    Args:
        msg: message to append.

    Returns:
        None.

    Examples::

        >>> log('test')  # doctest: +SKIP
    """
    with LOG.open("a") as fh:
        fh.write(f"{utc()} {msg}\n")


def run(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
    """Run a command with captured output from the project root.

    Args:
        cmd: command vector.
        timeout: kill timeout in seconds.

    Returns:
        Completed process with stdout/stderr captured as text.

    Examples::

        >>> run(['true']).returncode  # doctest: +SKIP
        0
    """
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout, env=os.environ)


def atomic(obj: dict[str, Any]) -> None:
    """Write a JSON result atomically.

    Args:
        obj: serialisable result dictionary.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = MARK.with_suffix(".json.tmp")
    path.write_text(json.dumps(obj, indent=2) + "\n")
    path.replace(MARK)


def valid(path: Path) -> tuple[bool, tuple[int, int] | None]:
    """Check an OOF file for shape and finiteness.

    Args:
        path: candidate ``.npy`` path.

    Returns:
        ``(ok, shape)`` where ok is True only for a finite 2-D 18-column matrix.

    Examples::

        >>> valid(Path('/nonexistent.npy'))[0]
        False
        >>> valid(OUT / 'qwen512_oof_f0.npy')[0]
        True
    """
    try:
        arr = np.load(path)
        if arr.ndim != 2 or arr.shape[1] != 18 or not np.isfinite(arr).all():
            return False, None
        return True, arr.shape
    except Exception:
        return False, None


def main() -> None:
    """Wait for folds, copy them, assemble, guard and run strict stability.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    for fold in LOCAL_FOLDS:
        ok, shape = valid(OUT / f"qwen512_oof_f{fold}.npy")
        if not ok:
            atomic({"status": "error", "reason": f"local fold {fold} invalid", "at": utc()})
            return
        log(f"local fold{fold} {shape}")

    pending = dict(SOURCES)
    t0 = time.time()
    while pending and time.time() - t0 < MAX_WAIT_S:
        for fold, (host, remote) in list(pending.items()):
            dest = OUT / f"qwen512_oof_f{fold}.npy"
            probe = run(["xssh", "-m", host, "run", f"test -s {remote} && echo YES"], timeout=90)
            if "YES" not in probe.stdout:
                continue
            copied = subprocess.run(
                ["xssh", "-m", host, "run", f"cat {remote}"],
                cwd=ROOT,
                capture_output=True,
                timeout=300,
                env=os.environ,
            )
            tmp = dest.with_suffix(".npy.tmp")
            tmp.write_bytes(copied.stdout)
            ok, shape = valid(tmp)
            if not ok:
                log(f"fold{fold} invalid copy ({len(copied.stdout)} bytes)")
                tmp.unlink(missing_ok=True)
                continue
            tmp.replace(dest)
            log(f"fold{fold} copied {shape}")
            del pending[fold]
        if pending:
            time.sleep(POLL_S)
    if pending:
        atomic({"status": "timeout", "missing": sorted(pending), "at": utc()})
        log("TIMEOUT")
        return

    results: dict[str, Any] = {"status": "done", "at": utc(), "steps": {}}
    steps = [
        ("assemble", [".venv/bin/python", "tmp/384_assemble_generic.py", "--prefix", "qwen512", "--name", "qwen512"]),
        (
            "guard",
            [
                ".venv/bin/python",
                "scripts/canonical_gate.py",
                "--signal",
                str(OUT / "qwen512_oof.npy"),
                "--name",
                "qwen512",
                "--out",
                str(OUT / "canonical_gate_qwen512.json"),
            ],
        ),
        ("stability", [".venv/bin/python", "tmp/379_signal_stability.py", "--signal", str(OUT / "qwen512_oof.npy"), "--name", "qwen512"]),
    ]
    for label, cmd in steps:
        res = run(cmd, timeout=1800)
        results["steps"][label] = {"rc": res.returncode, "tail": (res.stdout + res.stderr)[-3000:]}
        log(f"{label} rc={res.returncode}")
    atomic(results)
    log("DONE")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
