#!/usr/bin/env python3
"""Watch four remote 512-context Qwen3Emb folds; copy, assemble, gate, validate.

CLI-only automation (no local GPU/compute). Waits for the four atomic OOF files
on their hosts, copies each back atomically, then runs the generic assembler,
the canonical guard, and the strict stability evaluator. Writes one atomic
summary meta so no result depends on chat history.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('w', 'tmp/399_watch_qwen512_finalize.py')  # doctest: +SKIP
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
LOG = ROOT / "tmp" / "399_watch_qwen512.log"
MARK = OUT / "qwen512_finalize_watch_meta.json"
SOURCES = {
    1: ("coucou", "/tmp/ntl/ntl06b/out512/qwen3emb06b_oof_f1.npy"),
    2: ("mouette", "/tmp/ntl/ntl06b/out512/qwen3emb06b_oof_f2.npy"),
    3: ("loriol", "/tmp/ntl/ntl06b/out512/qwen3emb06b_oof_f3.npy"),
    4: ("sole", "/tmp/ntl/ntl06b/out512_f4/qwen3emb06b_oof_f4.npy"),
}
MAX_WAIT = 8000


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
    """Append one line to the watcher log.

    Args:
        msg: line to append.

    Returns:
        None.

    Examples::

        >>> log('test')  # doctest: +SKIP
    """
    with LOG.open("a") as fh:
        fh.write(f"{utc()} {msg}\n")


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


def atomic(obj: dict[str, Any]) -> None:
    """Write the final summary atomically.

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


def main() -> None:
    """Wait for all folds, copy, assemble, gate, record.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    pending = dict(SOURCES)
    while pending and time.time() - t0 < MAX_WAIT:
        for fold, (host, remote) in list(pending.items()):
            dest = OUT / f"qwen512_oof_f{fold}.npy"
            if dest.exists():
                del pending[fold]
                continue
            r = run(["xssh", "-m", host, "run", f"test -s {remote} && echo YES"], timeout=60)
            if "YES" not in r.stdout:
                continue
            c = subprocess.run(
                ["xssh", "-m", host, "run", f"cat {remote}"],
                cwd=ROOT,
                capture_output=True,
                timeout=300,
            )
            tmp = dest.with_suffix(".npy.tmp")
            tmp.write_bytes(c.stdout)
            try:
                a = np.load(tmp)
                if a.ndim != 2 or a.shape[1] != 18 or not np.isfinite(a).all():
                    raise ValueError(f"bad fold {fold}: {a.shape}")
            except Exception as exc:
                log(f"fold{fold} invalid copy: {exc}")
                continue
            tmp.replace(dest)
            log(f"fold{fold} copied {a.shape}")
            del pending[fold]
        if pending:
            log(f"waiting {sorted(pending)} elapsed={int(time.time()-t0)}s")
            time.sleep(90)
    if pending:
        atomic({"status": "timeout", "missing": sorted(pending), "at": utc()})
        log("TIMEOUT")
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
    results["status"] = "done"
    results["at"] = utc()
    atomic(results)
    log("DONE")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
