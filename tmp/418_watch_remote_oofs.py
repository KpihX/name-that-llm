#!/usr/bin/env python3
"""Collect the two remote novel-pool encoder arms and gate them automatically.

The two research peers that launched these runs lost their API session, but the
GPU jobs themselves are alive (nohup on jabiru/lotte). This watcher takes over
the orphaned collection: for each arm it waits for the five atomic fold OOF
files, copies them to assets/outputs/, assembles the (2699,18) matrix, runs the
canonical F1/F2/F3 guard and the strict fresh-seed/prompt-disjoint stability
evaluator, and writes one atomic summary meta. No result is claimed until all
five folds exist and the canonical REF reproduces bit-exactly.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/418_watch_remote_oofs.py  # doctest: +SKIP
    >>> ARMS[0]['tag']  # doctest: +SKIP
    'novelmbert'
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
LOG = ROOT / "tmp" / "418_watch_remote_oofs.log"
MARK = OUT / "remote_oofs_finalize_meta.json"

# (tag, host, remote directory, fold filename template)
ARMS: list[dict[str, str]] = [
    {"tag": "novelmbert", "host": "jabiru", "remote": "/tmp/ntl/novelmbert_412/out/novel", "pattern": "novelmbert_oof_f{f}.npy"},
    {"tag": "ctrlmbert", "host": "jabiru", "remote": "/tmp/ntl/novelmbert_412/out/control", "pattern": "ctrlmbert_oof_f{f}.npy"},
    {"tag": "stratctrl", "host": "jabiru", "remote": "/tmp/ntl/novelmbert_412/out/strat", "pattern": "stratctrl_oof_f{f}.npy"},
    {"tag": "novelpool_qwen3emb", "host": "lotte", "remote": "/tmp/ntl/novelqwen/out", "pattern": "novelpool_qwen3emb_oof_f{f}.npy"},
]
MAX_WAIT_S = 7 * 3600
POLL_S = 180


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
        msg: message.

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
        Completed process.

    Examples::

        >>> run(['true']).returncode  # doctest: +SKIP
        0
    """
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout, env=os.environ)


def atomic(obj: dict[str, Any]) -> None:
    """Write the final summary atomically.

    Args:
        obj: serialisable result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = MARK.with_suffix(".json.tmp")
    path.write_text(json.dumps(obj, indent=2) + "\n")
    path.replace(MARK)


def valid(path: Path) -> tuple[bool, tuple[int, int] | None]:
    """Validate a fold OOF file.

    Args:
        path: candidate ``.npy`` path.

    Returns:
        ``(ok, shape)``; ok is True only for a finite (n,18) matrix.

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


def collect(arm: dict[str, str]) -> bool:
    """Copy all five fold OOFs for one arm.

    Args:
        arm: one entry from ``ARMS``.

    Returns:
        True when all five local fold files are valid.

    Examples::

        >>> collect(ARMS[0])  # doctest: +SKIP
        True
    """
    tag, host, remote = arm["tag"], arm["host"], arm["remote"]
    dest_dir = OUT / f"{tag}_folds"
    dest_dir.mkdir(parents=True, exist_ok=True)
    done = True
    for fold in range(5):
        dest = dest_dir / arm["pattern"].format(f=fold)
        if valid(dest)[0]:
            continue
        done = False
        name = arm["pattern"].format(f=fold)
        probe = run(["xssh", "-m", host, "run", f"test -s {remote}/{name} && echo YES"], timeout=90)
        if "YES" not in probe.stdout:
            continue
        copied = subprocess.run(
            ["xssh", "-m", host, "run", f"cat {remote}/{name}"],
            cwd=ROOT,
            capture_output=True,
            timeout=300,
            env=os.environ,
        )
        tmp = dest.with_suffix(".npy.tmp")
        tmp.write_bytes(copied.stdout)
        ok, shape = valid(tmp)
        if not ok:
            tmp.unlink(missing_ok=True)
            continue
        tmp.replace(dest)
        log(f"{tag} fold{fold} copied {shape}")
    return done


def gate(arm: dict[str, str]) -> dict[str, Any]:
    """Assemble and gate one completed arm.

    Args:
        arm: one entry from ``ARMS``.

    Returns:
        Dict with assemble/guard/stability return codes and tails.

    Examples::

        >>> gate(ARMS[0])  # doctest: +SKIP
        {'status': 'done', ...}
    """
    tag = arm["tag"]
    folds = OUT / f"{tag}_folds"
    joined = OUT / f"{tag}_oof.npy"
    steps = [
        (
            "assemble",
            [".venv/bin/python", "tmp/384_assemble_generic.py", "--prefix", tag, "--name", tag],
        ),
        (
            "guard",
            [
                ".venv/bin/python",
                "scripts/canonical_gate.py",
                "--signal",
                str(joined),
                "--name",
                tag,
                "--out",
                str(OUT / f"canonical_gate_{tag}.json"),
            ],
        ),
        (
            "stability",
            [".venv/bin/python", "tmp/379_signal_stability.py", "--signal", str(joined), "--name", tag],
        ),
    ]
    # The assembler reads <prefix>_oof_f{f}.npy directly from assets/outputs.
    for fold in range(5):
        src = folds / arm["pattern"].format(f=fold)
        dst = OUT / f"{tag}_oof_f{fold}.npy"
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            data = src.read_bytes()
            tmp = dst.with_suffix(".npy.tmp")
            tmp.write_bytes(data)
            tmp.replace(dst)
    result: dict[str, Any] = {"status": "done", "at": utc(), "steps": {}}
    for label, cmd in steps:
        res = run(cmd, timeout=1800)
        result["steps"][label] = {"rc": res.returncode, "tail": (res.stdout + res.stderr)[-2500:]}
        log(f"{tag} {label} rc={res.returncode}")
    return result


def main() -> None:
    """Wait for all arms, then assemble/gate/stability each completed arm.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    pending = {arm["tag"]: arm for arm in ARMS}
    t0 = time.time()
    completed: dict[str, Any] = {}
    while pending and time.time() - t0 < MAX_WAIT_S:
        for tag, arm in list(pending.items()):
            if collect(arm):
                completed[tag] = gate(arm)
                atomic({"status": "partial", "completed": completed, "pending": sorted(pending), "at": utc()})
                del pending[tag]
        if pending:
            time.sleep(POLL_S)
    atomic(
        {
            "status": "done" if not pending else "timeout",
            "completed": completed,
            "pending": sorted(pending),
            "at": utc(),
            "elapsed_s": int(time.time() - t0),
        }
    )
    log(f"FINAL pending={sorted(pending)}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
