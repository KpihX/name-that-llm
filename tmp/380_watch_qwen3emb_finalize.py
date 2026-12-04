#!/usr/bin/env python3
"""Watch the three remote Qwen3Emb folds, copy them back, then gate and validate.

This is an automation watcher, not local compute: it sleeps between light
``xssh`` existence checks, copies atomic remote artifacts, and invokes the
already-prepared light-CPU gate scripts. No GPU work, no Kaggle writes.

Usage::

    .venv/bin/python tmp/380_watch_qwen3emb_finalize.py

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('w', 'tmp/380_watch_qwen3emb_finalize.py')  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
HOSTS = {2: "sole", 3: "mulet", 4: "hibou"}
REMOTE = "/tmp/ntl/ntl06b/out/qwen3emb06b_oof_f{fold}.npy"
MAX_WAIT_S = 3 * 3600


def run(cmd: list[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
    """Run a shell command and capture its output.

    Args:
        cmd: command vector.
        timeout: per-command timeout in seconds.

    Returns:
        Completed process with captured stdout/stderr.

    Examples::

        >>> r = run(['true'])  # doctest: +SKIP
        >>> r.returncode  # doctest: +SKIP
        0
    """
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)


def remote_exists(host: str, path: str) -> bool:
    """Check whether an atomic remote OOF file exists.

    Args:
        host: xssh short host name.
        path: absolute remote path.

    Returns:
        True if the file is present.

    Examples::

        >>> remote_exists('localhost', '/definitely/absent')  # doctest: +SKIP
        False
    """
    r = run(["xssh", "-m", host, "run", f"test -s {path} && echo YES"])
    return "YES" in r.stdout


def copy_fold(host: str, path: str, dest: Path) -> None:
    """Copy a remote fold atomically into assets/outputs.

    Args:
        host: xssh short host name.
        path: absolute remote OOF path.
        dest: local destination.

    Returns:
        None.

    Examples::

        >>> copy_fold('h', '/p', Path('/tmp/x.npy'))  # doctest: +SKIP
    """
    r = subprocess.run(
        ["xssh", "-m", host, "run", f"cat {path}"],
        cwd=ROOT,
        capture_output=True,
        timeout=300,
    )
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(f"copy failed {host}:{path}: {r.stderr[:200]!r}")
    tmp = dest.with_suffix(".npy.tmp")
    tmp.write_bytes(r.stdout)
    with tmp.open("rb") as fh:
        arr = np.load(fh)
    if arr.ndim != 2 or arr.shape[1] != 18 or not np.isfinite(arr).all():
        raise RuntimeError(f"bad copy {host}: {arr.shape}")
    tmp.replace(dest)
    print(f"COPIED {dest} {arr.shape}", flush=True)


def main() -> None:
    """Wait for folds, copy them, then assemble, gate and validate.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    pending = dict(HOSTS)
    while pending and time.time() - t0 < MAX_WAIT_S:
        for fold, host in list(pending.items()):
            if remote_exists(host, REMOTE.format(fold=fold)):
                dest = OUT / f"qwen3emb06b_oof_f{fold}.npy"
                if not dest.exists():
                    copy_fold(host, REMOTE.format(fold=fold), dest)
                del pending[fold]
        if pending:
            print(f"waiting for folds {sorted(pending)} elapsed={int(time.time()-t0)}s", flush=True)
            time.sleep(90)
    if pending:
        raise TimeoutError(f"folds not landed: {sorted(pending)}")

    steps: dict[str, Any] = {}
    for label, script in [
        ("assemble", "tmp/376_assemble_qwen3emb_oof.py"),
        ("stability", "tmp/379_signal_stability.py --signal assets/outputs/qwen3emb06b_oof.npy --name qwen3emb06b"),
        ("clean_trio", "tmp/377_clean_trio_collision.py"),
    ]:
        cmd = [".venv/bin/python"] + script.split()
        r = run(cmd, timeout=900)
        steps[label] = {"rc": r.returncode, "tail": (r.stdout + r.stderr)[-3000:]}
        print(f"--- {label} rc={r.returncode} ---\n{steps[label]['tail']}", flush=True)
        if r.returncode != 0 and label == "assemble":
            raise RuntimeError("assembly failed")
    meta = OUT / "qwen3emb_finalize_watch_meta.json"
    t = meta.with_suffix(".json.tmp")
    t.write_text(json.dumps(steps, indent=2) + "\n")
    t.replace(meta)
    print(f"DONE -> {meta}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
