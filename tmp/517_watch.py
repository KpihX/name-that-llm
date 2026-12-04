#!/usr/bin/env python3
"""exp517 completion watcher: block until the remote DONE flag appears.

Light local orchestration only.  Emits the remote log tail when the fold job
finishes, then exits so the harness returns control via its completion
notification.  No GPU work and no tmux.

Examples::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/517_watch.py --tag lam0p3
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HOST = "baudroie"
REMOTE = "/tmp/ntl/multitask/out"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default="lam0p3")
    ap.add_argument("--deadline-s", type=int, default=7200)
    args = ap.parse_args(argv)
    t0 = time.time()
    flag = f"{REMOTE}/DONE_{args.tag}.flag"
    while time.time() - t0 < args.deadline_s:
        chk = subprocess.run(
            ["xssh", "-m", HOST, "run", f"test -f {flag} && echo DONE || echo PENDING"],
            capture_output=True, text=True,
        )
        if "DONE" in chk.stdout:
            print(f"REMOTE_DONE tag={args.tag} elapsed={time.time()-t0:.0f}s", flush=True)
            log = subprocess.run(
                ["xssh", "-m", HOST, "run", f"tail -40 {REMOTE}/train_{args.tag}.log"],
                capture_output=True, text=True,
            )
            print(log.stdout, flush=True)
            return 0
        time.sleep(30)
    print(f"WATCHER_TIMEOUT tag={args.tag}", file=sys.stderr, flush=True)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
