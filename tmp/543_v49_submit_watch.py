#!/usr/bin/env python3
"""Submit kernel v27 (v49 bias-folded GLM) as soon as Kaggle reports COMPLETE.

CLI-only watcher. Writes an atomic marker with the exact submit stdout/stderr.
No local compute, no question tool, no tmux.
"""

from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARK = ROOT / "assets" / "outputs" / "v49_submit_watch.json"
KERNEL = "ivannkamdem/name-that-llm"
VERSION = "27"
MSG = "Calibration v49 - bias-folded GLM mix, k2 CV 0.770988"
DEADLINE_S = 2400
POLL_S = 45


def run(cmd: str) -> tuple[int, str, str]:
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=ROOT)  # noqa: S602
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def write(status: str, **kw: object) -> None:
    rec = {"version": VERSION, "status": status,
           "utc": datetime.now(timezone.utc).isoformat(), **kw}
    tmp = MARK.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=2) + "\n")
    tmp.replace(MARK)


def main() -> None:
    end = time.time() + DEADLINE_S
    attempt = 0
    while time.time() < end:
        rc, out, err = run(f"kaggle kernels status {KERNEL}")
        state = out.replace(f'{KERNEL} has status "', "").rstrip('"')
        write("watching", kernel_state=state, attempts=attempt)
        if "COMPLETE" in state:
            while attempt < 4 and time.time() < end:
                attempt += 1
                rc, out, err = run(
                    f"kaggle competitions submit name-that-llm -k {KERNEL} "
                    f"-v {VERSION} -f submission.parquet -m '{MSG}'"
                )
                ok = rc == 0 and ("ref" in out.lower() or "submission" in out.lower())
                write("submitted" if ok else "submit_failed",
                      attempts=attempt, submit_rc=rc, stdout=out, stderr=err)
                if ok:
                    return
                time.sleep(30)
            return
        time.sleep(POLL_S)
    write("timeout", attempts=attempt)


if __name__ == "__main__":
    main()
