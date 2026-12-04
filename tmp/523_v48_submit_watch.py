#!/usr/bin/env python3
"""CLI-only watcher: submit kernel version 26 once it reaches COMPLETE.

No local compute, no tmux, no question tool. Writes an atomic marker with the
submit output and the fresh CLI submission listing, so the parent can verify a
real ref and record it in docs/SUBMISSIONS.md.
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNEL = "ivannkamdem/name-that-llm"
VERSION = "26"
DESCRIPTION = "Calibration v48 - runtime z-scored delta fix for FAM+GLM mix, k2 CV 0.768475"
LOG = ROOT / "tmp" / "523_v48_submit_watch.log"
MARK = ROOT / "assets" / "outputs" / "v48_submit_watch.json"


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run(args: list[str]) -> str:
    p = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=180)
    return (p.stdout + p.stderr).strip()


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    for i in range(1, 181):  # up to ~3 h at 60 s
        status = run(["kaggle", "kernels", "status", KERNEL])
        last = status.splitlines()[-1] if status else status
        with LOG.open("a", encoding="utf-8") as fh:
            fh.write(f"{utc()} check={i} status={last}\n")
        if "COMPLETE" in last.upper():
            out = run([
                "kaggle", "competitions", "submit", "name-that-llm",
                "-k", KERNEL, "-v", VERSION, "-f", "submission.parquet",
                "-m", DESCRIPTION,
            ])
            subs = run(["kaggle", "competitions", "submissions", "name-that-llm"])
            refs = re.findall(r"^\s*(\d{8,})\s", subs, flags=re.M)
            atomic_json(MARK, {
                "status": "submit_attempted",
                "at": utc(),
                "kernel_version": VERSION,
                "submit_output": out,
                "top_ref": refs[0] if refs else None,
                "submissions": subs[:4000],
            })
            with LOG.open("a", encoding="utf-8") as fh:
                fh.write(f"{utc()} SUBMIT={out}\nREFS={refs[:3]}\n")
            return
        time.sleep(60)
    atomic_json(MARK, {"status": "timeout", "at": utc(), "last_status": last})


if __name__ == "__main__":
    main()
