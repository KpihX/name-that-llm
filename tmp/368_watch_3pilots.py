#!/usr/bin/env python3
"""Watch three live fold-0/partial pilots; copy their OOFs atomically when they land.

Sources (exact script output names verified in tmp/333 and tmp/350):
  roussette /tmp/ntl/out/fullpool_deberta/fullpool_deberta_oof_f0.npy
  murene    /tmp/ntl/out/roberta2e/mbert_large_oof_f1.npy
  lotte     /tmp/ntl/out/e5large/mbert_large_oof_f3.npy
"""
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
LOG = ROOT / "tmp" / "368_watch_3pilots.log"
SOURCES = [
    ("roussette", "/tmp/ntl/out/fullpool_deberta/fullpool_deberta_oof_f0.npy", "fullpool_deberta_oof_f0.npy"),
    ("murene", "/tmp/ntl/out/roberta2e/mbert_large_oof_f1.npy", "roberta2e_oof_f1.npy"),
    ("lotte", "/tmp/ntl/out/e5large/mbert_large_oof_f3.npy", "e5large_oof_f3.npy"),
]


def log(msg: str) -> None:
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}\n")


for check in range(240):
    for host, remote, local in SOURCES:
        dest = OUT / local
        if dest.exists():
            continue
        probe = subprocess.run(
            ["xssh", "-m", host, "run", f"test -f {remote} && echo READY"],
            capture_output=True, text=True, timeout=15,
        )
        if "READY" in probe.stdout:
            log(f"FOUND {host}:{remote}")
            cp = subprocess.run(
                ["xssh", "-m", host, "scp", f":{remote}", str(dest)],
                capture_output=True, text=True, timeout=30,
            )
            log(f"COPY {local} rc={cp.returncode}")
    if all((OUT / local).exists() for _, _, local in SOURCES):
        log("ALL_LANDED")
        break
    time.sleep(60)
else:
    log("TIMEOUT")
