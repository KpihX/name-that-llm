#!/usr/bin/env python3
"""Remote dispatcher for the 10 pre-declared fold-held ModernBERT jobs.

Purpose
-------
Runs on the single assigned campus GPU host (jabiru) from ``/tmp/ntl/novelmbert_412``.
Two job families share one GPU: ``novelmbert`` (novel pool) and ``ctrlmbert``
(seed-42 old-pool control), five utkarsh folds each.  At most ``--max-parallel``
children run at once (default 2: ~9 GiB peak each = ~75% of a 24 GiB card).
Each child writes per-epoch checkpoints and atomic OOF artifacts, so the whole
dispatcher is safe to re-run after a crash.  A final atomic JSON records every
return code; no fold is ever imputed.

Args
----
--root: scratch root containing ``data/``, the training script and ``out/``.
--max-parallel: maximum concurrent training children (default 2).
--python: venv Python path.
--skip-control: novel folds only (diagnostic use; default runs both families).

Return
------
0 when all 10 children returned 0, 1 otherwise.  Writes
``<root>/dispatch_summary.json`` atomically and ``<root>/ALL_DONE.flag``.

Examples::

    /tmp/ntl/ntl06b/venv/bin/python -u /tmp/ntl/novelmbert_412/412_dispatch_remote.py \\
        --root /tmp/ntl/novelmbert_412 --max-parallel 2

    >>> jobs_for(True)[0]
    ('novelmbert', 'novel_pool.parquet', 'out/novel', 0)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any


def jobs_for(skip_control: bool, only_strat: bool = False) -> list[tuple[str, str, str, int]]:
    """Job list: novel folds first, then controls; optional secondary strat arm.

    Args:
        skip_control: if True, omit the primary row-count-matched control.
        only_strat: if True, run ONLY the post-caveat class-stratified arm.
            Added after the parent-session caveat; never alters the two
            pre-declared primary arms.

    Returns:
        List of ``(tag, pool_filename, out_relative_dir, fold)``.

    Examples::

        >>> len(jobs_for(False))
        10
        >>> len(jobs_for(True))
        5
        >>> len(jobs_for(False, only_strat=True))
        5
    """
    if only_strat:
        return [("stratctrl", "strat_control_old_pool.parquet", "out/strat", f)
                for f in range(5)]
    families = [("novelmbert", "novel_pool.parquet", "out/novel")]
    if not skip_control:
        families.append(("ctrlmbert", "control_old_pool.parquet", "out/control"))
    return [(tag, pool, out, f) for tag, pool, out in families for f in range(5)]


def child_env(root: Path) -> dict[str, str]:
    """Cache environment: every heavy write stays on the local NVMe scratch."""
    env = dict(os.environ)
    env.update({
        "USE_HUB_KERNELS": "NO",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HOME": str(root / "hf"),
        "XDG_CACHE_HOME": str(root / "cache"),
        "TRITON_CACHE_DIR": str(root / "triton_cache"),
        "TORCHINDUCTOR_CACHE_DIR": str(root / "torchinductor"),
        "UV_CACHE_DIR": str(root / "uv-cache-uv"),
        "TMPDIR": "/tmp",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "CUDA_VISIBLE_DEVICES": "0",
        "PYTHONWARNINGS": "ignore",
    })
    return env


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    """Atomic JSON write via ``*.tmp`` then ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def nvidia_used_mib() -> str:
    """Best-effort current GPU used-memory string for the run log."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=False, timeout=10,
        )
        return out.stdout.strip().splitlines()[0] if out.stdout.strip() else "n/a"
    except (OSError, subprocess.SubprocessError):
        return "n/a"


def dispatch(root: Path, max_parallel: int, python: str,
             skip_control: bool, only_strat: bool = False) -> dict[str, Any]:
    """Launch all children with bounded concurrency, collecting return codes.

    Args:
        root: remote scratch root.
        max_parallel: concurrency cap (>=1).
        python: venv Python executable.
        skip_control: novel-only diagnostic flag.
        only_strat: secondary post-caveat class-stratified arm only.

    Returns:
        Atomic summary dict with per-job return codes, elapsed times and VRAM.

    Examples::

        >>> dispatch(Path('/tmp/none'), 2, 'python', True)['n_ok']  # doctest: +SKIP
        0
    """
    jobs = jobs_for(skip_control, only_strat)
    suffix = "_strat" if only_strat else ""
    summary_path = root / f"dispatch_summary{suffix}.json"
    flag_path = root / f"ALL_DONE{suffix}.flag"
    root.mkdir(parents=True, exist_ok=True)
    script = root / "412_novelpool_modernbert_oof.py"
    if not script.exists():
        raise FileNotFoundError(script)
    env = child_env(root)
    summary: dict[str, Any] = {
        "root": str(root), "jobs": [], "n_ok": 0, "n_jobs": len(jobs),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    pending = list(jobs)
    active: list[tuple[subprocess.Popen, tuple[str, str, str, int], Path, float, Any]] = []
    t0 = time.time()
    while pending or active:
        while pending and len(active) < max_parallel:
            tag, pool, relout, fold = pending.pop(0)
            out = root / relout
            out.mkdir(parents=True, exist_ok=True)
            log = out / f"{tag}_f{fold}.log"
            cmd = [python, "-u", str(script), "--fold", str(fold),
                   "--data", str(root / "data"), "--pool", pool,
                   "--tag", tag, "--out", str(out), "--cap", "2000",
                   "--epochs", "2", "--batch", "8", "--lr", "2e-5",
                   "--model", "answerdotai/ModernBERT-large", "--max-length", "256"]
            fh = log.open("a", encoding="utf-8")
            fh.write(f"=== START {tag} fold{fold} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} ===\n")
            fh.flush()
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                    cwd=root, env=env)
            active.append((proc, (tag, pool, relout, fold), log, time.time(), fh))
            print(f"LAUNCH {tag} fold{fold} pid={proc.pid} gpu_used={nvidia_used_mib()}MiB", flush=True)
        done = [a for a in active if a[0].poll() is not None]
        for proc, job, log, started, fh in done:
            rc = int(proc.returncode or 0)
            tag, pool, relout, fold = job
            fh.close()
            summary["jobs"].append({
                "tag": tag, "fold": fold, "pool": pool, "rc": rc,
                "elapsed_s": round(time.time() - started, 1),
                "log": str(log), "gpu_used_mib_at_end": nvidia_used_mib(),
            })
            summary["n_ok"] += int(rc == 0)
            print(f"FINISH {tag} fold{fold} rc={rc} gpu_used={nvidia_used_mib()}MiB", flush=True)
            atomic_json(summary_path, summary)
        active = [a for a in active if a[0].poll() is None]
        if active or pending:
            time.sleep(5)
    summary["elapsed_s"] = round(time.time() - t0, 1)
    summary["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    summary["all_ok"] = bool(summary["n_ok"] == summary["n_jobs"])
    atomic_json(summary_path, summary)
    flag_path.write_text(summary["finished_utc"] + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI wrapper around :func:`dispatch`."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path("/tmp/ntl/novelmbert_412"))
    ap.add_argument("--max-parallel", type=int, default=2)
    ap.add_argument("--python", default="/tmp/ntl/ntl06b/venv/bin/python")
    ap.add_argument("--skip-control", action="store_true")
    ap.add_argument("--only-strat", action="store_true")
    args = ap.parse_args(argv)
    summary = dispatch(args.root, max(1, args.max_parallel), args.python,
                       args.skip_control, args.only_strat)
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
