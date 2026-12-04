#!/usr/bin/env python3
"""Dispatch one e5-large-v2 full-finetune fold on a staged xssh campus GPU host.

The local workstation only orchestrates: all data, model, venv, logs and
checkpoints live under /tmp/ntl/ on the remote host.

Usage::

    .venv/bin/python tmp/e5_launch_fold.py --fold 1 --host ombrette
"""

from __future__ import annotations

import argparse
import subprocess


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--host", required=True)
    args = ap.parse_args()
    f = args.fold

    remote = f"""mkdir -p /tmp/ntl/ntl06b/out_e5 /tmp/ntl/hf /tmp/ntl/cache /tmp/ntl/uv_cache /tmp/ntl/triton_cache /tmp/ntl/torchinductor; cd /tmp/ntl && USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/tmp/ntl/hf XDG_CACHE_HOME=/tmp/ntl/cache UV_CACHE_DIR=/tmp/ntl/uv_cache TRITON_CACHE_DIR=/tmp/ntl/triton_cache TORCHINDUCTOR_CACHE_DIR=/tmp/ntl/torchinductor TMPDIR=/tmp OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 nohup /tmp/ntl/venv_e5/bin/python -u /tmp/ntl/ntl06b/scripts/train_bge_fold.py --fold {f} --data /tmp/ntl/ntl06b/data --model /tmp/ntl/ntl06b/model_e5 --out /tmp/ntl/ntl06b/out_e5 --cap 2000 --epochs 2 --batch 8 --lr 2e-5 --max-length 256 --amp bfloat16 --attn eager --pin-memory > /tmp/ntl/ntl06b/out_e5/run_e5_f{f}.log 2>&1 < /dev/null & echo LAUNCHED_F{f}_PID=$!; sleep 2; ps -p $! -o pid,etime,cmd --no-headers; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader"""
    subprocess.run(["xssh", "-m", args.host, "run", remote], check=True)


if __name__ == "__main__":
    main()
