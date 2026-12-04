#!/bin/bash
# Stage a clean /tmp/ntl/ workspace (venv, data dir, scratch) on one campus host.
# No GPU work here — only uv install from the fast campus PyPI mirror.
set -u
cd /tmp/ntl 2>/dev/null || { mkdir -p /tmp/ntl && cd /tmp/ntl || exit 9; }
mkdir -p data hf out/run84 uv-cache-uv uv-python
# Home NFS quota is FULL: every uv write must be redirected to NVMe scratch.
export UV_CACHE_DIR=/tmp/ntl/uv-cache-uv
export UV_PYTHON_INSTALL_DIR=/tmp/ntl/uv-python
# Drop a dangling venv symlink from a previous failed attempt.
[ -L /tmp/ntl/venv ] && [ ! -e /tmp/ntl/venv/ ] && rm -f /tmp/ntl/venv
PY=/users/eleves-a/2024/ivann.kamdem-pouokam/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12
if [ ! -x /tmp/ntl/venv_uv/bin/python ]; then
    ~/.local/bin/uv venv /tmp/ntl/venv_uv --python "$PY" >> /tmp/ntl/prep.log 2>&1
    UV_CACHE_DIR=/tmp/ntl/uv-cache-uv UV_PYTHON_INSTALL_DIR=/tmp/ntl/uv-python \
        ~/.local/bin/uv pip install --python /tmp/ntl/venv_uv/bin/python \
        torch==2.15.0 transformers==5.25.0 pandas pyarrow numpy >> /tmp/ntl/prep.log 2>&1
fi
[ -L /tmp/ntl/venv ] || ln -s venv_uv /tmp/ntl/venv
/tmp/ntl/venv/bin/python -c 'import torch,transformers; print("PREP_OK",torch.__version__,torch.cuda.is_available(),transformers.__version__)' >> /tmp/ntl/prep.log 2>&1
echo PREP_DONE >> /tmp/ntl/prep.log
