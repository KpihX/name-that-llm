#!/usr/bin/env python3
"""exp478 local orchestration: stage inputs to requin, build venv, launch arms.

LOCAL-ONLY orchestration (no model training, no Kaggle writes).  All heavy
TF-IDF/SGD work runs on the assigned idle xssh host under /tmp/ntl/478/.
The novel parquet is piped via ``xssh -m requin run 'cat > ...'``; the small
inputs and the job script are copied with ``xssh scp``.  A fresh uv venv with
the exact local package versions is created remotely, then one process per
pre-declared threshold arm is launched with nohup/setsid and single-thread
BLAS.  Nothing is written outside tmp/478_* locally.

Examples::

    .venv/bin/python tmp/478_stage.py

    >>> from pathlib import Path  # doctest: +SKIP
    >>> Path('/tmp/opencode/newdata/412/novel_pool.parquet').exists()  # doctest: +SKIP
    True
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = "requin"
BASE = Path("/tmp/ntl/478")
IN = BASE / "in"
OUT = BASE / "out"
NOVEL = Path("/tmp/opencode/newdata/412/novel_pool.parquet")
PKGS = ["numpy==2.5.4", "scipy==1.18.1", "scikit-learn==1.9.1", "pandas==3.1.1", "pyarrow==26.0.1"]


def sh(cmd: str, *, capture: bool = False, stdin_bytes: bytes | None = None) -> subprocess.CompletedProcess:
    """Run a shell command locally with optional stdin bytes.

    Args:
        cmd: shell command string.
        capture: capture stdout/stderr when True.
        stdin_bytes: bytes piped to the process stdin, if any.

    Returns:
        CompletedProcess.

    Examples::

        >>> sh('echo ok', capture=True).stdout.strip()  # doctest: +SKIP
        'ok'
    """
    print("SH", cmd[:160], flush=True)
    return subprocess.run(
        cmd, shell=True, check=True,
        input=stdin_bytes, capture_output=capture, text=not stdin_bytes,
    )


def xrun(cmd: str, *, capture: bool = False) -> subprocess.CompletedProcess:
    """Run a remote command on HOST via xssh.

    Args:
        cmd: remote shell command string (single-quoted by caller).
        capture: capture stdout/stderr when True.

    Returns:
        CompletedProcess.

    Examples::

        >>> xrun('echo ok', capture=True).stdout.strip()  # doctest: +SKIP
        '── requin.polytechnique.fr ──\\nok'
    """
    return sh(f"xssh -m {HOST} run '{cmd}'", capture=capture)


def main() -> int:
    """Stage inputs, install remote venv, launch the three arms.

    Returns:
        0 on success.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    venv_only = "--venv-only" in sys.argv
    if not venv_only:
        if not NOVEL.exists():
            raise RuntimeError(f"missing novel pool: {NOVEL}")
        # 1. Clean, recreate remote scratch directories.
        xrun(f"rm -rf {BASE} && mkdir -p {IN} {OUT}")
        # 2. Stage data: parquet piped, small inputs + job script via scp.
        with NOVEL.open("rb") as fh:
            sh(f"xssh -m {HOST} run 'cat > {IN}/novel_pool.parquet'", stdin_bytes=fh.read())
        for local, remote in (
            (ROOT / "assets/inputs/name-that-llm/train.csv", IN / "train.csv"),
            (ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy", IN / "folds.npy"),
        ):
            sh(f"xssh -m {HOST} scp {local} :{remote}")
        # Canonical class order: single source of truth copied verbatim.
        sys.path.insert(0, str(ROOT / "scripts"))
        import canonical_gate as cg  # noqa: E402

        (Path("/tmp/opencode") / "478_canonical_classes.json").write_text(
            json.dumps(cg.CLASSES, indent=2) + "\n", encoding="utf-8"
        )
        sh(f"xssh -m {HOST} scp /tmp/opencode/478_canonical_classes.json :{IN}/canonical_classes.json")
        sh(f"xssh -m {HOST} scp {ROOT}/tmp/478_novel_margin_filter.py :{BASE}/478_novel_margin_filter.py")
    else:
        xrun(f"mkdir -p {IN} {OUT}")

    # 3. Fresh remote venv with exactly the local package versions.
    # Campus HOME NFS quota is full: all uv caches MUST live on local NVMe.
    uv_env = (
        f"UV_CACHE_DIR={BASE}/uvcache "
        f"UV_PYTHON_INSTALL_DIR={BASE}/uvpython "
        f"XDG_CACHE_HOME={BASE}/xdgcache "
    )
    xrun(
        uv_env + "uv venv --python 3.12 " + str(BASE / "venv") + " && "
        + uv_env + "uv pip install --python " + str(BASE / "venv/bin/python") + " "
        + " ".join(PKGS)
        + f" && {BASE}/venv/bin/python -c "
        + '"import sklearn;print(1, sklearn.__version__)"'
    )
    # 4. Launch one process per arm (3 concurrent, 1 BLAS thread each).
    for t in ("0.3", "0.6", "1.0"):
        tag = t.replace(".", "p")
        xrun(
            f"cd {BASE} && nohup setsid env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
            f"MKL_NUM_THREADS=1 {BASE}/venv/bin/python {BASE}/478_novel_margin_filter.py "
            f"--arm {t} --in {IN} --out {OUT} > {OUT}/arm_{tag}.log 2>&1 < /dev/null & "
            "echo LAUNCHED_" + tag
        )
    chk = xrun(f"ls -lh {IN}; echo ---; pgrep -af 478_novel_margin_filter | head -5", capture=True)
    print(chk.stdout, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
