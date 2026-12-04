#!/usr/bin/env python3
"""One-shot-per-cycle guarded push/submit for v50 when Kaggle auth recovers.

Runs from a recurring automation: require an open window, verify Kaggle auth,
re-read live Top-3 via scripts/lb_target.py, require preflight ALLOWED, push
the kernel, then submit once COMPLETE. An atomic marker prevents duplicates.
No score claim is made; the ref is recorded for a later authoritative check.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/577_v50_auto_submit.py  # doctest: +SKIP
    auth_blocked
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARK = ROOT / "assets" / "outputs" / "v50_auto_submit_marker.json"
KERNEL = "ivannkamdem/name-that-llm"
CV = "0.761885"
NB = "nbs/Name_That_LLM_v50_lam3bias.ipynb"
MSG = "Calibration v50 - lambda=3 class-prior bias, k2 CV 0.761885"


def run(cmd: str) -> tuple[int, str, str]:
    """Run a command from the project root and return code/stdout/stderr.

    Args:
        cmd: Shell command string with no secrets.

    Returns:
        Tuple of exit code, stripped stdout, stripped stderr.

    Examples::

        >>> run("true")  # doctest: +SKIP
        (0, '', '')
    """
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=ROOT)  # noqa: S602
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def write(status: str, **kw: object) -> None:
    """Atomically record the current push/submit stage.

    Args:
        status: Stage label such as auth_blocked, pushed or submitted.
        **kw: Extra JSON fields such as stdout/stderr/kernel_version.

    Returns:
        None.

    Examples::

        >>> write("auth_blocked")  # doctest: +SKIP
    """
    rec = {"version": "v50", "status": status,
           "utc": datetime.now(UTC).isoformat(), **kw}
    tmp = MARK.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=2) + "\n")
    tmp.replace(MARK)


def state() -> dict[str, object]:
    """Read the atomic marker, defaulting to a new cycle.

    Returns:
        Marker dictionary.

    Examples::

        >>> state().get("status", "new")  # doctest: +SKIP
        'new'
    """
    if MARK.exists():
        try:
            return dict(json.loads(MARK.read_text()))
        except Exception:
            pass
    return {"status": "new"}


def main() -> None:
    """Run exactly one guarded cycle of the v50 push/submit protocol.

    Returns:
        None; prints one short machine-readable status line.

    Examples::

        >>> main()  # doctest: +SKIP
        auth_blocked
    """
    st = state()
    if st.get("status") == "submitted":
        print(f"already_submitted ref={st.get('ref', '-')}")
        return
    rc, out, _ = run("OMP_NUM_THREADS=1 .venv/bin/python scripts/check_window.py")
    if rc != 0 or '"is_open": true' not in out:
        print("window_closed")
        return
    rc, _, err = run("kaggle competitions submissions name-that-llm")
    if rc != 0 or "Authentication required" in err or "Traceback" in err:
        write("auth_blocked", error=err[-300:])
        print("auth_blocked")
        return
    rc, out, err = run("OMP_NUM_THREADS=1 .venv/bin/python scripts/lb_target.py")
    if rc != 0:
        write("lb_blocked", error=err[-300:])
        print("lb_blocked")
        return
    rc, out, _ = run(
        f"OMP_NUM_THREADS=1 .venv/bin/python scripts/preflight_kaggle.py "
        f"--notebook {NB} --cv-score {CV} --tier calibration"
    )
    if rc != 0 or "ALLOWED push" not in out:
        write("preflight_blocked")
        print("preflight_blocked")
        return
    version = str(st.get("kernel_version", ""))
    if not version:
        rc, out, err = run("kaggle kernels push -p nbs -t 5000")
        import re
        m = re.search(r"Kernel version (\d+) successfully pushed", out)
        if rc != 0 or not m:
            write("push_failed", error=(out + err)[-300:])
            print("push_failed")
            return
        version = m.group(1)
        write("pushed", kernel_version=version)
        print(f"pushed version={version}")
        return
    rc, out, _ = run(f"kaggle kernels status {KERNEL}")
    if "COMPLETE" not in out:
        print("kernel_running")
        return
    rc, out, err = run(
        f"kaggle competitions submit name-that-llm -k {KERNEL} -v {version} "
        f"-f submission.parquet -m '{MSG}'"
    )
    if rc != 0 or "ref" not in out.lower():
        write("submit_failed", error=(out + err)[-300:], kernel_version=version)
        print("submit_failed")
        return
    import re
    m = re.search(r"Submission ref:\s*(\d+)", out)
    write("submitted", kernel_version=version, ref=(m.group(1) if m else "-"),
          stdout=out, stderr=err)
    print(f"submitted ref={m.group(1) if m else '-'}")


if __name__ == "__main__":
    main()
