#!/usr/bin/env python3
"""One-shot-per-cycle guarded push/submit for v51 after the daily quota resets.

Mirrors tmp/577: require an open window, verify Kaggle auth, re-read live
Top-3 via scripts/lb_target.py, require preflight ALLOWED for v51, push the
kernel, then submit once COMPLETE. An atomic marker prevents duplicates.
No score claim is made; the ref is recorded for a later authoritative check.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/396_v51_auto_submit.py  # doctest: +SKIP
    quota_blocked
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from preflight_kaggle import DEFAULT_LEDGER, load_ledger, save_ledger  # noqa: E402

MARK = ROOT / "assets" / "outputs" / "v51_auto_submit_marker.json"
KERNEL = "ivannkamdem/name-that-llm"
CV = "0.761885"
NB = "nbs/Name_That_LLM_v51_nocomp.ipynb"
MSG = "Calibration v51 - drop weaker comp blend, k2 CV 0.761885"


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
        status: Stage label such as quota_blocked, pushed or submitted.
        **kw: Extra JSON fields (stdout, stderr, kernel_version, ref).

    Returns:
        None.

    Examples::

        >>> write("quota_blocked")  # doctest: +SKIP
    """
    rec = {"version": "v51", "status": status,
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


def record_ref(ref: str) -> None:
    """Record a successfully submitted ref on the existing v51 ledger row.

    Uses the shared ledger helpers so the row is rendered atomically and the
    preamble/history preserved. A local_best row without a real ref would make
    promote_submission.py refuse later promotion.

    Args:
        ref: Real Kaggle submission ref from the CLI.

    Returns:
        None.

    Examples::

        >>> record_ref("59360654")  # doctest: +SKIP
    """
    rows, preamble = load_ledger(DEFAULT_LEDGER)
    target = [r for r in rows if r["version"] == "v51"]
    if len(target) != 1:
        raise RuntimeError(f"expected exactly one v51 ledger row, got {len(target)}")
    target[0]["status"] = "submitted"
    target[0]["ref"] = ref
    save_ledger(DEFAULT_LEDGER, rows, preamble)


def main() -> None:
    """Run exactly one guarded cycle of the v51 push/submit protocol.

    Returns:
        None; prints one short machine-readable status line.

    Examples::

        >>> main()  # doctest: +SKIP
        quota_blocked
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
    rc, out, _ = run("OMP_NUM_THREADS=1 .venv/bin/python scripts/lb_target.py")
    if rc != 0:
        write("lb_blocked", error=out[-200:])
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
    m = re.search(r"Submission ref:\s*(\d+)", out)
    ref = m.group(1) if m else "-"
    if ref != "-":
        record_ref(ref)
    write("submitted", kernel_version=version, ref=ref, stdout=out, stderr=err)
    print(f"submitted ref={ref}")


if __name__ == "__main__":
    main()
