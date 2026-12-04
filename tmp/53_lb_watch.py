"""Bounded native watcher for Kaggle submission 58520656 score.

Read-only w.r.t. Kaggle (submissions listing/detail only — NO push/submit).
Writes:
  assets/outputs/lb_watch_state.json  (append-only history, one entry per check)
  assets/outputs/lb_score_final.json  (only when a real publicScore appears)
"""

import csv
import io
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = "/home/kpihx/Labs/Pro/Kaggle/name-that-llm"
OUT = os.path.join(ROOT, "assets", "outputs")
STATE = os.path.join(OUT, "lb_watch_state.json")
FINAL = os.path.join(OUT, "lb_score_final.json")
REF = "58520656"
MAX_ITER = 40
SLEEP_S = 15
RETRIES = 8
BACKOFF_S = 15


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_state():
    if os.path.exists(STATE):
        try:
            with open(STATE, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "task": "Watch Kaggle submission 58520656 for the real public LB score (read-only)",
        "ref": REF,
        "competition": "name-that-llm",
        "started_utc": utc(),
        "history": [],
    }


def state_append(entry):
    st = load_state()
    st.setdefault("history", []).append(entry)
    st["last_check_utc"] = entry.get("timestamp_utc")
    st["last_status"] = entry.get("status")
    st["checks_count"] = len(st["history"])
    atomic_write(STATE, st)


def run_kaggle(args):
    """Return (stdout+stderr, exit_code) with retries on transient failures."""
    last = ""
    for attempt in range(1, RETRIES + 1):
        try:
            p = subprocess.run(
                ["kaggle"] + args,
                capture_output=True,
                text=True,
                timeout=120,
            )
            out = (p.stdout or "") + (p.stderr or "")
            if p.returncode == 0:
                return out, 0
            last = out.strip()
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(min(BACKOFF_S * attempt, 60))
    return last, 1


def parse_csv(raw):
    """Find row REF and return (publicScore, privateScore, status, row_line)."""
    try:
        rows = list(csv.DictReader(io.StringIO(raw)))
    except Exception:
        return None, None, None, None
    for row in rows:
        if str(row.get("ref", "")).strip() == REF:
            return (
                (row.get("publicScore") or "").strip(),
                (row.get("privateScore") or "").strip(),
                (row.get("status") or "").strip(),
                ",".join(str(v) for v in row.values()),
            )
    return None, None, None, None


def write_final(pub, priv, status, csv_raw, detail_raw):
    payload = {
        "ref": REF,
        "publicScore": pub,
        "privateScore": priv,
        "status": status,
        "timestamp_utc": utc(),
        "raw_output": (
            "=== kaggle competitions submissions name-that-llm --format csv ===\n"
            + csv_raw.rstrip()
            + "\n\n=== kaggle competitions submission 58520656 ===\n"
            + detail_raw.rstrip()
            + "\n"
        ),
    }
    atomic_write(FINAL, payload)
    return payload


def main():
    print(f"[{utc()}] watcher start: ref={REF} max_iter={MAX_ITER} sleep={SLEEP_S}s", flush=True)
    for i in range(1, MAX_ITER + 1):
        ts = utc()
        csv_raw, rc = run_kaggle(
            ["competitions", "submissions", "name-that-llm", "--format", "csv"]
        )
        pub, priv, status, row = parse_csv(csv_raw) if rc == 0 else (None, None, None, None)

        entry = {
            "timestamp_utc": ts,
            "iteration": i,
            "cli_exit": rc,
            "status": status if status is not None else "CLI_ERROR",
            "publicScore": pub,
            "privateScore": priv,
            "row": row,
            "raw_output": csv_raw.rstrip() if csv_raw else "",
        }
        state_append(entry)
        print(
            f"[{ts}] iter={i}/{MAX_ITER} status={entry['status']} pub={pub!r} rc={rc}", flush=True
        )

        if rc == 0 and pub:
            detail_raw, _ = run_kaggle(["competitions", "submission", REF])
            final = write_final(pub, priv, status or "SCORED", csv_raw, detail_raw)
            state_append(
                {
                    "timestamp_utc": utc(),
                    "iteration": i,
                    "status": "SCORE_FOUND",
                    "publicScore": pub,
                    "privateScore": priv,
                    "final_written": FINAL,
                }
            )
            print(f"[{utc()}] SCORE FOUND: publicScore={pub} privateScore={priv}", flush=True)
            print(json.dumps(final, indent=2), flush=True)
            return 0

        if i < MAX_ITER:
            time.sleep(SLEEP_S)

    print(f"[{utc()}] window exhausted after {MAX_ITER} checks — still PENDING", flush=True)
    return 2


if __name__ == "__main__":
    sys.exit(main())
