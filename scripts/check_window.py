#!/usr/bin/env python3
"""Check whether current Europe/Paris time falls inside the allowed DSI window.

- Allowed: 18:10 -> 07:45 CET/CEST on weekdays (Mon-Thu nights)
- Allowed: Friday 18:10 -> Monday 07:45 non-stop (entire weekend)
- Forbidden: 07:45 -> 18:10 on weekdays (teaching hours)

All datetimes are timezone-aware in Europe/Paris (ZoneInfo handles CET/CEST
and DST transitions). Mixing naive and aware datetimes was the original bug.

Outputs JSON and exits with 0 if the window is OPEN, 1 if CLOSED.
Accepts an optional aware datetime via ``check_window(now=...)`` for tests.

Examples::

    $ OMP_NUM_THREADS=1 .venv/bin/python scripts/check_window.py
    { "is_open": true, "current_time": "2026-12-04 07:35:00",
      "timezone": "Europe/Paris", "next_boundary": "2026-12-04 07:45:00",
      "seconds_remaining": 600, "hours_remaining": 0.17 }

    $ OMP_NUM_THREADS=1 .venv/bin/python scripts/check_window.py   # outside window
    { "is_open": false, "current_time": "2026-12-04 12:00:00",
      "next_boundary": "2026-12-04 18:10:00",
      "seconds_remaining": 22200, "hours_remaining": 6.17 }
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

TZ_NAME = "Europe/Paris"
PARIS = ZoneInfo(TZ_NAME)
MORNING_CUTOFF = time(7, 45)
EVENING_START = time(18, 10)


def check_window(now: datetime | None = None) -> dict:
    """Return the window status for ``now`` (default: current Paris time).

    ``now`` must be timezone-aware; a naive datetime is rejected explicitly so
    the old silent naive/aware bug cannot reappear.
    """
    if now is None:
        now = datetime.now(PARIS)
    elif now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware (use datetime.now(ZoneInfo('Europe/Paris')))")
    now = now.astimezone(PARIS)

    weekday = now.weekday()  # 0=Monday, ..., 4=Friday, 5=Saturday, 6=Sunday
    current_time = now.timetz().replace(tzinfo=None)

    if weekday in (5, 6):  # Saturday or Sunday: open until Monday 07:45
        is_open = True
        next_boundary = datetime.combine(
            now.date() + timedelta(days=7 - weekday), MORNING_CUTOFF, tzinfo=PARIS
        )
    elif weekday == 4:  # Friday
        if current_time >= EVENING_START or current_time < MORNING_CUTOFF:
            is_open = True
            offset = 3 if current_time >= EVENING_START else 0
            next_boundary = datetime.combine(
                now.date() + timedelta(days=offset), MORNING_CUTOFF, tzinfo=PARIS
            )
        else:
            is_open = False
            next_boundary = datetime.combine(now.date(), EVENING_START, tzinfo=PARIS)
    elif weekday == 0:  # Monday
        if current_time < MORNING_CUTOFF:
            is_open = True
            next_boundary = datetime.combine(now.date(), MORNING_CUTOFF, tzinfo=PARIS)
        elif current_time >= EVENING_START:
            is_open = True
            next_boundary = datetime.combine(
                now.date() + timedelta(days=1), MORNING_CUTOFF, tzinfo=PARIS
            )
        else:
            is_open = False
            next_boundary = datetime.combine(now.date(), EVENING_START, tzinfo=PARIS)
    else:  # Tuesday, Wednesday, Thursday
        if current_time < MORNING_CUTOFF or current_time >= EVENING_START:
            is_open = True
            offset = 1 if current_time >= EVENING_START else 0
            next_boundary = datetime.combine(
                now.date() + timedelta(days=offset), MORNING_CUTOFF, tzinfo=PARIS
            )
        else:
            is_open = False
            next_boundary = datetime.combine(now.date(), EVENING_START, tzinfo=PARIS)

    remaining_seconds = max(0, int((next_boundary - now).total_seconds()))

    return {
        "is_open": is_open,
        "current_time": now.strftime("%Y-%m-%d %H:%M:%S"),
        "timezone": TZ_NAME,
        "weekday": now.strftime("%A"),
        "next_boundary": next_boundary.strftime("%Y-%m-%d %H:%M:%S"),
        "seconds_remaining": remaining_seconds,
        "hours_remaining": round(remaining_seconds / 3600, 2),
    }


if __name__ == "__main__":
    res = check_window()
    print(json.dumps(res, indent=2))
    sys.exit(0 if res["is_open"] else 1)
