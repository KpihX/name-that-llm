#!/usr/bin/env python3
"""Timezone regression + DSI window smoke checks. No network, no GPU."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.check_window import PARIS, TZ_NAME, check_window  # noqa: E402


def paris(y: int, m: int, d: int, h: int, minute: int = 0) -> datetime:
    return datetime(y, m, d, h, minute, tzinfo=PARIS)


class CheckWindowTest(unittest.TestCase):
    def test_weekend_is_open_until_monday(self) -> None:
        res = check_window(paris(2026, 11, 21, 12, 0))  # Saturday
        self.assertTrue(res["is_open"])
        self.assertEqual(res["next_boundary"], "2026-11-23 07:45:00")
        self.assertEqual(res["timezone"], TZ_NAME)

    def test_weekday_teaching_hours_are_closed(self) -> None:
        res = check_window(paris(2026, 11, 24, 12, 0))  # Tuesday noon
        self.assertFalse(res["is_open"])
        self.assertEqual(res["next_boundary"], "2026-11-24 18:10:00")

    def test_weekday_night_is_open_until_next_morning(self) -> None:
        res = check_window(paris(2026, 11, 24, 20, 0))  # Tuesday night
        self.assertTrue(res["is_open"])
        self.assertEqual(res["next_boundary"], "2026-11-25 07:45:00")

    def test_friday_night_runs_through_weekend(self) -> None:
        res = check_window(paris(2026, 11, 20, 20, 0))  # Friday night
        self.assertTrue(res["is_open"])
        self.assertEqual(res["next_boundary"], "2026-11-23 07:45:00")

    def test_monday_early_is_the_tail_of_the_weekend(self) -> None:
        res = check_window(paris(2026, 11, 23, 6, 0))
        self.assertTrue(res["is_open"])
        self.assertEqual(res["next_boundary"], "2026-11-23 07:45:00")

    def test_naive_datetime_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            check_window(datetime(2026, 11, 24, 12, 0))  # no tzinfo: old bug

    def test_cli_returns_json_with_timezone(self) -> None:
        proc = subprocess.run(
            [sys.executable, "scripts/check_window.py"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertIn(proc.returncode, (0, 1))
        data = json.loads(proc.stdout)
        self.assertEqual(data["timezone"], "Europe/Paris")
        self.assertIsInstance(data["is_open"], bool)


if __name__ == "__main__":
    unittest.main()
