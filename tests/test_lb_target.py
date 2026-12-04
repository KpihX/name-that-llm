#!/usr/bin/env python3
"""Live-leaderboard parser smoke checks. Fixtures only; no Kaggle calls."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import lb_target  # noqa: E402

FIXTURE = """Next Page Token = CfDJ8CXkJvnxKG5Ktgac76JjV5EFdTuBNFHegO7mkKIvm0YPIZMdAv0hfvJsc6...
teamId,teamName,submissionDate,score
17135987,Meni David Gottesman,2026-11-17 00:48:55,0.776
17137893,Team Aillis,2026-11-21 00:00:59,0.781
17167595,NguyenThanhNhan,2026-11-20 09:28:15,0.776
17109387,Hod Carriers,2026-11-20 14:05:29,0.772
17158247,Ngo Dinh Luan,2026-11-20 16:03:29,0.770
"""


class LbTargetTest(unittest.TestCase):
    def test_parse_sort_and_top3(self) -> None:
        target = lb_target.parse_leaderboard_csv(FIXTURE, captured_at="2026-11-21T09:32:27+00:00")
        self.assertEqual(target["top1"]["public_score"], 0.781)
        self.assertEqual(target["top1"]["team"], "Team Aillis")
        self.assertEqual(target["top2"]["public_score"], 0.776)
        self.assertEqual(target["target_top3"], 0.776)
        self.assertEqual(target["top3"]["team"], "NguyenThanhNhan")
        self.assertEqual(target["row_count"], 5)
        self.assertEqual(target["captured_at_utc"], "2026-11-21T09:32:27+00:00")
        self.assertEqual([r["rank"] for r in target["snapshot"]], [1, 2, 3, 4, 5])

    def test_missing_score_column_fails_loudly(self) -> None:
        with self.assertRaisesRegex(lb_target.LeaderboardError, "no public-score column"):
            lb_target.parse_leaderboard_csv("a,b\n1,2\n")
        with self.assertRaisesRegex(lb_target.LeaderboardError, "empty leaderboard"):
            lb_target.parse_leaderboard_csv("")

    def test_cli_error_fails_loudly_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "lb_target.json"
            with patch.object(
                lb_target,
                "fetch_leaderboard_csv",
                side_effect=lb_target.LeaderboardError("Kaggle CLI exited 1: denied"),
            ):
                code = lb_target.main(["--out", str(out)])
            self.assertEqual(code, 2)
            self.assertFalse(out.exists())
            self.assertFalse(Path(str(out) + ".tmp").exists())

    def test_cli_subprocess_failure_raises(self) -> None:
        with patch("subprocess.run") as run:
            run.return_value.returncode = 1
            run.return_value.stderr = "403 Forbidden"
            run.return_value.stdout = ""
            with self.assertRaisesRegex(lb_target.LeaderboardError, "403 Forbidden"):
                lb_target.fetch_leaderboard_csv()

    def test_csv_cli_writes_valid_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "lb.csv"
            src.write_text(FIXTURE)
            out = Path(td) / "nested" / "lb_target.json"
            code = lb_target.main(["--csv", str(src), "--out", str(out)])
            self.assertEqual(code, 0)
            data = json.loads(out.read_text())
            self.assertEqual(data["target_top3"], 0.776)
            self.assertTrue(data["source"].startswith("file:"))

    def test_script_runs_offline_via_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "lb.csv"
            src.write_text(FIXTURE)
            out = Path(td) / "lb.json"
            proc = subprocess.run(
                [sys.executable, "scripts/lb_target.py", "--csv", str(src), "--out", str(out)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(out.read_text())["row_count"], 5)


if __name__ == "__main__":
    unittest.main()
