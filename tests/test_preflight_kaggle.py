#!/usr/bin/env python3
"""Submission-ledger preflight smoke checks. Temp files only; no Kaggle calls."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import preflight_kaggle as pf  # noqa: E402


def notebook(path: Path, source: str, outputs: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "code",
                        "source": [source],
                        "outputs": [outputs],
                        "execution_count": 1,
                    },
                    {"cell_type": "markdown", "source": ["doc"]},
                ],
                "metadata": {},
                "nbformat": 4,
            }
        )
    )
    return path


class PreflightTest(unittest.TestCase):
    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory()
        self.dir = Path(self.td.name)
        self.ledger = self.dir / "SUBMISSIONS.md"
        # Self-contained fixture: the live ledger is promoted every loop cycle,
        # so copying it would make these checks nondeterministic.
        base_hash = pf.notebook_code_hash(ROOT / "nbs" / "Name_That_LLM.ipynb")
        fixture_rows = [
            {
                "version": "v8",
                "notebook": "nbs/Name_That_LLM.ipynb",
                "code_sha256": base_hash,
                "cv_score": "-",
                "lb_score": "0.696",
                "ref": "58520656",
                "status": "submitted",
                "notes": "deterministic test fixture",
            },
            {
                "version": "BASELINE",
                "notebook": "nbs/Name_That_LLM.ipynb",
                "code_sha256": base_hash,
                "cv_score": "0.751648",
                "lb_score": "0.696",
                "ref": "58520656",
                "status": "baseline",
                "notes": "deterministic test fixture",
            },
        ]
        pf.save_ledger(self.ledger, fixture_rows, "# Deterministic preflight fixture")
        self.candidate = notebook(
            self.dir / "nbs" / "Name_That_LLM_v11_test.ipynb", "print('v11 new backbone')"
        )
        self.base_cv = 0.751648
        self.top3 = 0.776

    def tearDown(self) -> None:
        self.td.cleanup()

    def check(self, **kwargs: object) -> dict:
        opts: dict[str, object] = {
            "cv_score": 0.78,
            "top3": self.top3,
            "baseline_cv": self.base_cv,
        }
        opts.update(kwargs)
        return pf.preflight(self.candidate, self.ledger, **opts)  # type: ignore[arg-type]

    def test_allowed_when_all_gates_pass(self) -> None:
        report = self.check()
        self.assertTrue(report["allowed"], report["reasons"])
        self.assertEqual(report["reasons"], [])

    def test_duplicate_hash_is_blocked(self) -> None:
        duplicate = self.dir / "Name_That_LLM.ipynb"
        shutil.copy(ROOT / "nbs" / "Name_That_LLM.ipynb", duplicate)
        report = pf.preflight(duplicate, self.ledger, cv_score=0.78, top3=self.top3)
        self.assertFalse(report["allowed"])
        self.assertTrue(any("already submitted" in r for r in report["reasons"]))

    def test_no_code_diff_and_no_cv_gain_are_blocked(self) -> None:
        baseline_nb = ROOT / "nbs" / "Name_That_LLM.ipynb"
        report = pf.preflight(
            baseline_nb, self.ledger, cv_score=0.78, top3=self.top3, baseline_cv=self.base_cv
        )
        self.assertFalse(report["allowed"])
        self.assertTrue(any("no code diff" in r for r in report["reasons"]))
        report = self.check(cv_score=0.70)
        self.assertTrue(any("no CV gain" in r for r in report["reasons"]))

    def test_live_top3_is_enforced(self) -> None:
        report = self.check(cv_score=0.77, top3=self.top3)
        self.assertFalse(report["allowed"])
        self.assertTrue(any("live Top-3" in r for r in report["reasons"]))
        report = self.check(cv_score=0.77, skip_top3=True)
        self.assertTrue(report["allowed"], report["reasons"])

    def test_code_hash_ignores_outputs_and_metadata(self) -> None:
        a = notebook(self.dir / "a.ipynb", "print('same')", outputs="out-A")
        b = notebook(self.dir / "b.ipynb", "print('same')", outputs="out-B")
        self.assertEqual(pf.notebook_code_hash(a), pf.notebook_code_hash(b))

    def test_record_then_block_as_duplicate(self) -> None:
        report = self.check()
        pf.record_submission(report, self.ledger, "v11", "99999999", 0.779, set_baseline=False)
        rows, _ = pf.load_ledger(self.ledger)
        self.assertEqual(rows[-1]["version"], "v11")
        self.assertEqual(rows[-1]["code_sha256"], report["checks"]["code_sha256"])
        again = self.check()
        self.assertFalse(again["allowed"])
        self.assertTrue(any("already submitted" in r for r in again["reasons"]))

    def test_kernel_title_must_be_exact(self) -> None:
        bad = self.dir / "kernel-metadata.json"
        meta = json.loads((ROOT / "nbs" / "kernel-metadata.json").read_text())
        meta["title"] = "Name That LLM v11"
        bad.write_text(json.dumps(meta))
        report = self.check(metadata=bad)
        self.assertFalse(report["allowed"])
        self.assertTrue(any("kernel-metadata.json title" in r for r in report["reasons"]))

    def test_kernel_metadata_rejects_pii_and_spelling_variants(self) -> None:
        bad = self.dir / "pii-kernel-metadata.json"
        meta = json.loads((ROOT / "nbs" / "kernel-metadata.json").read_text())
        meta["description"] = "built by KPIX — contact kpihx@example.com"
        bad.write_text(json.dumps(meta))
        report = self.check(metadata=bad)
        self.assertFalse(report["allowed"])
        joined = " ".join(report["reasons"])
        self.assertIn("operator spelling", joined)
        self.assertIn("PII", joined)

    def test_malformed_ledger_fails_closed(self) -> None:
        self.ledger.write_text("no marker here\n")
        with self.assertRaisesRegex(pf.LedgerError, "missing ledger marker"):
            pf.preflight(self.candidate, self.ledger, cv_score=0.78, top3=self.top3)

    def test_cli_exit_codes(self) -> None:
        base = [
            sys.executable,
            "scripts/preflight_kaggle.py",
            "--notebook",
            str(self.candidate),
            "--ledger",
            str(self.ledger),
        ]
        ok = subprocess.run(
            base + ["--cv-score", "0.78", "--top3", "0.776"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)
        bad = subprocess.run(
            base + ["--cv-score", "0.70", "--top3", "0.776"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(bad.returncode, 3, bad.stdout + bad.stderr)

    def test_calibration_allows_below_top3_but_above_last_lb(self) -> None:
        report = self.check(cv_score=0.76, top3=self.top3, tier="calibration", last_lb=0.696)
        self.assertTrue(report["allowed"], report["reasons"])
        self.assertEqual(report["checks"]["tier"], "calibration")
        self.assertEqual(report["checks"]["last_real_lb"], 0.696)

    def test_calibration_still_enforces_last_lb_and_privacy(self) -> None:
        report = self.check(
            cv_score=0.695, baseline_cv=0.69, top3=self.top3, tier="calibration", last_lb=0.696
        )
        self.assertFalse(report["allowed"])
        self.assertTrue(any("calibration CV" in r for r in report["reasons"]))
        bad = self.dir / "pii-kernel-metadata.json"
        meta = json.loads((ROOT / "nbs" / "kernel-metadata.json").read_text())
        meta["description"] = "built by KPIX — contact kpihx@example.com"
        bad.write_text(json.dumps(meta))
        report = self.check(cv_score=0.76, tier="calibration", last_lb=0.696, metadata=bad)
        self.assertFalse(report["allowed"])
        joined = " ".join(report["reasons"])
        self.assertIn("operator spelling", joined)
        self.assertIn("PII", joined)

    def test_final_major_jump_qualifies_below_top3(self) -> None:
        report = self.check(cv_score=0.78, top3=0.79, baseline_cv=0.751648)
        self.assertTrue(report["allowed"], report["reasons"])
        self.assertIn("final_qualifier", report["checks"])

    def test_local_best_never_auto_promoted_to_baseline(self) -> None:
        with self.assertRaisesRegex(pf.LedgerError, "unsubmitted LOCAL_BEST"):
            pf.record_submission(self.check(), self.ledger, "v11local", "-", None, True)
        pf.record_submission(
            self.check(), self.ledger, "v11local", "-", None, False, status="local_best"
        )
        rows, _ = pf.load_ledger(self.ledger)
        self.assertEqual(rows[-1]["status"], "local_best")

    def test_cli_calibration_tier(self) -> None:
        base = [
            sys.executable,
            "scripts/preflight_kaggle.py",
            "--notebook",
            str(self.candidate),
            "--ledger",
            str(self.ledger),
        ]
        cal = subprocess.run(
            base
            + [
                "--cv-score",
                "0.76",
                "--top3",
                "0.776",
                "--tier",
                "calibration",
                "--last-lb",
                "0.696",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(cal.returncode, 0, cal.stderr)
        self.assertIn('"tier": "calibration"', cal.stdout)


if __name__ == "__main__":
    unittest.main()
