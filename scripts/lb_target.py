#!/usr/bin/env python3
"""Resolve the live Kaggle leaderboard target into assets/outputs/lb_target.json.

Default source is the read-only Kaggle CLI:

    kaggle competitions leaderboard name-that-llm --show --format csv

The bar is a *live reading*, never a remembered number. Any CLI error (missing
`kaggle` binary, non-zero exit, empty stdout, timeout) is fatal: the script
prints the exact CLI output to stderr, exits non-zero and does NOT touch the
output file. Use ``--csv PATH`` to parse an already-captured CSV offline (used
by the smoke checks); no Kaggle CLI call is made in that mode.

Examples::

    $ OMP_NUM_THREADS=1 .venv/bin/python scripts/lb_target.py
    lb_target: top1=0.825 top2=0.816 top3=0.813 captured_at_utc=2026-12-04T06:35:00+00:00 -> .../assets/outputs/lb_target.json

    $ OMP_NUM_THREADS=1 .venv/bin/python scripts/lb_target.py --csv tests/fixtures/leaderboard.csv
    lb_target: top1=0.770 top2=0.765 top3=0.760 ... (offline, no Kaggle CLI)
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "assets" / "outputs" / "lb_target.json"
DEFAULT_COMPETITION = "name-that-llm"
SCORE_FIELDS = ("score", "publicscore", "public_score")
TEAM_FIELDS = ("teamname", "team", "name")
DATE_FIELDS = ("submissiondate", "date", "submitted")
RANK_FIELDS = ("rank", "position")


class LeaderboardError(RuntimeError):
    """Raised on any CLI or parse failure. Callers must fail loudly."""


def fetch_leaderboard_csv(competition: str = DEFAULT_COMPETITION, timeout: int = 120) -> str:
    """Run the Kaggle CLI and return raw CSV text. Never swallow CLI errors."""
    cmd = ["kaggle", "competitions", "leaderboard", competition, "--show", "--format", "csv"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except FileNotFoundError as exc:
        raise LeaderboardError("Kaggle CLI not found on PATH (install/configure `kaggle`)") from exc
    except subprocess.TimeoutExpired as exc:
        raise LeaderboardError(f"Kaggle CLI timed out after {timeout}s: {' '.join(cmd)}") from exc
    except OSError as exc:
        raise LeaderboardError(f"could not start Kaggle CLI: {exc}") from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise LeaderboardError(f"Kaggle CLI exited {proc.returncode}: {detail or '(no output)'}")

    text = proc.stdout.strip()
    if not text:
        raise LeaderboardError("Kaggle CLI returned empty stdout; refusing to write a stale target")
    return text


def _pick(fieldnames: list[str], candidates: tuple[str, ...]) -> str | None:
    normalized = {name.strip().lstrip("\ufeff").lower(): name for name in fieldnames if name}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None


def parse_leaderboard_csv(
    text: str,
    competition: str = DEFAULT_COMPETITION,
    source: str = "kaggle-cli",
    captured_at: str | None = None,
) -> dict[str, Any]:
    """Parse a Kaggle leaderboard CSV into a timestamped target snapshot.

    The CLI prepends a ``Next Page Token = ...`` chatter line before the CSV;
    it is ignored. Scores are sorted descending; TOP3 is the 3rd-highest public
    score (the moving bar used by the iterative loop).
    """
    if not text or not text.strip():
        raise LeaderboardError("empty leaderboard CSV")

    lines = [
        line
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("Next Page Token")
    ]
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    fields = reader.fieldnames or []
    score_key = _pick(fields, SCORE_FIELDS)
    if score_key is None:
        raise LeaderboardError(
            f"no public-score column in leaderboard CSV (fields={fields!r}); "
            "refusing to guess a target"
        )
    team_key = _pick(fields, TEAM_FIELDS)
    date_key = _pick(fields, DATE_FIELDS)
    rank_key = _pick(fields, RANK_FIELDS)

    records: list[dict[str, Any]] = []
    for line_no, row in enumerate(reader, start=2):
        raw = (row.get(score_key) or "").strip()
        if not raw:
            continue
        try:
            score = float(raw)
        except ValueError as exc:
            raise LeaderboardError(f"line {line_no}: non-numeric score {raw!r}") from exc
        team = (row.get(team_key) or "").strip() if team_key else ""
        raw_rank = (row.get(rank_key) or "").strip() if rank_key else ""
        try:
            rank = int(float(raw_rank)) if raw_rank else line_no - 1
        except ValueError:
            rank = line_no - 1
        records.append(
            {
                "rank": rank,
                "team": team or f"unknown-{rank}",
                "public_score": score,
                "submission_date": (row.get(date_key) or "").strip() if date_key else "",
                "source_line": line_no,
            }
        )

    if not records:
        raise LeaderboardError("leaderboard CSV contains no scored rows")

    records.sort(key=lambda r: (-r["public_score"], r["rank"], r["source_line"]))
    for position, record in enumerate(records, start=1):
        record["rank"] = position
        record.pop("source_line", None)

    def top(position: int) -> dict[str, Any]:
        if len(records) < position:
            return {"rank": position, "team": None, "public_score": None}
        return dict(records[position - 1])

    snapshot = [
        {k: r[k] for k in ("rank", "team", "public_score", "submission_date")} for r in records
    ]
    return {
        "competition": competition,
        "captured_at_utc": captured_at or datetime.now(UTC).isoformat(timespec="seconds"),
        "source": source,
        "row_count": len(records),
        "top1": top(1),
        "top2": top(2),
        "top3": top(3),
        "target_top3": records[2]["public_score"] if len(records) >= 3 else None,
        "snapshot": snapshot,
    }


def write_target(target: dict[str, Any], out: Path = DEFAULT_OUT) -> Path:
    """Atomic write so a crash never leaves a half-written target file."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(target, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(out)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--competition", default=DEFAULT_COMPETITION)
    parser.add_argument("--csv", type=Path, help="parse a captured CSV instead of calling the CLI")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args(argv)

    try:
        if args.csv is not None:
            text = args.csv.read_text(encoding="utf-8")
            source = f"file:{args.csv}"
        else:
            text = fetch_leaderboard_csv(args.competition, timeout=args.timeout)
            source = f"kaggle-cli:{args.competition}"
        target = parse_leaderboard_csv(text, competition=args.competition, source=source)
        out = write_target(target, args.out)
    except (LeaderboardError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(
        f"lb_target: top1={target['top1']['public_score']} "
        f"top2={target['top2']['public_score']} top3={target['target_top3']} "
        f"captured_at_utc={target['captured_at_utc']} -> {out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
