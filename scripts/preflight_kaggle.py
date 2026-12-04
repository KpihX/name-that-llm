#!/usr/bin/env python3
"""Preflight blocker for every Kaggle kernel push / competition submission request.

FAIL CLOSED. A candidate notebook passes only if ALL hold:

  1. its code (code cells only, not outputs) has a NEW sha256 not registered in
     docs/SUBMISSIONS.md;
  2. it differs from the registered BASELINE notebook code hash;
  3. its verified leakage-free k=2 CV score strictly beats the baseline CV;
  4. its score gate depends on the submission tier:
       - final (default): CV strictly beats the LIVE Kaggle Top-3 from
         assets/outputs/lb_target.json, OR a major verified CV jump >= +0.025
         over the baseline CV qualifies (--major-jump);
       - calibration: CV strictly beats the last real scored LB from the ledger
         (--last-lb override), with NO live-Top-3 requirement — a periodic
         CV-vs-LB alignment check, even below Top-3;
  5. nbs/kernel-metadata.json keeps the title exactly 'Name That LLM', spells the
     operator exactly KpihX if referenced, and contains zero PII.

Both tiers still enforce gates 1-3 and 5. A recorded candidate is NEVER promoted
to BASELINE unless it has a real Kaggle ref and a scored LB; unsubmitted local
bests are recorded with status `local_best` (LOCAL_BEST), kept separate.

This script does not call Kaggle. It prints ALLOWED/BLOCKED with explicit reasons
and exits 0 (allowed), 3 (blocked) or 2 (bad input / bad ledger). Offline-safe:
use --lb-target/--csv fixtures in tests; --skip-top3 is push-smoke only.

Examples::

    $ OMP_NUM_THREADS=1 .venv/bin/python scripts/preflight_kaggle.py --notebook nbs/Name_That_LLM_v49_biasglm.ipynb --cv-score 0.770988 --tier calibration --skip-top3
    BLOCKED push: notebook code hash already submitted/registered: v49
    {"allowed": false, "reasons": {"already_registered": ["v49"]}}

    $ OMP_NUM_THREADS=1 .venv/bin/python scripts/preflight_kaggle.py --notebook nbs/Name_That_LLM_vNN_new.ipynb --cv-score 0.775 --tier calibration
    ALLOWED push: unique hash, CV 0.775 > baseline 0.751648 and > last scored LB 0.696
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEDGER = ROOT / "docs" / "SUBMISSIONS.md"
DEFAULT_LB = ROOT / "assets" / "outputs" / "lb_target.json"
DEFAULT_METADATA = ROOT / "nbs" / "kernel-metadata.json"
MARKER = "<!-- submissions-ledger:v1 -->"
COLUMNS = ("version", "notebook", "code_sha256", "cv_score", "lb_score", "ref", "status", "notes")
SEP = re.compile(r"^:?-{2,}:?$")

# Semantic operator directive 1: submission privacy & naming.
KERNEL_TITLE = "Name That LLM"
OPERATOR_SPELLING = "KpihX"
BAD_OPERATOR_SPELLING = re.compile(r"KπX|KPIX|Kpix|kpihx")
PII_PATTERNS = (
    (re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"), "email address"),
    (re.compile(r"/(?:home|users)/[A-Za-z0-9._\-]+"), "personal home path"),
)

# Two-tier submission policy (see AGENTS.md §6).
TIERS = ("final", "calibration")
DEFAULT_MAJOR_JUMP = 0.025  # final tier: major verified CV gain over BASELINE CV
DEFAULT_MIN_LB_GAIN = 0.0  # calibration: strict > last real LB; raise to enforce +0.010
REGISTERED_STATUSES = ("submitted", "scored", "baseline", "diagnostic")
REAL_LB_STATUSES = ("submitted", "scored", "baseline")


class LedgerError(RuntimeError):
    """Malformed or missing ledger. Never silently treated as 'no duplicates'."""


def notebook_code_hash(path: Path) -> str:
    """Hash only code-cell sources: outputs and execution counts must not matter."""
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(nb.get("cells"), list):
        raise LedgerError(f"{path}: no cells array (not a notebook?)")
    payload = "\n".join(
        "".join(cell.get("source", [])) for cell in nb["cells"] if cell.get("cell_type") == "code"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _num(value: str) -> float | None:
    value = (value or "").strip()
    if value in ("", "-", "N/A", "n/a", "None", "null"):
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise LedgerError(f"non-numeric ledger value {value!r}") from exc


def parse_ledger(text: str) -> tuple[list[dict[str, str]], str]:
    """Parse the single-source-of-truth Markdown table; strict on malformed data."""
    if MARKER not in text:
        raise LedgerError(f"missing ledger marker {MARKER!r}")
    preamble, table = text.split(MARKER, 1)
    lines = table.splitlines()
    header_at = next((i for i, ln in enumerate(lines) if ln.strip().startswith("|")), None)
    if header_at is None:
        raise LedgerError("no table after ledger marker")
    if tuple(_cells(lines[header_at])) != COLUMNS:
        raise LedgerError(f"ledger columns {_cells(lines[header_at])} != {list(COLUMNS)}")
    rows: list[dict[str, str]] = []
    for line in lines[header_at + 1 :]:
        if not line.strip().startswith("|"):
            continue
        cells = _cells(line)
        if all(SEP.fullmatch(c) for c in cells) or tuple(cells) == COLUMNS:
            continue
        if len(cells) != len(COLUMNS):
            raise LedgerError(f"ledger row has {len(cells)} cells, expected {len(COLUMNS)}: {line}")
        rows.append(dict(zip(COLUMNS, cells, strict=True)))
    if not rows:
        raise LedgerError("ledger has no rows")
    return rows, preamble


def load_ledger(path: Path = DEFAULT_LEDGER) -> tuple[list[dict[str, str]], str]:
    return parse_ledger(Path(path).read_text(encoding="utf-8"))


def render_ledger(rows: list[dict[str, str]], preamble: str = "") -> str:
    for row in rows:
        if any("|" in str(v) for v in row.values()):
            raise LedgerError("ledger values must not contain '|'")
        if tuple(row) != COLUMNS:
            raise LedgerError("ledger row keys must match the fixed column set")
    head = preamble.rstrip()
    out = [
        head,
        "",
        MARKER,
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "|".join("---" for _ in COLUMNS) + "|",
    ]
    out += ["| " + " | ".join(str(row[c]) for c in COLUMNS) + " |" for row in rows]
    return "\n".join(out) + "\n"


def save_ledger(path: Path, rows: list[dict[str, str]], preamble: str = "") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".md.tmp")
    tmp.write_text(render_ledger(rows, preamble), encoding="utf-8")
    tmp.replace(path)


def live_top3(path: Path = DEFAULT_LB) -> float | None:
    """Read the live Top-3 captured by scripts/lb_target.py, if available."""
    p = Path(path)
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    value = data.get("target_top3")
    return float(value) if value is not None else None


def last_real_lb(rows: list[dict[str, str]]) -> float | None:
    """Last real scored LB from the ledger; unsubmitted/LOCAL_BEST rows never qualify."""
    scores: list[float] = []
    for row in rows:
        if row["status"] not in REAL_LB_STATUSES:
            continue
        if row["ref"].strip() in ("", "-"):
            continue
        value = _num(row["lb_score"])
        if value is not None:
            scores.append(value)
    return max(scores) if scores else None


def check_kernel_metadata(path: Path) -> tuple[str | None, list[str]]:
    """Enforce privacy/naming on kernel-metadata.json (fail closed)."""
    p = Path(path)
    try:
        raw = p.read_text(encoding="utf-8")
    except OSError as exc:
        return None, [f"kernel metadata unreadable at {p}: {exc}"]
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, [f"kernel metadata is not valid JSON: {exc}"]
    if not isinstance(data, dict):
        return None, ["kernel metadata must be a JSON object"]

    reasons: list[str] = []
    title = data.get("title")
    if title != KERNEL_TITLE:
        reasons.append(f"kernel-metadata.json title {title!r} != exact {KERNEL_TITLE!r}")
    bad = BAD_OPERATOR_SPELLING.search(raw)
    if bad:
        reasons.append(
            f"non-canonical operator spelling {bad.group()!r}; use {OPERATOR_SPELLING!r}"
        )
    for pattern, label in PII_PATTERNS:
        hit = pattern.search(raw)
        if hit:
            reasons.append(f"PII in kernel metadata ({label}): {hit.group()!r}")
    return (title if isinstance(title, str) else None), reasons


def preflight(
    notebook: Path,
    ledger: Path = DEFAULT_LEDGER,
    cv_score: float | None = None,
    baseline_cv: float | None = None,
    top3: float | None = None,
    skip_top3: bool = False,
    baseline_notebook: Path | None = None,
    action: str = "push",
    metadata: Path = DEFAULT_METADATA,
    tier: str = "final",
    last_lb: float | None = None,
    major_jump: float = DEFAULT_MAJOR_JUMP,
    min_lb_gain: float = DEFAULT_MIN_LB_GAIN,
    lb_target: Path = DEFAULT_LB,
) -> dict[str, Any]:
    """Return a machine-readable report; `allowed` is True only if all gates pass.

    `tier=calibration` relaxes ONLY the live-Top-3 gate: it still requires a
    unique code hash, zero-PII/valid metadata, CV > BASELINE, and CV > the last
    real scored LB. `tier=final` (default) keeps the live-Top-3 gate, with a
    `major_jump` over BASELINE CV as the documented alternative qualifier.
    """
    reasons: list[str] = []
    checks: dict[str, Any] = {"action": action, "tier": tier, "notebook": str(notebook)}

    title, privacy_reasons = check_kernel_metadata(metadata)
    checks["kernel_metadata"] = str(metadata)
    checks["kernel_title"] = title
    reasons.extend(privacy_reasons)

    if cv_score is None:
        raise LedgerError("--cv-score is required (verified leakage-free k=2 BA)")
    if action not in ("push", "submit"):
        raise LedgerError(f"invalid --action {action!r}")
    if tier not in TIERS:
        raise LedgerError(f"invalid --tier {tier!r} (expected one of {TIERS})")
    if major_jump < 0 or min_lb_gain < 0:
        raise LedgerError("thresholds --major-jump/--min-lb-gain must be non-negative")

    rows, preamble = load_ledger(ledger)
    code_hash = notebook_code_hash(notebook)
    checks["code_sha256"] = code_hash
    checks["cv_score"] = cv_score

    # local_best rows are LOCAL_BEST, not submitted: they never create a
    # duplicate-submission block, but they can never be BASELINE either.
    registered = [r for r in rows if r["status"] in REGISTERED_STATUSES]
    duplicate = [r for r in registered if r["code_sha256"] == code_hash]
    checks["already_registered"] = [r["version"] for r in duplicate]
    if duplicate:
        reasons.append(
            f"notebook code hash already submitted/registered: {duplicate[0]['version']}"
        )

    baselines = [r for r in rows if r["status"] == "baseline"]
    if len(baselines) != 1:
        reasons.append(f"ledger must have exactly one BASELINE row (found {len(baselines)})")
    baseline = baselines[0] if baselines else None

    baseline_hash = baseline["code_sha256"] if baseline else None
    if baseline_notebook is not None:
        baseline_hash = notebook_code_hash(baseline_notebook)
    checks["baseline_code_sha256"] = baseline_hash
    if baseline_hash is None:
        reasons.append("no baseline code hash in ledger; pass --baseline-notebook to register one")
    elif code_hash == baseline_hash:
        reasons.append("no code diff vs BASELINE notebook (identical code cells)")

    if baseline_cv is None and baseline is not None:
        baseline_cv = _num(baseline["cv_score"])
    checks["baseline_cv"] = baseline_cv
    if baseline_cv is None:
        reasons.append("no baseline CV in ledger; pass --baseline-cv")
    elif cv_score <= baseline_cv:
        reasons.append(f"no CV gain: {cv_score:.6f} <= baseline {baseline_cv:.6f}")
    gain_vs_baseline = None if baseline_cv is None else cv_score - baseline_cv
    checks["gain_vs_baseline"] = gain_vs_baseline
    checks["major_jump"] = major_jump

    checks["top3"] = top3
    checks["skip_top3"] = skip_top3
    if top3 is None:
        top3 = live_top3(lb_target)
        checks["top3"] = top3
    if skip_top3:
        checks["warning"] = "live Top-3 check SKIPPED (push-smoke only; forbidden for submit)"

    if tier == "calibration":
        checks["min_lb_gain"] = min_lb_gain
        if last_lb is None:
            last_lb = last_real_lb(rows)
        checks["last_real_lb"] = last_lb
        if last_lb is None:
            reasons.append("no real scored LB in ledger; pass --last-lb for calibration tier")
        elif cv_score <= last_lb + min_lb_gain:
            reasons.append(
                f"calibration CV {cv_score:.6f} does not beat last real LB {last_lb:.6f} "
                f"by >= {min_lb_gain:.6f}"
            )
        if top3 is not None:
            checks["note"] = f"live Top-3 {top3:.6f} recorded for context; NOT a calibration gate"
    elif skip_top3:
        pass  # push-smoke only; --action submit is rejected in main()
    elif top3 is None:
        reasons.append("no live Top-3: run `scripts/lb_target.py` before any push/submit")
    elif cv_score <= top3:
        if gain_vs_baseline is not None and gain_vs_baseline >= major_jump:
            checks["final_qualifier"] = (
                f"major CV jump {gain_vs_baseline:.6f} >= {major_jump:.6f} over BASELINE"
            )
        else:
            reasons.append(f"CV {cv_score:.6f} does not strictly beat live Top-3 {top3:.6f}")

    return {
        "allowed": not reasons,
        "reasons": reasons,
        "checks": checks,
        "ledger": str(ledger),
        "preamble": preamble,
    }


def record_submission(
    report: dict[str, Any],
    ledger: Path,
    version: str,
    ref: str,
    lb_score: float | None,
    set_baseline: bool,
    status: str = "submitted",
) -> None:
    """Append an allowed candidate; promote to BASELINE only if really submitted."""
    if not report["allowed"]:
        raise LedgerError("refusing to record a BLOCKED candidate")
    if status not in ("submitted", "local_best"):
        raise LedgerError(f"invalid --status {status!r} (expected submitted|local_best)")
    if set_baseline and (status != "submitted" or ref.strip() in ("", "-") or lb_score is None):
        raise LedgerError(
            "refusing to promote an unsubmitted LOCAL_BEST candidate to BASELINE: "
            "BASELINE requires a real Kaggle ref and a scored LB; use --status local_best"
        )
    rows, preamble = load_ledger(ledger)
    checks = report["checks"]
    if "|" in version or "|" in ref:
        raise LedgerError("version/ref must not contain '|'")
    notes = f"{checks.get('tier', 'final')} {checks['action']} recorded by preflight_kaggle.py"
    if status == "local_best":
        notes += " (unsubmitted LOCAL_BEST; never BASELINE)"
    new = {
        "version": version,
        "notebook": checks["notebook"],
        "code_sha256": checks["code_sha256"],
        "cv_score": f"{checks['cv_score']:.6f}",
        "lb_score": "-" if lb_score is None else f"{lb_score:.6f}",
        "ref": ref,
        "status": status,
        "notes": notes,
    }
    rows.append(new)
    if set_baseline:
        for row in rows:
            if row["status"] == "baseline":
                row["status"] = "superseded"
        new["status"] = "baseline"
    save_ledger(ledger, rows, preamble)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Block redundant / unproven Kaggle pushes and submits"
    )
    parser.add_argument("--notebook", type=Path, required=True, help="versioned candidate notebook")
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument(
        "--cv-score", type=float, required=True, help="verified leakage-free k=2 BA"
    )
    parser.add_argument("--baseline-cv", type=float, help="override ledger baseline CV")
    parser.add_argument("--baseline-notebook", type=Path, help="override ledger baseline code hash")
    parser.add_argument("--top3", type=float, help="override live Top-3 (else read lb_target.json)")
    parser.add_argument("--lb-target", type=Path, default=DEFAULT_LB)
    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA,
        help="kernel-metadata.json checked for exact title / canonical spelling / zero PII",
    )
    parser.add_argument(
        "--skip-top3", action="store_true", help="push smoke only; blocks --action submit"
    )
    parser.add_argument(
        "--tier",
        choices=TIERS,
        default="final",
        help=(
            "final (default): live Top-3 required unless a major CV jump >= +0.025 over "
            "BASELINE qualifies; calibration: periodic CV-vs-LB alignment check, requires "
            "CV > last real scored LB but NOT > live Top-3"
        ),
    )
    parser.add_argument(
        "--calibration", action="store_true", help="shorthand for --tier calibration"
    )
    parser.add_argument("--final", action="store_true", help="shorthand for --tier final (default)")
    parser.add_argument(
        "--last-lb",
        type=float,
        help="override the last real scored LB for --tier calibration (else read the ledger)",
    )
    parser.add_argument(
        "--min-lb-gain",
        type=float,
        default=DEFAULT_MIN_LB_GAIN,
        help="minimum CV gain over last real LB in calibration tier (default 0 = strict >)",
    )
    parser.add_argument(
        "--major-jump",
        type=float,
        default=DEFAULT_MAJOR_JUMP,
        help="final-tier major CV jump over BASELINE CV that qualifies without Top-3",
    )
    parser.add_argument("--action", choices=("push", "submit"), default="push")
    parser.add_argument(
        "--record", action="store_true", help="append allowed candidate to the ledger"
    )
    parser.add_argument("--version", help="version label for --record")
    parser.add_argument("--ref", default="-", help="Kaggle submission ref for --record")
    parser.add_argument("--lb-score", type=float, help="public LB score for --record")
    parser.add_argument(
        "--set-baseline", action="store_true", help="promote recorded row to BASELINE"
    )
    parser.add_argument(
        "--status",
        choices=("submitted", "local_best"),
        default="submitted",
        help="--record status: submitted (default) or local_best (unsubmitted LOCAL_BEST)",
    )
    args = parser.parse_args(argv)

    try:
        if args.calibration and args.final:
            raise LedgerError("--calibration and --final are mutually exclusive")
        tier = "calibration" if args.calibration else "final" if args.final else args.tier
        if args.skip_top3 and args.action == "submit":
            raise LedgerError("--skip-top3 is forbidden for --action submit")
        top3 = args.top3 if args.top3 is not None else live_top3(args.lb_target)
        report = preflight(
            notebook=args.notebook,
            ledger=args.ledger,
            cv_score=args.cv_score,
            baseline_cv=args.baseline_cv,
            top3=top3,
            skip_top3=args.skip_top3,
            baseline_notebook=args.baseline_notebook,
            action=args.action,
            metadata=args.metadata,
            tier=tier,
            last_lb=args.last_lb,
            major_jump=args.major_jump,
            min_lb_gain=args.min_lb_gain,
            lb_target=args.lb_target,
        )
        if args.record and report["allowed"]:
            record_submission(
                report,
                args.ledger,
                args.version or args.notebook.stem,
                args.ref,
                args.lb_score,
                args.set_baseline,
                args.status,
            )
            report["recorded"] = True
    except (LedgerError, OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(report, indent=2))
    if report["allowed"]:
        print(f"ALLOWED {args.action}: {args.notebook}")
        return 0
    print(f"BLOCKED {args.action}: " + "; ".join(report["reasons"]), file=sys.stderr)
    return 3


if __name__ == "__main__":
    sys.exit(main())
