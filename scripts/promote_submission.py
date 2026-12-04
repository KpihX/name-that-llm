#!/usr/bin/env python3
"""Promote an already-registered Kaggle submission to BASELINE after dual verification.

``preflight_kaggle.py --set-baseline`` appends a *new* row and BLOCKS a notebook
whose code hash is already in the ledger. A submission that was pushed, scored,
and already recorded (e.g. v50) therefore needs its existing row promoted in
place. This operator does exactly that, and refuses to act unless the caller
supplies both independently observed public scores (CLI and live competition
page) and they agree, and the score strictly beats the current BASELINE.

It never fabricates a score, never appends a duplicate row, and leaves exactly
one BASELINE row. The old BASELINE is marked ``superseded`` with its history
preserved verbatim (zero-deletion). All writes are atomic.

Examples::

    >>> # After dual CLI+page verification of v50 at 0.701:
    >>> main(["--ref", "59360654", "--cli-score", "0.701",
    ...       "--page-score", "0.701"])  # doctest: +SKIP
    0

    >>> # Mismatch between channels is refused (no mutation):
    >>> main(["--ref", "59360654", "--cli-score", "0.701",
    ...       "--page-score", "0.699"])  # doctest: +SKIP
    2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from preflight_kaggle import (  # noqa: E402
    COLUMNS,
    DEFAULT_LEDGER,
    LedgerError,
    load_ledger,
    save_ledger,
)


def _score(value: str) -> float:
    """Parse a public LB score string into a float.

    Args:
        value: Decimal score as printed by the Kaggle CLI or live page.

    Returns:
        The score as a float.

    Examples::

        >>> _score("0.701")
        0.701
        >>> _score("0.692000")
        0.692
    """
    try:
        return float(value)
    except ValueError as exc:
        raise LedgerError(f"invalid public score {value!r}") from exc


def main(argv: list[str] | None = None) -> int:
    """Promote a verified, already-registered submission row to BASELINE.

    Args:
        argv: CLI args with ``--ref``, ``--cli-score``, ``--page-score`` and
            optional ``--ledger``.

    Returns:
        0 on successful promotion, 2 on a refused/blocked attempt.

    Examples::

        >>> main(["--ref", "59360654", "--cli-score", "0.701",
        ...       "--page-score", "0.701", "--ledger", "/nonexistent.md"])
        2
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", required=True, help="real Kaggle submission ref")
    ap.add_argument("--cli-score", required=True, help="public score read from kaggle CLI")
    ap.add_argument("--page-score", required=True, help="public score read from live page")
    ap.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    args = ap.parse_args(argv)

    if not args.ref.strip() or args.ref.strip() == "-":
        print("REFUSED: ref must be a real Kaggle submission ref", file=sys.stderr)
        return 2
    cli, page = _score(args.cli_score), _score(args.page_score)
    if abs(cli - page) > 1e-9:
        print(f"REFUSED: CLI {cli} != page {page} — channels disagree", file=sys.stderr)
        return 2

    try:
        rows, preamble = load_ledger(args.ledger)
    except (OSError, LedgerError) as exc:
        print(f"REFUSED: cannot read ledger: {exc}", file=sys.stderr)
        return 2

    baselines = [r for r in rows if r["status"] == "baseline"]
    if len(baselines) != 1:
        print(
            f"REFUSED: expected exactly one BASELINE row, found {len(baselines)}", file=sys.stderr
        )
        return 2
    old = baselines[0]
    try:
        old_lb = _score(old["lb_score"])
    except LedgerError as exc:
        print(f"REFUSED: current BASELINE has no numeric LB: {exc}", file=sys.stderr)
        return 2
    if cli <= old_lb:
        print(f"REFUSED: score {cli} does not beat BASELINE {old_lb}", file=sys.stderr)
        return 2

    targets = [r for r in rows if r["ref"].strip() == args.ref.strip()]
    if len(targets) != 1:
        print(
            f"REFUSED: expected exactly one row with ref {args.ref}, found {len(targets)}",
            file=sys.stderr,
        )
        return 2
    target = targets[0]
    if target["status"] != "submitted":
        print(
            f"REFUSED: target row status is {target['status']!r}, expected 'submitted'",
            file=sys.stderr,
        )
        return 2
    if target["lb_score"].strip() != "-":
        print(
            f"REFUSED: target row already has LB {target['lb_score']!r} — no re-promotion",
            file=sys.stderr,
        )
        return 2

    # Promote in place: exact dual-verified score, one BASELINE, history kept.
    target["lb_score"] = f"{cli:.6f}"
    target["status"] = "baseline"
    target["notes"] = (
        target["notes"].rstrip() + f" PROMOTED: dual-verified CLI {cli} + page {page} > {old_lb}; "
        f"no preflight --set-baseline (hash already registered)."
    )
    old["status"] = "superseded"
    if tuple(target) != COLUMNS or tuple(old) != COLUMNS:
        print("REFUSED: ledger row schema mismatch", file=sys.stderr)
        return 2
    if len([r for r in rows if r["status"] == "baseline"]) != 1:
        print("REFUSED: post-mutation baseline count != 1", file=sys.stderr)
        return 2

    save_ledger(args.ledger, rows, preamble)
    print(f"PROMOTED ref={args.ref} LB={cli:.6f} (old BASELINE {old['version']} superseded)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
