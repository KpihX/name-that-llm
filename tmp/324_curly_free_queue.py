#!/usr/bin/env python3
"""Light-CPU test of the NEW curly-free GLM queue rule from the pulled 0.730 kernel.

Mechanism (verbatim, cell 26 of
``tmp/glm_queue_audit/0-730-glm-queue-ramp-curly-free-glm-queue.ipynb``)::

    curly = frame.text.str.contains('[’‘“”]', regex=True).to_numpy()
    mass = np.where(curly, mass * 1e-9, mass)
    order = np.argsort(-mass, kind='stable')
    ...
    fraction = positions[sel] / len(ids)
    ramp = np.clip((fraction - .30) / .10, 0., 1.)
    delta += .10*ramp[:, None]*evidence_delta

All constants are pre-declared from that notebook (coverage 0.40, alpha 0.50,
ramp 0.30/0.10/+0.10, curly multiplier 1e-9).  The GLM deltas are the already
verified OOF ``glm_marginal_{0.50,0.60}_oof.npy`` matrices of STATE §50 (fold-held
PB115 head, temperatures matched on unlabeled logits).  Base logits are the
frozen ``BASE_REFERENCE_WEIGHTS`` stack of §50 -- no fitted weight, no label from
any evaluated fold, no outer0 tuning, no test data.

Seven pre-declared variants: base (no GLM), full-coverage controls, and a 40%
mass queue with curly on/off and ramp on/off.  k=2 plain-argmax BA is scored on
canonical seeds 0-15, untouched FRESH 8000/16000 blocks, and prompt-disjoint
outer0 (sanity guard) + outer1-4.  Writes an atomic JSON meta; no GPU, no
xssh, no heavy download, no push/submit, no question tool.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any
import warnings

import numpy as np
from scipy.special import log_softmax
from sklearn.metrics import balanced_accuracy_score

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"

# Pre-declared public constants (never tuned on outer0, never selected a posteriori).
COVERAGE = 0.40
ALPHA_BASE = 0.50
RAMP_START, RAMP_WIDTH, RAMP_GAIN = 0.30, 0.10, 0.10
CURLY_FACTOR = 1e-9
CURLY_CHARS = "’‘“”"
SEED_BLOCKS = {
    "canonical_0_15": list(range(16)),
    "fresh_8000_8015": list(range(8000, 8016)),
    "fresh_16000_16015": list(range(16000, 16016)),
}
VARIANTS = (
    "base",               # no GLM likelihood delta at all (clean control)
    "full_050",           # unbounded coverage, alpha .50 (upper-bound control)
    "full_ramp",          # unbounded coverage, .50 + position ramp (control)
    "q_plain_050",        # 40% mass queue, alpha .50
    "q_plain_ramp",       # 40% mass queue, alpha .50 + ramp
    "q_curly_050",        # 40% curly-free queue, alpha .50  <-- NEW rule
    "q_curly_ramp",       # 40% curly-free queue, alpha .50 + ramp  <-- NEW rule
)


def k2_score(logits: np.ndarray, rows: np.ndarray, ctx: dict[str, Any], seeds: list[int]) -> float:
    """Mean prompt-grouped k=2 plain-argmax BA, cg.sample protocol, fixed logits."""
    te = np.sort(np.asarray(rows, dtype=int))
    L = logits[te]
    groups = cg.k2_groups(te, ctx)
    accs: list[float] = []
    for sd in seeds:
        s = cg.sample(groups, sd)
        loc = np.searchsorted(te, s)
        accs.append(float(balanced_accuracy_score(ctx["y"][s], L[loc].argmax(1))))
    return float(np.mean(accs))


def block_score(logits: np.ndarray, ctx: dict[str, Any], seeds: list[int]) -> dict[str, Any]:
    per_fold: dict[str, float] = {}
    for f in range(5):
        rows = np.where(ctx["folds"] == f)[0]
        per_fold[str(f)] = k2_score(logits, rows, ctx, seeds)
    return {
        "mean": float(np.mean(list(per_fold.values()))),
        "per_fold": per_fold,
        "n_draws": len(seeds),
    }


def build_logits(ctx: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """Replay the public GLM queue on verified OOF logits, returning all variants."""
    train = ctx["train"]
    curly = train.text.fillna("").astype(str).str.contains(f"[{CURLY_CHARS}]", regex=True).to_numpy()
    base = cg.base_z(ctx)
    mixed = sum(float(w) * base[k] for k, w in cg.BASE_REFERENCE_WEIGHTS.items())
    zl = log_softmax(mixed, axis=1)
    glm_idx = [cg.CLASSES.index("glm-5.3"), cg.CLASSES.index("glm-5.3-flash")]
    mass = np.exp(zl[:, glm_idx]).sum(1)

    d50 = np.load(OUT / "glm_marginal_0.50_oof.npy")
    d60 = np.load(OUT / "glm_marginal_0.60_oof.npy")
    for name, arr in (("glm_marginal_0.50", d50), ("glm_marginal_0.60", d60)):
        if arr.shape != (ctx["N"], cg.K) or not np.isfinite(arr).all():
            raise RuntimeError(f"{name}: bad shape/finite")

    n_sel = int(min(len(mass), COVERAGE * len(mass)))
    positions = np.empty(ctx["N"], dtype=int)
    queues: dict[str, np.ndarray] = {}
    for tag, m in (("plain", mass), ("curly", np.where(curly, mass * CURLY_FACTOR, mass))):
        order = np.argsort(-m, kind="stable")
        positions[order] = np.arange(ctx["N"])
        sel = np.sort(order[:n_sel])
        fraction = positions[sel] / ctx["N"]
        ramp = np.clip((fraction - RAMP_START) / RAMP_WIDTH, 0.0, 1.0)
        queues[tag] = {
            "sel": sel,
            "ramp": ramp,
            "delta_050": d50[sel],
            "delta_ramp": d50[sel] + ramp[:, None] * (d60[sel] - d50[sel]),
        }

    out: dict[str, np.ndarray] = {"base": mixed.copy(), "full_050": mixed + d50,
                                  "full_ramp": mixed + d60.copy()}
    for tag in ("plain", "curly"):
        for suffix, source in (("050", "delta_050"), ("ramp", "delta_ramp")):
            Z = mixed.copy()
            idx = queues[tag]["sel"]
            Z[idx] = Z[idx] + queues[tag][source]
            out[f"q_{tag}_{suffix}"] = Z

    diag = {
        "n_rows": ctx["N"],
        "n_selected": n_sel,
        "coverage": COVERAGE,
        "curly_rows_total": int(curly.sum()),
        "curly_rows_selected_plain": int(curly[queues["plain"]["sel"]].sum()),
        "curly_rows_selected_curly": int(curly[queues["curly"]["sel"]].sum()),
        "ramped_rows_plain": int(np.count_nonzero(queues["plain"]["ramp"])),
        "ramped_rows_curly": int(np.count_nonzero(queues["curly"]["ramp"])),
        "max_ramp_plain": float(queues["plain"]["ramp"].max()),
        "max_ramp_curly": float(queues["curly"]["ramp"].max()),
        "glm_true_rows_selected_plain": int(
            np.isin(ctx["y"][queues["plain"]["sel"]], glm_idx).sum()
        ),
        "glm_true_rows_selected_curly": int(
            np.isin(ctx["y"][queues["curly"]["sel"]], glm_idx).sum()
        ),
    }
    return out, diag


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--meta", type=Path, default=OUT / "curly_free_queue_meta.json")
    args = ap.parse_args(argv)
    t0 = time.time()
    ctx = cg.context()
    logits, diag = build_logits(ctx)
    report: dict[str, Any] = {
        "protocol": "pre_declared_public_queue_on_verified_oof_k2_plain_argmax",
        "note": (
            "Frozen BASE_REFERENCE_WEIGHTS base logits + verified OOF glm_marginal "
            "deltas (STATE §50). All queue constants copied from the pulled 0.730 "
            "kernel; no weight fit, no outer0 tuning, no seed selection, no label "
            "from an evaluated fold, no test data. Light local CPU only, no GPU."
        ),
        "source_notebook": "tmp/glm_queue_audit/0-730-glm-queue-ramp-curly-free-glm-queue.ipynb",
        "source_cell": 26,
        "constants": {
            "coverage": COVERAGE,
            "alpha_base": ALPHA_BASE,
            "ramp_start": RAMP_START,
            "ramp_width": RAMP_WIDTH,
            "ramp_gain": RAMP_GAIN,
            "curly_factor": CURLY_FACTOR,
            "curly_chars": CURLY_CHARS,
        },
        "variants": list(VARIANTS),
        "queue_diagnostics": diag,
        "seed_blocks": {k: [v[0], v[-1]] for k, v in SEED_BLOCKS.items()},
        "results": {},
    }
    for name in VARIANTS:
        L = logits[name]
        if not np.isfinite(L).all():
            raise RuntimeError(f"non-finite logits for {name}")
        entry: dict[str, Any] = {}
        for block, seeds in SEED_BLOCKS.items():
            entry[block] = block_score(L, ctx, seeds)
        # outer0 sanity: clean reference is ~0.4838; >0.75 is a contamination flag.
        o0 = np.load(ROOT / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24/outer0/"
                     "validation_features.npz", allow_pickle=True)["ids"].tolist()
        o0_rows = np.array([ctx["id2row"][str(i)] for i in o0])
        entry["outer0_sanity"] = {
            "n_rows": int(len(o0_rows)),
            "k2_ba_canonical": k2_score(L, o0_rows, ctx, SEED_BLOCKS["canonical_0_15"]),
            "k2_ba_fresh8000": k2_score(L, o0_rows, ctx, SEED_BLOCKS["fresh_8000_8015"]),
        }
        outer: dict[str, Any] = {}
        for k in range(1, 5):
            fold = f"outer{k}"
            ids = np.load(ROOT / "assets/inputs/second_split/ntl-lora24-fivefold-training" /
                          "lora24" / fold / "validation_features.npz", allow_pickle=True)["ids"].tolist()
            rows = np.array([ctx["id2row"][str(i)] for i in ids])
            outer[fold] = {
                "n_rows": int(len(rows)),
                **{b: k2_score(L, rows, ctx, seeds) for b, seeds in SEED_BLOCKS.items()},
            }
        entry["outer_folds"] = outer
        for block in SEED_BLOCKS:
            vals = [outer[f][block] for f in outer]
            entry[f"outer_{block}"] = {
                "mean": float(np.mean(vals)),
                "min": float(np.min(vals)),
                "per_fold": {f: outer[f][block] for f in outer},
            }
        report["results"][name] = entry
        short = " ".join(f"{b.split('_')[1]}={entry[b]['mean']:.6f}" for b in SEED_BLOCKS)
        print(f"{name:14s} {short}  outer8k={entry['outer_fresh_8000_8015']['mean']:.6f} "
              f"outer16k={entry['outer_fresh_16000_16015']['mean']:.6f} "
              f"outer0={entry['outer0_sanity']['k2_ba_canonical']:.6f}", flush=True)

    # Pre-declared paired comparisons: curly minus plain, ramp and no-ramp.
    comp = {}
    for suffix in ("050", "ramp"):
        rows = {}
        for block in SEED_BLOCKS:
            c = report["results"][f"q_curly_{suffix}"][block]["mean"]
            p = report["results"][f"q_plain_{suffix}"][block]["mean"]
            rows[block] = {"curly": c, "plain": p, "delta": c - p}
        for block in ("outer_fresh_8000_8015", "outer_fresh_16000_16015"):
            c = report["results"][f"q_curly_{suffix}"][block]["mean"]
            p = report["results"][f"q_plain_{suffix}"][block]["mean"]
            rows[block] = {"curly": c, "plain": p, "delta": c - p}
        comp[suffix] = rows
    report["paired_curly_minus_plain"] = comp
    report["guards"] = {
        "no_outer0_tuning": "all constants pre-declared from public kernel; no evaluated-fold fit",
        "no_label_leakage": "curly mask uses text only; queue mass uses base logits; GLM deltas are verifiable STATE §50 OOF",
        "outer0_all_below_075": all(
            v["outer0_sanity"]["k2_ba_canonical"] < 0.75
            and v["outer0_sanity"]["k2_ba_fresh8000"] < 0.75
            for v in report["results"].values()
        ),
    }
    report["elapsed_s"] = time.time() - t0
    t = args.meta.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    t.replace(args.meta)
    print(f"meta -> {args.meta} ({report['elapsed_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
