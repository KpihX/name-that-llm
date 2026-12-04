#!/usr/bin/env python3
"""Pre-declared deployment-matched k in {1,2,3} decoder sweep.

The hidden test holds 1-3 passages per unseen prompt, while the canonical gate
samples k=2 from the oracle 18-model factorial groups (§§39,47,121). This
script generalises ONLY the subsampling and the output decoder; every ensemble
weight is the exact cross-fitted, TS-pinned Nelder-Mead fit of
``scripts/canonical_gate.py`` (verified bit-for-bit at k=2/argmax/seeds 0-15).

Pre-declared (nothing tuned on outer0, no seed chosen after seeing results):
  * k in {1,2,3}; sample min(k, len(group)) rows per oracle prompt group.
  * decoders: plain argmax for every k; label-free exact class-distinct
    assignment (rectangular ``linear_sum_assignment``, k x 18) for k>=2.
  * four signal sets: base12, pb115, §45/§50 best full combo, §50 GLM combo.
  * seed blocks: canonical 0-15 and untouched FRESH 8000-15; in-fold plus
    prompt-disjoint outer1-4 with weights fit on the other four outer folds.

Light local CPU only (OMP_NUM_THREADS=1/2). No GPU, no xssh, no downloads,
no test data, no push/submit, no ledger/nbs change.

Usage::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      .venv/bin/python tmp/321_k3_decoder_sweep.py \
      --out assets/outputs/k3_decoder_sweep_meta.json

Examples (API)::

    >>> sorted(K_VALUES)
    [1, 2, 3]
    >>> sorted(SIGNAL_SETS)
    ['base12', 'glm_combo', 'pb115', 'sect45_full']
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
SPLITS = ROOT / "assets" / "inputs" / "second_split" / "ntl-lora24-fivefold-training" / "lora24"

K_VALUES = (1, 2, 3)
CANON_SEEDS = list(range(16))
FRESH_SEEDS = list(range(8000, 8016))
OUTER_FOLDS = ("outer1", "outer2", "outer3", "outer4")
PASS_BAR = 0.765

# Signal-set definitions: base12 keys first, then candidates in the exact order
# used by tmp/250, tmp/308 (T3+hgb_l15+famspec) and tmp/312 (alpha0.50 full+q8n).
SIGNAL_SETS: dict[str, tuple[str, ...]] = {
    "base12": (),
    "pb115": ("pb115",),
    "sect45_full": ("pb115", "lo", "lg", "e2", "p2x_g1", "hgb_l15", "famspec"),
    "glm_combo": ("pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain", "glm"),
}
EXPECTED_CANON = {
    "base12": 0.7436545527933395,
    "pb115": 0.7501685093597624,
    "sect45_full": 0.779639070442992,
    "glm_combo": 0.7794527606760296,
}


def _load_module(alias: str, rel: str) -> Any:
    spec = importlib.util.spec_from_file_location(alias, ROOT / rel)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {rel}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m250 = _load_module("signal_combo_321", "tmp/250_signal_combo.py")
m257 = _load_module("pb115_inferred_321", "tmp/257_pb115_inferred_groups.py")
m308 = _load_module("alt_heads_321", "tmp/308_pb115_alt_heads_combos.py")


def k_groups(rows: np.ndarray, ctx: dict[str, Any], k: int) -> list[np.ndarray]:
    """Oracle prompt groups restricted to ``rows`` and eligible for regime ``k``.

    k=1 admits every group (a single-passage prompt is a valid test prompt);
    k>=2 mirrors ``canonical_gate.k2_groups`` so the k=2 path is bit-identical.

    Args:
        rows: sorted global train-row indices under evaluation.
        ctx: canonical context holding the oracle ``prompt_id`` groups.
        k: subsample size regime.

    Returns:
        List of per-prompt row-index arrays, each of size >= 1 (k=1) or >= 2.

    Examples::

        >>> g = k_groups(np.array([0, 1, 2, 3]), ctx, 2)
        >>> all(len(x) >= 2 for x in g)
        True
    """
    rs = np.array(sorted(rows.tolist()))
    min_size = 1 if k == 1 else 2
    out = []
    for idx in ctx["groups"]:
        inter = np.intersect1d(idx, rs)
        if len(inter) >= min_size:
            out.append(inter)
    return out


def sample_k(gs: list[np.ndarray], seed: int, k: int) -> np.ndarray:
    """Draw min(k, len(group)) rows per group with a fresh seed-anchored RNG.

    At k=2 this is exactly ``canonical_gate.sample`` (same group order, same
    ``default_rng(seed)`` stream, same ``choice`` call).

    Args:
        gs: eligible groups from ``k_groups``.
        seed: RNG seed, fixed pre-declaration.
        k: subsample size.

    Returns:
        Concatenated sampled global row indices.

    Examples::

        >>> s = sample_k([np.array([0, 1, 2]), np.array([3, 4])], 8000, 3)
        >>> len(s)
        5
    """
    rng = np.random.default_rng(seed)
    sel: list[int] = []
    for idx in gs:
        sel.extend(rng.choice(idx, size=min(k, len(idx)), replace=False).tolist())
    return np.asarray(sel, dtype=int)


def score_from_w_k(
    W: np.ndarray,
    ctx: dict[str, Any],
    rows: np.ndarray,
    k: int,
    seeds: list[int],
    decoder: str,
) -> dict[str, Any]:
    """Mean balanced accuracy over seeds for one (signal set, k, decoder) cell.

    Args:
        W: weighted logits ``(n_signals, N, 18)`` from ``crossfit_weights``.
        ctx: canonical context (integer labels ``y``, oracle prompt groups).
        rows: rows to score (a utkarsh fold, or a prompt-disjoint outer fold).
        k: subsample size regime.
        seeds: pre-declared RNG seed block.
        decoder: ``argmax`` or ``distinct`` (exact class-distinct assignment,
            only defined for k>=2).

    Returns:
        Dict with ``mean``, ``per_seed``, ``per_fold`` placeholder and the
        mean sampled-row count.

    Examples::

        >>> r = score_from_w_k(np.zeros((1, ctx['N'], cg.K)), ctx,
        ...                    np.arange(40), 1, [0], 'argmax')
        >>> r['n_sampled_rows'] > 0
        True
    """
    if decoder == "distinct" and k < 2:
        raise ValueError("distinct decoder requires k >= 2")
    te = np.sort(rows)
    logits = np.sum(W[:, te], axis=0)
    gs = k_groups(te, ctx, k)
    loc_of = {int(r): i for i, r in enumerate(te)}
    y = ctx["y"]
    accs: list[float] = []
    n_sampled = 0
    for sd in seeds:
        s = sample_k(gs, sd, k)
        loc = np.asarray([loc_of[int(r)] for r in s], dtype=int)
        pred = logits[loc].argmax(1).copy()
        if decoder == "distinct":
            # Label-free exact assignment: the sampled rows of each prompt
            # group must receive distinct classes; maximise total logit.
            for grp in k_groups(s, ctx, 2):
                ii = [int(np.where(s == r)[0][0]) for r in grp]
                rr, cc = linear_sum_assignment(-logits[loc[ii]])
                pred[np.asarray(ii)[rr]] = cc
        accs.append(float(balanced_accuracy_score(y[s], pred)))
        n_sampled = len(s)
    return {
        "mean": float(np.mean(accs)),
        "std": float(np.std(accs)),
        "n_draws": int(len(accs)),
        "n_sampled_rows": int(n_sampled),
        "per_seed": [float(a) for a in accs],
    }


def score_in_fold_k(
    W: np.ndarray,
    ctx: dict[str, Any],
    k: int,
    seeds: list[int],
    decoder: str,
) -> dict[str, Any]:
    """Mean over the five utkarsh folds of the per-fold sampled-BA estimate.

    Canonical ``score_from_w`` scores each utkarsh fold separately (its own
    prompt groups and RNG draw); averaging all 2699 rows at once changes the
    RNG stream and is NOT bit-comparable. This wrapper restores the exact
    fold-wise protocol while keeping the generalised k/decoder.

    Args:
        W: weighted logits ``(n_signals, N, 18)``.
        ctx: canonical context.
        k: subsample size.
        seeds: pre-declared RNG seed block.
        decoder: ``argmax`` or ``distinct``.

    Returns:
        Dict with fold-averaged ``mean`` and per-fold detail.

    Examples::

        >>> r = score_in_fold_k(np.zeros((1, ctx['N'], cg.K)), ctx, 2, [0], 'argmax')
        >>> len(r['per_fold'])
        5
    """
    per_fold: dict[int, float] = {}
    all_accs: list[float] = []
    n_sampled = 0
    for f in range(5):
        te = np.where(ctx["folds"] == f)[0]
        r = score_from_w_k(W, ctx, te, k, seeds, decoder)
        per_fold[f] = r["mean"]
        all_accs.extend(r["per_seed"])
        n_sampled = r["n_sampled_rows"]
    return {
        "mean": float(np.mean(list(per_fold.values()))),
        "std": float(np.std(all_accs)),
        "n_draws": int(len(all_accs)),
        "n_sampled_rows": int(n_sampled),
        "per_fold": {int(f): float(v) for f, v in per_fold.items()},
    }


def decoders_for(k: int) -> tuple[str, ...]:
    return ("argmax",) if k == 1 else ("argmax", "distinct")


def cell_key(k: int, decoder: str) -> str:
    return f"k{k}_{decoder}"


def build_signal_sets() -> dict[str, dict[str, np.ndarray]]:
    """Assemble the four pre-declared z-scored signal dictionaries.

    Returns:
        Mapping from signal-set name to ``{name: (N, 18) z-scored signal}``.

    Examples::

        >>> sets = build_signal_sets()
        >>> sorted(sets)
        ['base12', 'glm_combo', 'pb115', 'sect45_full']
    """
    ctx = cg.context()
    base = cg.base_z(ctx)
    cands = m250.load_candidates()
    cands.update(m308.load_heads())
    cands["glm"] = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    sets: dict[str, dict[str, np.ndarray]] = {}
    for label, names in SIGNAL_SETS.items():
        z = dict(base)
        for name in names:
            z[name] = cands[name]
        sets[label] = z
    return sets


def outer_rows(ctx: dict[str, Any], name: str) -> np.ndarray:
    """Train rows of one prompt-disjoint outer fold."""
    return m257.outer_rows(ctx, name)


def atomic_write(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT / "k3_decoder_sweep_meta.json")
    args = ap.parse_args(argv)
    t0 = time.time()

    ctx = cg.context()
    baseline = cg.baseline(ctx)
    ref = float(baseline["baseline_nm"])
    if abs(ref - cg.REF) >= 1e-9:
        raise RuntimeError(f"REF drift: {ref} != {cg.REF}")
    print(f"REF reproduced: {ref:.16f}", flush=True)

    # Bit-exact sampler check at k=2 before any new regime is evaluated.
    gs = k_groups(np.arange(ctx["N"]), ctx, 2)
    for sd in CANON_SEEDS:
        if not np.array_equal(
            sample_k(gs, sd, 2), cg.sample(cg.k2_groups(np.arange(ctx["N"]), ctx), sd)
        ):
            raise RuntimeError(f"k=2 sampler mismatch at seed {sd}")

    sets = build_signal_sets()
    report: dict[str, Any] = {
        "protocol": "predeclared_k1_k2_k3_oracle_groups_argmax_and_exact_class_distinct",
        "note": "Subsampling/decoder only change; TS-pinned cross-fitted NM weights "
        "are exactly canonical_gate.gate_nm. No outer0 tuning, no seed selection.",
        "baseline_ref": cg.REF,
        "baseline_reproduced": ref,
        "k_values": list(K_VALUES),
        "seed_blocks": {"canonical": [0, 15], "fresh8000": [8000, 8015]},
        "decoders": {
            "argmax": "plain argmax over sampled logits (all k)",
            "distinct": "label-free exact rectangular class-distinct linear_sum_assignment "
            "(k>=2); NOT the canonical top-4 restricted --distinct decoder",
        },
        "pass_bar": PASS_BAR,
        "historical_reference": {
            "exp121_k2_argmax": 0.6388,
            "exp121_k2_hungarian": 0.6431,
            "exp121_k3_argmax": 0.6351,
            "exp121_k3_hungarian": 0.6470,
        },
        "signal_sets": {k: list(v) for k, v in SIGNAL_SETS.items()},
        "reproduction": {},
        "results": {},
    }

    for label, Z in sets.items():
        canon_gate, _ = cg.gate_nm(Z, ctx)
        expected = EXPECTED_CANON[label]
        W = m257.crossfit_weights(Z, ctx, fit_rows=None)
        canon_sweep = score_in_fold_k(W, ctx, 2, CANON_SEEDS, "argmax")["mean"]
        if abs(canon_sweep - canon_gate) >= 1e-9:
            raise RuntimeError(f"{label}: k=2 argmax sweep {canon_sweep} != gate {canon_gate}")
        report["reproduction"][label] = {
            "gate_nm": canon_gate,
            "historical_expected": expected,
            "abs_diff_gate_vs_history": abs(canon_gate - expected),
            "sweep_k2_argmax_canon": canon_sweep,
            "abs_diff_gate_vs_sweep": abs(canon_gate - canon_sweep),
        }
        print(
            f"{label:12s} gate={canon_gate:.9f} sweep_k2={canon_sweep:.9f} "
            f"diff={abs(canon_gate - canon_sweep):.2e}",
            flush=True,
        )

        W_outer = {
            name: m257.crossfit_weights(
                Z, ctx, fit_rows=np.setdiff1d(np.arange(ctx["N"]), outer_rows(ctx, name))
            )
            for name in OUTER_FOLDS
        }
        entry: dict[str, Any] = {"in_fold": {}, "outer": {}}
        for block_name, seeds in (("canonical_0_15", CANON_SEEDS), ("fresh_8000_15", FRESH_SEEDS)):
            block: dict[str, Any] = {}
            for k in K_VALUES:
                for dec in decoders_for(k):
                    block[cell_key(k, dec)] = score_in_fold_k(W, ctx, k, seeds, dec)
            entry["in_fold"][block_name] = block
        for name in OUTER_FOLDS:
            rows = outer_rows(ctx, name)
            fold: dict[str, Any] = {"n_rows": int(len(rows))}
            for k in K_VALUES:
                for dec in decoders_for(k):
                    fold[cell_key(k, dec)] = score_from_w_k(
                        W_outer[name], ctx, rows, k, FRESH_SEEDS, dec
                    )
            entry["outer"][name] = fold
        summary: dict[str, Any] = {}
        for k in K_VALUES:
            for dec in decoders_for(k):
                key = cell_key(k, dec)
                vals = [entry["outer"][n][key]["mean"] for n in OUTER_FOLDS]
                summary[key] = {
                    "mean": float(np.mean(vals)),
                    "min": float(np.min(vals)),
                    "n_ge_0765": int(sum(v >= PASS_BAR for v in vals)),
                    "per_fold": {n: vals[i] for i, n in enumerate(OUTER_FOLDS)},
                }
        entry["outer_summary"] = summary
        report["results"][label] = entry
        atomic_write(args.out, report)

    # Verdict: strict deployment stability = both in-fold blocks AND the
    # prompt-disjoint mean >= bar, with >=3/4 outer folds >= bar.
    winners: list[str] = []
    k3_fresh_pass: list[str] = []
    k3_outer_mean_pass: list[str] = []
    k3_outer_min_pass: list[str] = []
    overstates_fresh: list[dict[str, Any]] = []
    overstates_canon: list[dict[str, Any]] = []
    for label, entry in report["results"].items():
        for k in K_VALUES:
            for dec in decoders_for(k):
                key = cell_key(k, dec)
                ic = entry["in_fold"]["canonical_0_15"][key]["mean"]
                ifr = entry["in_fold"]["fresh_8000_15"][key]["mean"]
                o = entry["outer_summary"][key]
                stable = bool(
                    ic >= PASS_BAR
                    and ifr >= PASS_BAR
                    and o["mean"] >= PASS_BAR
                    and o["n_ge_0765"] >= 3
                )
                if k == 3 and stable:
                    winners.append(f"{label}|{key}")
                if k == 3:
                    if ifr >= PASS_BAR:
                        k3_fresh_pass.append(f"{label}|{key}")
                    if o["mean"] >= PASS_BAR:
                        k3_outer_mean_pass.append(f"{label}|{key}")
                    if o["min"] >= PASS_BAR:
                        k3_outer_min_pass.append(f"{label}|{key}")
                    for block, store in (
                        ("fresh_8000_15", overstates_fresh),
                        ("canonical_0_15", overstates_canon),
                    ):
                        k2 = entry["in_fold"][block][cell_key(2, dec)]["mean"]
                        k3 = entry["in_fold"][block][cell_key(3, dec)]["mean"]
                        store.append(
                            {
                                "signal": label,
                                "decoder": dec,
                                "block": block,
                                "k2": k2,
                                "k3": k3,
                                "k2_minus_k3": k2 - k3,
                                "overstates_by_gt_0.01": bool(k2 - k3 > 0.01),
                            }
                        )
    report["verdict"] = {
        "k3_stable_ge_0765_cells": winners,
        "any_k3_regime_stably_ge_0765": bool(winners),
        "k3_fresh_infold_ge_0765_cells": k3_fresh_pass,
        "k3_outer_mean_ge_0765_cells": k3_outer_mean_pass,
        "k3_outer_min_ge_0765_cells": k3_outer_min_pass,
        "k2_vs_k3_in_fold_fresh": overstates_fresh,
        "k2_vs_k3_in_fold_canonical": overstates_canon,
        "any_k2_canonical_point_estimate_overstates_k3_by_gt_0.01": any(
            x["overstates_by_gt_0.01"] for x in overstates_canon
        ),
        "any_k2_fresh_point_estimate_overstates_k3_by_gt_0.01": any(
            x["overstates_by_gt_0.01"] for x in overstates_fresh
        ),
        "deployment_match_note": "k=3 with exact class-distinct is the closest label-free "
        "match to 1-3 unseen passages/prompt; oracle prompt groups "
        "still upper-bound text-inferred grouping (§47) AND guarantee "
        "3 distinct true models per prompt, unlike the hidden test.",
    }
    report["elapsed_s"] = float(time.time() - t0)
    atomic_write(args.out, report)
    print(f"saved {args.out} in {report['elapsed_s']:.1f}s", flush=True)
    print(json.dumps(report["verdict"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
