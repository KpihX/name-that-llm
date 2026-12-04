#!/usr/bin/env python3
"""Family-distinct k=2 decoder on verified OOF logits (POST-PROCESSING, not the canonical gate).

Hypothesis: a 2-row prompt draw should not be decoded twice into the same model
family. Public post-mortems attribute ~58% of errors to wrong siblings inside the
correct family, so a family-diversity prior might improve k=2 balanced accuracy.
This is a *decoder* variant: every ensemble weight is reproduced bit-for-bit from
``canonical_gate.gate_nm`` / ``tmp/246_candidate_multisplit.fit_weights`` and only
the argmax rule over each 2-row group changes.

Pre-declared decoders (NO tuning, no outer0 information used):
  * ``argmax``          : plain argmax (canonical reference).
  * ``class_distinct``  : if the two argmax classes collide, solve the exact
                          2x18 assignment maximising la[c0]+lb[c1] with c0 != c1
                          (the "class-distinct 2x18 Hungarian" variant).
  * ``family_distinct`` : if the two argmax classes are in the SAME family,
                          solve the exact 2x18 assignment with fam(c0) != fam(c1);
                          otherwise keep the argmax pair.
  * ``soft_family_b``   : for b in {0.25, 0.5, 1.0}, solve the exact 2x18
                          assignment maximising la[c0]+lb[c1] - b * 1[same family]
                          on EVERY 2-row group (soft relaxation of the constraint).

Family taxonomy is derived from the public model names only (zero label data):
claude (5), gemini (4), glm (2), gpt (5), kimi (1), qwen (1).  Singleton families
cannot form a same-family pair under a distinctness rule, so the binding families
are exactly claude / gpt / gemini / glm.

Usage::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/320_family_distinct_decoder.py \
        --out assets/outputs/family_distinct_decoder_meta.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
K = cg.K

# ---------------------------------------------------------------------------
# Public model-name family taxonomy (no labels, no test data, no fitting).
# ---------------------------------------------------------------------------
FAMILY_OF: dict[str, str] = {}
for _c in cg.CLASSES:
    if _c.startswith("claude-"):
        FAMILY_OF[_c] = "claude"
    elif _c.startswith("gemini-"):
        FAMILY_OF[_c] = "gemini"
    elif _c.startswith("glm-"):
        FAMILY_OF[_c] = "glm"
    elif _c.startswith("gpt-"):
        FAMILY_OF[_c] = "gpt"
    elif _c.startswith("kimi-"):
        FAMILY_OF[_c] = "kimi"
    elif _c.startswith("qwen"):
        FAMILY_OF[_c] = "qwen"
    else:  # fail loudly on an unknown model instead of guessing a family
        raise ValueError(f"unknown family for class {_c}")
FAM_NAMES = ["claude", "gemini", "glm", "gpt", "kimi", "qwen"]
FAM_ID = np.array([FAM_NAMES.index(FAMILY_OF[c]) for c in cg.CLASSES], dtype=int)
FAMILY_SIZES = {f: int((FAM_ID == i).sum()) for i, f in enumerate(FAM_NAMES)}

BETAS = (0.25, 0.50, 1.00)
DECODERS = ["argmax", "class_distinct", "family_distinct"] + [f"soft_family_{b:.2f}" for b in BETAS]

SEEDS_CANONICAL = tuple(range(0, 16))
SEEDS_FRESH = tuple(range(8000, 8016))

# Reference values from docs/STATE.md (asserted, never tuned).
REF_CLAIMS = {
    "base12": cg.REF,
    "pb115": 0.7501685093597624,
    "pb115+lo+lg+e2+p2x_g1+q8n": 0.768610197667,
    "glm0.60+pb115+lo+lg+e2+p2x_g1+q8n": 0.778470411,
}


# ---------------------------------------------------------------------------
# Local imports of the numbered helper scripts (not importable module names).
# ---------------------------------------------------------------------------
def _load_local(name: str, filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "tmp" / filename)
    if spec is None or spec.loader is None:
        raise ImportError(filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sc = _load_local("sc320", "250_signal_combo.py")
ms = _load_local("ms320", "246_candidate_multisplit.py")


# ---------------------------------------------------------------------------
# Decoders — exact 2x18 assignment by exhaustive 324-pair maximisation
# (mathematically identical to linear_sum_assignment on a 2x18 cost matrix).
# ---------------------------------------------------------------------------
def decode_pair(la: np.ndarray, lb: np.ndarray, decoder: str) -> tuple[int, int]:
    """Decode one 2-row group from its two (18,) logit vectors.

    Args:
        la: logits of the first passage, CLASSES order.
        lb: logits of the second passage, CLASSES order.
        decoder: one of ``DECODERS``.

    Returns:
        ``(predicted_class_index_row0, predicted_class_index_row1)``.

    Examples::

        >>> a = np.zeros(18); b = np.zeros(18)
        >>> a[0], b[0] = 3.0, 2.0
        >>> decode_pair(a, b, 'argmax')
        (0, 0)
        >>> decode_pair(a, b, 'class_distinct')[0] != decode_pair(a, b, 'class_distinct')[1]
        True
        >>> decode_pair(a, b, 'family_distinct')[0] != decode_pair(a, b, 'family_distinct')[1]
        True
    """
    ca = int(np.argmax(la))
    cb = int(np.argmax(lb))
    if decoder == "argmax":
        return ca, cb

    vals = la[:, None] + lb[None, :]  # (18, 18): row0 class i, row1 class j
    if decoder == "class_distinct":
        if ca != cb:
            return ca, cb
        cand = np.where(~np.eye(K, dtype=bool), vals, -np.inf)
        i, j = np.unravel_index(int(np.argmax(cand)), cand.shape)
        return int(i), int(j)

    if decoder == "family_distinct":
        if FAM_ID[ca] != FAM_ID[cb]:
            return ca, cb
        diff_fam = FAM_ID[:, None] != FAM_ID[None, :]
        cand = np.where(diff_fam, vals, -np.inf)
        i, j = np.unravel_index(int(np.argmax(cand)), cand.shape)
        return int(i), int(j)

    if decoder.startswith("soft_family_"):
        beta = float(decoder.rsplit("_", 1)[1])
        same = FAM_ID[:, None] == FAM_ID[None, :]
        obj = vals - beta * same
        i, j = np.unravel_index(int(np.argmax(obj)), obj.shape)
        return int(i), int(j)

    raise ValueError(f"unknown decoder {decoder}")


def score_draw(
    logits_local: np.ndarray,
    s: np.ndarray,
    ctx: dict[str, Any],
    decoder: str,
) -> float:
    """Balanced accuracy of one k=2 draw with a given decoder."""
    pred = logits_local.argmax(1).copy()
    pos = {int(r): i for i, r in enumerate(s)}
    for grp in cg.k2_groups(s, ctx):
        if len(grp) == 2:
            i0, i1 = pos[int(grp[0])], pos[int(grp[1])]
            pred[i0], pred[i1] = decode_pair(logits_local[i0], logits_local[i1], decoder)
    return float(balanced_accuracy_score(ctx["y"][s], pred))


def score_rows(
    W: np.ndarray,
    ctx: dict[str, Any],
    rows: np.ndarray,
    decoder: str,
    seeds: tuple[int, ...],
) -> tuple[float, dict[int, float]]:
    """Mean k=2 BA of a weighted logit array over the given seeds and rows."""
    te = np.sort(rows)
    logits = np.sum(W[:, te], axis=0)
    grp = cg.k2_groups(te, ctx)
    lookup = {int(r): i for i, r in enumerate(te)}
    detail: dict[int, float] = {}
    for sd in seeds:
        s = cg.sample(grp, sd)
        loc = np.array([lookup[int(r)] for r in s], dtype=int)
        detail[sd] = score_draw(logits[loc], s, ctx, decoder)
    return float(np.mean(list(detail.values()))), detail


def score_infold(
    W: np.ndarray, ctx: dict[str, Any], decoder: str, seeds: tuple[int, ...]
) -> tuple[float, dict[int, float]]:
    """In-fold protocol of ``canonical_gate.score_from_w``, decoder pluggable."""
    by_fold: dict[int, float] = {}
    for f in range(5):
        te = np.where(ctx["folds"] == f)[0]
        by_fold[f] = score_rows(W, ctx, te, decoder, seeds)[0]
    return float(np.mean(list(by_fold.values()))), by_fold


def fit_infold(Z: dict[str, np.ndarray], ctx: dict[str, Any]) -> np.ndarray:
    """Byte-for-byte replica of the weight fit inside ``cg.gate_nm``."""
    names = list(Z.keys())
    fixed_idx = {names.index(k): v for k, v in cg.FIX.items() if k in names}
    free = [i for i in range(len(names)) if i not in fixed_idx]
    psum = sum(fixed_idx.values())
    y, folds = ctx["y"], ctx["folds"]
    W = np.zeros((len(names), ctx["N"], K))
    for f in range(5):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        xtr = np.stack([Z[k][tr] for k in names], axis=0)

        def loss(v: np.ndarray, tr: np.ndarray = tr, xtr: np.ndarray = xtr) -> float:
            w = cg.build_w(names, v, fixed_idx, psum)
            return -balanced_accuracy_score(y[tr], np.tensordot(w, xtr, axes=1).argmax(1))

        best, best_val = None, -1.0
        for seed in range(4):
            rr = minimize(
                loss,
                np.random.default_rng(seed).random(len(free)),
                method="Nelder-Mead",
                options={"maxiter": 70},
            )
            if -rr.fun > best_val:
                best_val, best = -rr.fun, cg.build_w(names, rr.x, fixed_idx, psum)
        if best is None:
            raise RuntimeError("Nelder-Mead produced no usable weights")
        for i, k in enumerate(names):
            W[i][te] = best[i] * Z[k][te]
    return W


# ---------------------------------------------------------------------------
# Signal assembly — identical key order to the reference combo scripts.
# ---------------------------------------------------------------------------
def build_signals() -> tuple[dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """Return the four pre-declared signal dicts and the reference claims."""
    base = cg.base_z()
    cands = sc.load_candidates()
    glm60 = cg.normz(np.load(OUT / "glm_marginal_0.60_oof.npy"))

    def with_candidates(names: list[str]) -> dict[str, np.ndarray]:
        z = dict(base)
        for name in names:
            z[name] = cands[name]
        return z

    combos = {
        "base12": dict(base),
        "pb115": with_candidates(["pb115"]),
        "pb115+lo+lg+e2+p2x_g1+q8n": with_candidates(
            ["pb115", "lo", "lg", "e2", "p2x_g1", "q8n_plain"]
        ),
    }
    full = combos["pb115+lo+lg+e2+p2x_g1+q8n"]
    combos["glm0.60+pb115+lo+lg+e2+p2x_g1+q8n"] = dict(full)
    combos["glm0.60+pb115+lo+lg+e2+p2x_g1+q8n"]["glm"] = glm60
    return combos, base


def evaluate_combo(Z: dict[str, np.ndarray], ctx: dict[str, Any]) -> dict[str, Any]:
    """Fit once, score all pre-declared decoders in all three regimes."""
    base = cg.base_z(ctx)
    result: dict[str, Any] = {
        "signals": [n for n in Z if n not in base],
        "n_signals": len(Z),
        "regimes": {},
    }
    W = fit_infold(Z, ctx)
    for regime, seeds in (("infold_0_15", SEEDS_CANONICAL), ("infold_fresh_8000_15", SEEDS_FRESH)):
        scores: dict[str, float] = {}
        for dec in DECODERS:
            score, detail = score_infold(W, ctx, dec, seeds)
            scores[dec] = score
            result[f"{regime}_detail_{dec}"] = detail
        deltas = {d: scores[d] - scores["argmax"] for d in DECODERS}
        result["regimes"][regime] = {"ba": scores, "delta_vs_argmax": deltas}

    # Prompt-disjoint outer1-4, weights fit on the other four outer folds,
    # fresh RNG seeds 8000-8015 (ms.fit_weights is the §39/§47 exact fitter).
    outer: dict[str, Any] = {}
    scores_by_dec: dict[str, list[float]] = {d: [] for d in DECODERS}
    for fold in ("outer1", "outer2", "outer3", "outer4"):
        rows = ms.outer_rows(ctx, fold)
        fit_rows = np.setdiff1d(np.arange(ctx["N"]), rows)
        W_out = ms.fit_weights(Z, ctx, fit_rows)
        per_fold: dict[str, float] = {}
        for dec in DECODERS:
            sc_fold = score_rows(W_out, ctx, rows, dec, SEEDS_FRESH)[0]
            scores_by_dec[dec].append(sc_fold)
            per_fold[dec] = sc_fold
        outer[fold] = {
            "n_rows": int(len(rows)),
            "ba": per_fold,
            "delta_vs_argmax": {d: per_fold[d] - per_fold["argmax"] for d in DECODERS},
        }
    means = {d: float(np.mean(v)) for d, v in scores_by_dec.items()}
    result["regimes"]["outer1_4_fresh"] = {
        "ba_mean": means,
        "delta_vs_argmax_mean": {d: means[d] - means["argmax"] for d in DECODERS},
        "per_fold": {f: outer[f] for f in ("outer1", "outer2", "outer3", "outer4")},
    }
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT / "family_distinct_decoder_meta.json")
    args = ap.parse_args(argv)

    ctx = cg.context()
    combos, _ = build_signals()
    report: dict[str, Any] = {
        "protocol": (
            "post-processing decoder variant; weights reproduced from "
            "canonical_gate.gate_nm and tmp/246.fit_weights; NO weight changes"
        ),
        "canonical_ref": cg.REF,
        "family_taxonomy": {
            "by_class": FAMILY_OF,
            "sizes": FAMILY_SIZES,
            "binding_families": [f for f in FAM_NAMES if FAMILY_SIZES[f] > 1],
        },
        "decoders": DECODERS,
        "seeds_canonical": list(SEEDS_CANONICAL),
        "seeds_fresh": list(SEEDS_FRESH),
        "guard": "F1/F2/F3 not applicable: this is a decoder, not a candidate signal",
        "reproductions": {},
        "combos": {},
    }

    for label, Z in combos.items():
        print(f"[{label}] fitting weights ...", flush=True)
        r = evaluate_combo(Z, ctx)
        report["combos"][label] = r
        ref = REF_CLAIMS[label]
        got = r["regimes"]["infold_0_15"]["ba"]["argmax"]
        tol = 1e-6
        if abs(got - ref) > tol:
            raise AssertionError(f"REF reproduction failed for {label}: {got!r} != {ref!r}")
        report["reproductions"][label] = {
            "claimed": ref,
            "reproduced": got,
            "abs_diff": abs(got - ref),
            "pass": True,
        }
        print(f"  reproduced {got:.12f} (delta {abs(got - ref):.2e})", flush=True)
        for reg in ("infold_0_15", "infold_fresh_8000_15", "outer1_4_fresh"):
            blk = r["regimes"][reg]
            ba = blk.get("ba", blk.get("ba_mean"))
            print("  " + reg + ": " + " ".join(f"{k}={v:.6f}" for k, v in ba.items()), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(f"{args.out.stem}.atomic.json")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(f"meta -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
