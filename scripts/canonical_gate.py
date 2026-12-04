#!/usr/bin/env python3
"""Single canonical CV gate entry point for Name That LLM.

Promoted from ``tmp/173_canonical_gate.py`` (the canonical scaffold used by the
guard scripts). Protocol: prompt-grouped k=2 cross-fitted Balanced Accuracy,
Nelder-Mead weights fitted on 4 folds and scored on the 5th, all signals
z-scored, TS pinned at 0.45. The baseline MUST reproduce REF; drift aborts.

Examples::

    .venv/bin/python scripts/canonical_gate.py                 # baseline + distinct
    .venv/bin/python scripts/canonical_gate.py --signal assets/outputs/my14b_custom_oof_logits.npy \
        --name my14b --out assets/outputs/my14b_gate.json     # F1/F2/F3 guard

Importable API: ``context()``, ``base_z()``, ``baseline()``, ``gate_nm()``,
``gate_ce()``, ``guarded_accept()``. Heavy asset loading is lazy (on first use),
so importing this module for its constants/helpers is cheap.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
MIRROR = ROOT / "assets" / "inputs" / "oof_mirror"

CLASSES = [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
]
HALLEY = [
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "qwen3.8-max",
    "glm-5.3",
    "glm-5.3-flash",
    "kimi-k3",
]
REF = 0.7436545527933395  # frozen baseline, must reproduce before any claim
CLEAN_REF_OUTER0 = 0.4838
K = len(CLASSES)
FIX = {"TS": 0.45}
# Fixed-weight 12-signal reference used for the F2 (correlation) guard.
BASE_REFERENCE_WEIGHTS = {
    "U": 0.010,
    "T": 0.028,
    "C24": 0.094,
    "MIS": 0.069,
    "OLM": 0.011,
    "MB": 0.047,
    "L3": 0.056,
    "Q14": 0.019,
    "Q8": 0.084,
    "TSVM": 0.014,
    "LGB": 0.046,
    "TS": 0.45,
}


class GateError(RuntimeError):
    """Raised on data drift, bad signals or broken gate invariants."""


def normz(X: np.ndarray) -> np.ndarray:
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-6)


@lru_cache(maxsize=1)
def context() -> dict[str, Any]:
    """Load train labels, prompt groups, folds and the outer0 mask once."""
    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    y = np.array([CLASSES.index(m) for m in train["model"]])
    g = train["prompt_id"].values
    n = len(train)
    id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}
    folds = np.load(ROOT / "assets/inputs/utkarsh/ntl_lora_v3/folds.npy")
    prompts = list(dict.fromkeys(g))
    groups = [np.where(g == p)[0] for p in prompts]
    outer0_ids = np.load(
        ROOT / "assets/inputs/second_split/ntl-lora24-fivefold-training/lora24/outer0/"
        "validation_features.npz",
        allow_pickle=True,
    )["ids"].tolist()
    o0 = np.array([id2row[i] for i in outer0_ids])
    m0 = np.zeros(n, dtype=bool)
    m0[o0] = True
    return {
        "train": train,
        "y": y,
        "g": g,
        "N": n,
        "id2row": id2row,
        "folds": folds,
        "groups": groups,
        "o0": o0,
        "m0": m0,
    }


def load_csv(path: Path, ctx: dict[str, Any]) -> np.ndarray:
    """Scatter a prediction CSV into train-row order by `id`, never by file order."""
    d = pd.read_csv(path)
    cols = list(d.columns)
    q = np.full((ctx["N"], K), np.nan)
    cmap = [next((x for x in [c, "p_" + c, "pred_" + c] if x in cols), None) for c in CLASSES]
    if not all(x is not None for x in cmap):
        raise GateError(f"missing class columns in {path}")
    values = d[cmap].values.astype(float)
    ids = d["id"].astype(str).values
    for i in range(len(d)):
        q[ctx["id2row"][ids[i]]] = values[i]
    if not np.isfinite(q).all():
        raise GateError(f"partial train-row coverage in {path}")
    return np.log(np.clip(q, 1e-10, 1))


def halley(path: Path, ctx: dict[str, Any], log: bool = True) -> np.ndarray:
    """Load a halley-family OOF matrix and permute HALLEY -> CLASSES exactly once."""
    a = np.asarray(np.load(path), dtype=float)
    if a.ndim == 3:
        a = a.mean(0)
    if a.shape != (ctx["N"], K):
        raise GateError(f"{path}: expected shape {(ctx['N'], K)}, got {a.shape}")
    a = a[:, [HALLEY.index(c) for c in CLASSES]]
    return np.log(np.clip(a, 1e-12, 1)) if log else a


def q35_component(ctx: dict[str, Any], name: str = "qwen14_center") -> np.ndarray:
    z = np.load(MIRROR / "assets__inputs__q35_oof__oof_predictions.npz", allow_pickle=True)
    names, classes = list(z["component_names"]), list(z["classes"])
    a = z["components"][names.index(name)].mean(0).astype(float)
    return a[:, [classes.index(c) for c in CLASSES]]


_BASE_Z: dict[str, np.ndarray] | None = None


def base_signals(ctx: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
    """Build the 12 z-scored base OOF signals (cached in a module global)."""
    global _BASE_Z
    if _BASE_Z is not None:
        return _BASE_Z
    ctx = ctx or context()
    u = ROOT / "assets/inputs/utkarsh/ntl_lora_v3"
    d1 = ROOT / "assets/inputs/new_oof"
    d2 = ROOT / "assets/inputs/new_oof2"
    d = ROOT / "assets/inputs/heads_fast/name-that-llm-train-lora24-s7/lora_out"
    c24 = np.full((ctx["N"], K), np.nan)
    for j in range(5):
        zz = np.load(d / f"job_{j}/valid_features.npz", allow_pickle=True)
        ids, features = zz["ids"].tolist(), zz["features"].astype(float)
        r = np.load(d / f"job_{j}/readouts.npz", allow_pickle=True)
        p2 = [list(r["classes"]).index(c) for c in CLASSES]
        gg = np.array([ctx["train"].set_index("id").loc[i, "prompt_id"] for i in ids])
        gr = [np.where(gg == p)[0] for p in dict.fromkeys(gg)]
        fc = features.copy()
        for ix in gr:
            fc[ix] -= features[ix].mean(0)
        rr = np.array([ctx["id2row"][i] for i in ids])
        c24[rr] = (fc @ r["center_coef"].T + r["center_intercept"])[:, p2]
    if not np.isfinite(c24).all():
        raise GateError("C24 signal has non-finite rows")
    base = {
        "U": np.load(u / "lora_oof_logits.npy").astype(float),
        "T": np.load(u / "tfidf_oof_scores.npy").astype(float),
        "C24": c24,
        "MIS": load_csv(d1 / "oof_mistral7b.csv", ctx),
        "OLM": load_csv(d1 / "oof_olmo2_7b.csv", ctx),
        "MB": np.load(OUT / "modernbert_oof_logits.npy").astype(float),
        "L3": load_csv(d2 / "oof_llama3_8b_lora.csv", ctx),
        "Q14": load_csv(d2 / "oof_qwen3_14b_lora.csv", ctx),
        "Q8": load_csv(d2 / "oof_qwen3_8b_lora.csv", ctx),
        "TSVM": load_csv(d2 / "oof_tfidf_svm.csv", ctx),
        "LGB": load_csv(d2 / "ens3_lgbm_w3_oof_proba.csv", ctx),
        "TS": np.load(MIRROR / "assets__outputs__ts14b_oof_logits.npy").astype(float),
    }
    for name, value in base.items():
        if value.shape != (ctx["N"], K) or not np.isfinite(value).all():
            raise GateError(f"base signal {name} failed shape/finite assertion")
    _BASE_Z = {k: normz(v) for k, v in base.items()}
    return _BASE_Z


def base_z(ctx: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
    return base_signals(ctx)


def k2_groups(rows: np.ndarray, ctx: dict[str, Any]) -> list[np.ndarray]:
    rs = set(rows.tolist())
    return [
        np.intersect1d(idx, np.array(sorted(rs)))
        for idx in ctx["groups"]
        if len(np.intersect1d(idx, np.array(sorted(rs)))) >= 2
    ]


def sample(gs: list[np.ndarray], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sel: list[int] = []
    for idx in gs:
        sel.extend(rng.choice(idx, size=min(2, len(idx)), replace=False).tolist())
    return np.array(sel)


def build_w(
    names: list[str], v: np.ndarray, fixed_idx: dict[int, float], psum: float
) -> np.ndarray:
    w = np.zeros(len(names))
    for i, val in fixed_idx.items():
        w[i] = val
    v = np.abs(v)
    v /= v.sum() + 1e-9
    free = [j for j in range(len(names)) if j not in fixed_idx]
    for i, j in enumerate(free):
        w[j] = v[i] * (1.0 - psum)
    return w


def score_from_w(
    W: np.ndarray, ctx: dict[str, Any], distinct: bool = False
) -> tuple[float, dict[int, float]]:
    y, folds = ctx["y"], ctx["folds"]
    detail: dict[int, float] = {}
    for f in range(5):
        te = np.where(folds == f)[0]
        logits = np.sum(W[:, te], axis=0)
        accs = []
        for sd in range(16):
            s = sample(k2_groups(te, ctx), sd)
            loc = np.array([np.where(te == r)[0][0] for r in s])
            if distinct:
                pred = logits[loc].argmax(1).copy()
                for grp in k2_groups(s, ctx):
                    ii = [np.where(s == r)[0][0] for r in grp]
                    if len(ii) == 2 and pred[ii[0]] == pred[ii[1]]:
                        old = pred[ii[0]]
                        la, lb = logits[loc[ii[0]]], logits[loc[ii[1]]]
                        aa = np.argsort(la)[::-1][:4]
                        bb = np.argsort(lb)[::-1][:4]
                        best = None
                        for ca in aa:
                            if ca == old:
                                continue
                            for cb in bb:
                                if cb == old:
                                    continue
                                val = la[ca] + lb[cb]
                                if best is None or val > best[0]:
                                    best = (val, ca, cb)
                        if best is not None:
                            pred[ii[0]], pred[ii[1]] = best[1], best[2]
                accs.append(float(balanced_accuracy_score(y[s], pred)))
            else:
                accs.append(float(balanced_accuracy_score(y[s], logits[loc].argmax(1))))
        detail[f] = float(np.mean(accs))
    return float(np.mean(list(detail.values()))), detail


def gate_nm(
    Z: dict[str, np.ndarray], ctx: dict[str, Any], distinct: bool = False
) -> tuple[float, dict[int, float]]:
    names = list(Z.keys())
    fixed_idx = {names.index(k): v for k, v in FIX.items() if k in names}
    free = [i for i in range(len(names)) if i not in fixed_idx]
    psum = sum(fixed_idx.values())
    y, folds = ctx["y"], ctx["folds"]
    W = np.zeros((len(names), ctx["N"], K))
    for f in range(5):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        xtr = np.stack([Z[k][tr] for k in names], axis=0)

        def loss(v: np.ndarray, tr: np.ndarray = tr, xtr: np.ndarray = xtr) -> float:
            w = build_w(names, v, fixed_idx, psum)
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
                best_val, best = -rr.fun, build_w(names, rr.x, fixed_idx, psum)
        if best is None:
            raise GateError("Nelder-Mead produced no usable weights")
        for i, k in enumerate(names):
            W[i][te] = best[i] * Z[k][te]
    return score_from_w(W, ctx, distinct=distinct)


def gate_ce(
    Z: dict[str, np.ndarray],
    ctx: dict[str, Any],
    T: float = 1.0,
    pin: bool = True,
    distinct: bool = False,
) -> tuple[float, dict[int, float]]:
    names = list(Z.keys())
    fixed = {names.index(k): v for k, v in FIX.items() if k in names} if pin else {}
    free = [i for i in range(len(names)) if i not in fixed]
    psum = sum(fixed.values())
    y, folds = ctx["y"], ctx["folds"]
    W = np.zeros((len(names), ctx["N"], K))
    for f in range(5):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        x = np.stack([Z[k][tr] for k in names], axis=0)
        yt = y[tr]

        def unpack(v: np.ndarray) -> np.ndarray:
            w = np.zeros(len(names))
            for i, val in fixed.items():
                w[i] = val
            v = np.abs(v)
            v /= v.sum() + 1e-9
            for i, j in enumerate(free):
                w[j] = v[i] * (1.0 - psum)
            return w

        def obj(v: np.ndarray, x: np.ndarray = x, yt: np.ndarray = yt) -> float:
            lg = np.tensordot(unpack(v), x, axes=1) / T
            lg -= lg.max(1, keepdims=True)
            return (-lg[np.arange(len(yt)), yt] + logsumexp(lg, axis=1)).mean()

        best, best_val = None, float("inf")
        for seed in range(3):
            r = minimize(
                obj,
                np.random.default_rng(seed).random(len(free)),
                method="SLSQP",
                bounds=[(0, 1)] * len(free),
                constraints=[{"type": "eq", "fun": lambda v: np.sum(np.abs(v)) - 1}],
                options={"maxiter": 150, "ftol": 1e-8},
            )
            if r.fun < best_val:
                best_val, best = r.fun, unpack(r.x)
        if best is None:
            raise GateError("cross-entropy fit produced no usable weights")
        for i, k in enumerate(names):
            W[i][te] = best[i] * Z[k][te]
    return score_from_w(W, ctx, distinct=distinct)


def baseline(ctx: dict[str, Any] | None = None) -> dict[str, Any]:
    """Reproduce and assert the frozen baseline; fail loudly on drift."""
    ctx = ctx or context()
    z = base_z(ctx)
    score, folds = gate_nm(z, ctx)
    if abs(score - REF) >= 1e-6:
        raise GateError(f"baseline drift: {score:.9f} != REF {REF}")
    distinct, _ = gate_nm(z, ctx, distinct=True)
    baseref = sum(w * z[k] for k, w in BASE_REFERENCE_WEIGHTS.items())
    return {
        "baseline_nm": score,
        "distinct": distinct,
        "folds": folds,
        "reference": REF,
        "base_reference": baseref,
        "signals": z,
    }


def guarded_accept(
    signal: np.ndarray,
    name: str = "CAND",
    ctx: dict[str, Any] | None = None,
    base: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """F1/F2/F3 guard for a candidate (N, K) OOF matrix in CLASSES order."""
    ctx = ctx or context()
    base = base or baseline(ctx)
    signal = np.asarray(signal, dtype=float)
    if signal.shape != (ctx["N"], K) or not np.isfinite(signal).all():
        raise GateError(f"{name}: expected finite {(ctx['N'], K)} matrix, got {signal.shape}")
    z = normz(signal)
    f1 = float((signal[ctx["m0"]].argmax(1) == ctx["y"][ctx["m0"]]).mean())
    corr = float(np.corrcoef(z.ravel(), base["base_reference"].ravel())[0, 1])
    trial = dict(base["signals"])
    trial["CAND"] = z
    gain, _ = gate_nm(trial, ctx)
    return {
        "signal": name,
        "outer0": f1,
        "corr": corr,
        "gate": gain,
        "baseline": base["baseline_nm"],
        "gain": gain - base["baseline_nm"],
        "F1": bool(f1 < 0.75),
        "F2": bool(corr < 0.88),
        "F3": bool(gain - base["baseline_nm"] > 0.005),
        "all_guards_pass": bool(f1 < 0.75 and corr < 0.88 and gain - base["baseline_nm"] > 0.005),
    }


def atomic(name: str, obj: dict[str, Any]) -> Path:
    p = OUT / name
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    t.replace(p)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Canonical k=2 cross-fitted CV gate")
    parser.add_argument("--signal", type=Path, help="candidate OOF .npy (CLASSES column order)")
    parser.add_argument("--name", default="CAND", help="candidate name for the meta report")
    parser.add_argument("--out", type=Path, help="write JSON report here (default: auto)")
    parser.add_argument(
        "--distinct", action="store_true", help="include the distinct decoder score"
    )
    args = parser.parse_args(argv)

    t0 = time.time()
    try:
        ctx = context()
        base = baseline(ctx)
        report: dict[str, Any] = {
            "baseline_nm": base["baseline_nm"],
            "reference": REF,
            "distinct": base["distinct"],
            "per_fold": base["folds"],
        }
        if args.signal is not None:
            report["guard"] = guarded_accept(np.load(args.signal), args.name, ctx, base)
        out = args.out or OUT / (
            f"canonical_gate_{args.name}.json" if args.signal else "canonical_gate_baseline.json"
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic_out = out.with_suffix(".json.tmp")
        atomic_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        atomic_out.replace(out)
    except (GateError, OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(report, indent=2))
    print(f"elapsed {time.time() - t0:.1f}s -> {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
