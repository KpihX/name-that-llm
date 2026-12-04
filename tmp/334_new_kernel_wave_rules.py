#!/usr/bin/env python3
"""Port two NEW label-free mechanisms from the pulled 2026-12-02 kernel wave.

Sources (pulled verbatim this cycle, tmp/new_kernel_wave/):
  * jtheyogi/exp28-stylometry-boundary-collision & jtheyogi/exp29-fast-comp-stack,
    cell 36: ``blind_neighbors`` / ``collision_step`` / ``apply_family_collision``
    -- a mutual-TFIDF-neighbor sibling-collision decoder. Text + logits only,
    ZERO labels in the rule; cut=0.16, weight=0.5, k=8 are the published constants.
  * kozykappa/0-730-glm-queue-ramp-curly-free-glm-queue, cell 26: the GLM queue
    ramp -- a per-row marginal-odds alpha that rises 0.50 -> 0.60 over queue
    positions 30%-40%, with curly-quote passages demoted to the back of the
    queue. Rebuilt on the already-fold-held PB115 OOF + frozen base stack; the
    only temperature fits are fold-local on unlabeled logits (as in tmp/311).

Protocol: canonical k=2 plain argmax vs rule on canonical seeds 0-15 and
untouched FRESH 8000-8015 / 16000-16015, in-fold (5 prompt-disjoint utkarsh
folds) plus prompt-disjoint outer1-4 with weights fit outside each outer fold.
Every ensemble weight is the exact canonical_gate.gate_nm cross-fitted fit
(TS pinned 0.45, 4 Nelder-Mead restarts, 70 iters). No outer0 tuning, no seed
selection, no test data, no feature-only/partial-coverage force-fit.

Light local CPU only (OMP_NUM_THREADS=1). No GPU, no xssh, no download.

Usage::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      .venv/bin/python tmp/334_new_kernel_wave_rules.py \
      --out assets/outputs/new_kernel_wave_meta.json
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
from scipy.special import log_softmax, softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
CANON = list(range(16))
FRESH8 = list(range(8000, 8016))
FRESH16 = list(range(16000, 16016))
OUTERS = ("outer1", "outer2", "outer3", "outer4")
PASS_BAR = 0.765


def _load(alias: str, rel: str) -> Any:
    spec = importlib.util.spec_from_file_location(alias, ROOT / rel)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {rel}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m321 = _load("k3_334", "tmp/321_k3_decoder_sweep.py")
m257 = _load("inferred_334", "tmp/257_pb115_inferred_groups.py")
m311 = _load("glmmarg_334", "tmp/311_glm_marginal_oof.py")


# ---------------- jtheyogi collision rule (verbatim, cell 36) -----------------

def blind_neighbors(texts: list[str], ids: list[str], k: int = 8) -> dict[str, list[tuple[int, float]]]:
    """Mutual top-k TF-IDF (word+char_wb) neighbor links; text only, no labels."""
    order = np.argsort(np.asarray(ids), kind="stable")
    ordered = np.asarray(texts)[order]
    words = TfidfVectorizer(
        ngram_range=(1, 2), stop_words="english", sublinear_tf=True,
        max_df=0.65, strip_accents="unicode", dtype=np.float32,
    ).fit_transform(ordered)
    chars = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(4, 5), min_df=2,
        sublinear_tf=True, max_features=160000, dtype=np.float32,
    ).fit_transform(ordered)
    top: list[tuple[np.ndarray, np.ndarray]] = []
    for lo in range(0, len(order), 128):
        hi = min(len(order), lo + 128)
        sim = 0.65 * (words[lo:hi] @ words.T).toarray() + 0.35 * (chars[lo:hi] @ chars.T).toarray()
        sim[np.arange(hi - lo), np.arange(lo, hi)] = -1.0
        loc = np.argsort(-sim, axis=1, kind="stable")[:, :k]
        top.extend(zip(loc, np.take_along_axis(sim, loc, axis=1)))
    near = [set(nbrs.tolist()) for nbrs, _ in top]
    links: dict[str, list[tuple[int, float]]] = {str(i): [] for i in ids}
    for i, (nbrs, scores) in enumerate(top):
        for j, s in zip(nbrs, scores):
            if i in near[j] and s >= 0.08:
                links[str(ids[order[i]])].append((int(order[j]), float(s)))
    return links


def collision_step(
    prob: np.ndarray, base: np.ndarray, cols: set[int],
    links: dict[str, list[tuple[int, float]]], ids: list[str],
    cut: float = 0.16, weight: float = 0.5,
) -> np.ndarray:
    """Frozen-state mutual-neighbor sibling exclusion inside one family."""
    top = np.argsort(-prob, axis=1, kind="stable")[:, :2]
    out = base.copy()
    for i, (a, b) in enumerate(top):
        if base[i] != a or a not in cols or b not in cols or prob[i, b] <= 0:
            continue
        margin = float(np.log(prob[i, a] / prob[i, b]))
        if margin >= np.log(4.0):
            continue
        support: list[float] = []
        for j, s in links[ids[i]]:
            if s < cut or base[j] != top[j, 0] or base[j] not in (a, b):
                continue
            odds = np.log(max(prob[j, a], 1e-12) / max(prob[j, b], 1e-12))
            conf = abs(odds)
            if conf < max(np.log(2.0), margin + 0.3) or prob[j, a] + prob[j, b] < 0.55:
                continue
            support.append(np.sign(odds) * min(2.0, conf) * min(1.0, s / (1.5 * cut)))
        if support and margin < weight * sum(support) / len(support):
            out[i] = b
    return out


def apply_collision(
    prob: np.ndarray, base_idx: np.ndarray, labels: list[str],
    links: dict[str, list[tuple[int, float]]], ids: list[str],
    cut: float = 0.16, weight: float = 0.5,
) -> np.ndarray:
    """Apply the three family passes exactly as in the pulled notebook."""
    updated = base_idx.copy()
    for prefix in ("gpt-", "claude-", "gemini-"):
        cols = {i for i, l in enumerate(labels) if l.startswith(prefix)}
        new = collision_step(prob, base_idx, cols, links, ids, cut=cut, weight=weight)
        updated[new != base_idx] = new[new != base_idx]
    return updated


# ---------------- kozykappa queue-ramp signal (cell 26) -----------------------

def build_ramp_signal(ctx: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """Rebuild the 0.50->0.60 curly-demoted GLM queue ramp as a (2699,18) delta."""
    labels = cg.CLASSES
    ll = np.asarray(np.load(OUT / "pb115_oof_logits.npy"), dtype=float)
    if ll.shape != (ctx["N"], cg.K) or not np.isfinite(ll).all():
        raise ValueError("PB115 OOF misaligned")
    z = cg.base_z(ctx)
    mixed = sum(float(w) * z[k] for k, w in cg.BASE_REFERENCE_WEIGHTS.items())
    zl = log_softmax(mixed, axis=1)
    folds = ctx["folds"]
    g53, gf = labels.index("glm-5.3"), labels.index("glm-5.3-flash")

    # Queue position: GLM mass over the frozen base stack; curly quotes demoted.
    mass = np.exp(zl[:, [g53, gf]]).sum(1)
    curly = ctx["train"]["text"].fillna("").astype(str).str.contains("[’‘“”]", regex=True).to_numpy()
    mass = np.where(curly, mass * 1e-9, mass)
    order = np.argsort(-mass, kind="stable")
    positions = np.empty(ctx["N"], dtype=int)
    positions[order] = np.arange(ctx["N"])
    fraction = positions / ctx["N"]
    ramp = np.clip((fraction - 0.30) / 0.10, 0.0, 1.0)

    marg = m311.marginal_logodds(ll, labels)
    nz = np.flatnonzero(np.abs(marg).sum(0) > 0)
    assert nz.tolist() == sorted([g53, gf]), "marginal term touched unexpected classes"

    delta = np.zeros_like(ll)
    w3r = np.zeros(ctx["N"])
    w18r = np.zeros(ctx["N"])
    for f in range(5):
        te = np.where(folds == f)[0]
        base_delta, info = m311.compute_hybrid_delta(
            zl[te], ll[te], labels, m311.W, m311.ENTROPY_REF,
            hybrid_alpha=0.50, marg_w=m311.MARG_W, marg_href=m311.MARG_HREF,
        )
        evidence = float(info["w3"]) * marg[te] - float(info["w18"]) * ll[te]
        delta[te] = base_delta + 0.10 * ramp[te, None] * evidence
        w3r[te] = float(info["w3"])
        w18r[te] = float(info["w18"])
    if not np.isfinite(delta).all():
        raise ValueError("non-finite ramp delta")
    diag = {
        "n_curly_demoted": int(curly.sum()),
        "n_ramped_rows": int(np.count_nonzero(ramp)),
        "max_ramp": float(ramp.max()),
        "mean_ramp": float(ramp.mean()),
        "mean_w3": float(w3r.mean()),
        "mean_w18": float(w18r.mean()),
        "alpha_base": 0.50,
        "alpha_max": 0.60,
    }
    return delta, diag


# ---------------- atomic + scoring helpers -----------------------------------

def atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    t = path.with_name(f"{path.stem}.atomic.npy")
    with t.open("wb") as fh:
        np.save(fh, arr)
    t.replace(path)


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = path.with_suffix(".json.tmp")
    t.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    t.replace(path)


def preds_with_rule(
    logits_rows: np.ndarray, rows: np.ndarray, ctx: dict[str, Any],
    links: dict[str, list[tuple[int, float]]], ids: list[str],
    rule: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (argmax_preds, rule_preds); ``ids`` are the row-set's own id strings."""
    prob = softmax(logits_rows, axis=1)
    base = prob.argmax(1)
    if rule == "argmax":
        return base, base.copy()
    if rule != "collision":
        raise ValueError(rule)
    ruled = apply_collision(prob, base, cg.CLASSES, links, ids)
    return base, ruled


def k2_score_preds(
    preds: np.ndarray, rows: np.ndarray, ctx: dict[str, Any], seeds: list[int]
) -> dict[str, Any]:
    """k=2 fold-wise balanced accuracy with a precomputed global prediction vector."""
    te = np.sort(rows)
    gs = m321.k_groups(te, ctx, 2)
    accs: list[float] = []
    for sd in seeds:
        s = m321.sample_k(gs, sd, 2)
        accs.append(float(balanced_accuracy_score(ctx["y"][s], preds[s])))
    return {"mean": float(np.mean(accs)), "std": float(np.std(accs)), "n_draws": len(accs)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT / "new_kernel_wave_meta.json")
    args = ap.parse_args(argv)
    t0 = time.time()
    ctx = cg.context()
    ref = float(cg.baseline(ctx)["baseline_nm"])
    assert abs(ref - cg.REF) < 1e-9, f"REF drift {ref}"
    print(f"REF reproduced: {ref:.16f}", flush=True)

    # Four pre-declared signal sets, identical to tmp/321 (bit-exact references).
    sets = m321.build_signal_sets()
    for label, expected in m321.EXPECTED_CANON.items():
        W = m257.crossfit_weights(sets[label], ctx)
        m = m321.score_in_fold_k(W, ctx, 2, CANON, "argmax")["mean"]
        assert abs(m - expected) < 1e-8, f"{label} canonical drift {m} != {expected}"
        print(f"  {label:12s} canonical reproduced {m:.9f}", flush=True)

    ids_all = ctx["train"]["id"].astype(str).tolist()
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    report: dict[str, Any] = {
        "wave": "2026-12-02 six pulled kernels",
        "protocol": "k=2 fold-wise argmax vs rule, canonical 0-15 + FRESH 8000/16000, outer1-4 fit-outside",
        "ref": cg.REF,
        "collision": {"source": "jtheyogi exp28/exp29 cell 36", "cut": 0.16, "weight": 0.5, "k": 8,
                      "leakage": "text TF-IDF mutual-neighbor links + logits; zero labels in rule"},
        "ramp": {"source": "kozykappa cell 26", "alpha_base": 0.50, "alpha_max": 0.60,
                 "leakage": "queue position from unlabeled base logits + curly text; fold-local temperature match"},
        "cells": {},
    }

    # ---- Rule 1: sibling-collision decoder -----------------------------------
    links_full = blind_neighbors(texts, ids_all, k=8)
    print(f"collision graph (all rows): {sum(len(v) for v in links_full.values())} mutual links", flush=True)
    for label in ("base12", "pb115", "sect45_full", "glm_combo"):
        Z = sets[label]
        W = m257.crossfit_weights(Z, ctx)
        LOGITS = W.sum(0)
        global_arg = LOGITS.argmax(1)
        _, global_col = preds_with_rule(LOGITS, np.arange(ctx["N"]), ctx, links_full, ids_all, "collision")
        cell: dict[str, Any] = {"n_flipped": int((global_col != global_arg).sum())}
        for bname, seeds in (("canonical", CANON), ("fresh8000", FRESH8), ("fresh16000", FRESH16)):
            out: dict[str, Any] = {}
            for f in range(5):
                te = np.where(ctx["folds"] == f)[0]
                out[str(f)] = {
                    "argmax": k2_score_preds(global_arg, te, ctx, seeds)["mean"],
                    "collision": k2_score_preds(global_col, te, ctx, seeds)["mean"],
                }
            cell[bname] = {
                "argmax": float(np.mean([v["argmax"] for v in out.values()])),
                "collision": float(np.mean([v["collision"] for v in out.values()])),
                "per_fold": out,
            }
        # Prompt-disjoint outer1-4; neighbour graph restricted to the outer rows
        # (all their weights were fit without that outer fold's labels).
        outer_summary: dict[str, Any] = {}
        for bname, seeds in (("fresh8000", FRESH8), ("fresh16000", FRESH16)):
            per: dict[str, dict[str, float]] = {}
            for name in OUTERS:
                rows = m257.outer_rows(ctx, name)
                Wo = m257.crossfit_weights(Z, ctx, fit_rows=np.setdiff1d(np.arange(ctx["N"]), rows))
                lo = Wo.sum(0)[rows]
                ag, co = preds_with_rule(
                    lo, rows, ctx,
                    blind_neighbors([texts[i] for i in rows], [ids_all[i] for i in rows], k=8),
                    [ids_all[i] for i in rows], "collision",
                )
                pa = np.full(ctx["N"], -1, dtype=int)
                pc = np.full(ctx["N"], -1, dtype=int)
                pa[rows], pc[rows] = ag, co
                per[name] = {
                    "argmax": k2_score_preds(pa, rows, ctx, seeds)["mean"],
                    "collision": k2_score_preds(pc, rows, ctx, seeds)["mean"],
                }
            outer_summary[bname] = {
                "argmax": float(np.mean([v["argmax"] for v in per.values()])),
                "collision": float(np.mean([v["collision"] for v in per.values()])),
                "per_fold": per,
            }
        cell["outer"] = outer_summary
        report["cells"][label] = cell
        print(
            f"  collision {label:12s} flips={cell['n_flipped']:4d} "
            f"canon {cell['canonical']['argmax']:.6f}->{cell['canonical']['collision']:.6f} "
            f"f8 {cell['fresh8000']['argmax']:.6f}->{cell['fresh8000']['collision']:.6f} "
            f"outer_f8 {outer_summary['fresh8000']['argmax']:.6f}->{outer_summary['fresh8000']['collision']:.6f}",
            flush=True,
        )

    # ---- Rule 2: GLM queue-ramp signal ---------------------------------------
    ramp, rdiag = build_ramp_signal(ctx)
    rp = OUT / "glm_queue_ramp_oof.npy"
    atomic_save_npy(rp, ramp)
    guard = cg.guarded_accept(ramp, "glm_queue_ramp", ctx)
    report["ramp"]["guard"] = guard
    report["ramp"]["diag"] = rdiag
    report["ramp"]["path"] = str(rp)
    print(f"  ramp guard: F1={guard['outer0']:.6f} F2={guard['corr']:.6f} "
          f"F3={guard['gain']:+.6f} gate={guard['gate']:.9f} pass={guard['all_guards_pass']}", flush=True)

    # Replace the constant-alpha GLM signal with the ramp in the §50/§60 combo.
    sets_ramp = dict(sets)
    zr = {k: v for k, v in sets["glm_combo"].items()}
    zr["glm"] = cg.normz(ramp)
    sets_ramp["glm_combo_ramp"] = zr
    ramp_cmp: dict[str, Any] = {}
    for label in ("glm_combo", "glm_combo_ramp"):
        Z = sets_ramp[label]
        cell2: dict[str, Any] = {}
        for bname, seeds in (("canonical", CANON), ("fresh8000", FRESH8), ("fresh16000", FRESH16)):
            W = m257.crossfit_weights(Z, ctx)
            cell2[bname] = m321.score_in_fold_k(W, ctx, 2, seeds, "argmax")["mean"]
        outer: dict[str, float] = {}
        for name in OUTERS:
            rows = m257.outer_rows(ctx, name)
            Wo = m257.crossfit_weights(Z, ctx, fit_rows=np.setdiff1d(np.arange(ctx["N"]), rows))
            pa = np.full(ctx["N"], -1, dtype=int)
            pa[rows] = Wo.sum(0)[rows].argmax(1)
            outer[name] = k2_score_preds(pa, rows, ctx, FRESH8)["mean"]
        cell2["outer_fresh8000"] = outer
        cell2["outer_mean_fresh8000"] = float(np.mean(list(outer.values())))
        ramp_cmp[label] = cell2
        print(
            f"  ramp combo {label:16s} canon={cell2['canonical']:.6f} "
            f"f8={cell2['fresh8000']:.6f} f16={cell2['fresh16000']:.6f} "
            f"outer={cell2['outer_mean_fresh8000']:.6f}", flush=True,
        )
    report["ramp"]["combos"] = ramp_cmp

    report["elapsed_s"] = float(time.time() - t0)
    report["compute"] = "light local CPU only (OMP_NUM_THREADS=1); no xssh/GPU/download/test data"
    atomic_json(args.out, report)
    print(f"meta -> {args.out} ({report['elapsed_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
