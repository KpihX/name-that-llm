#!/usr/bin/env python3
"""20_blend_svc_prefit.py - Blend svc_prefit readout with exp18 components on matched-clean.

Goal: find best probability blend (matched-clean proxy BA) to push toward top-3 (~0.765).
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
MATCHED_PATH = ROOT / "assets/inputs/matched_clean/nlm_matched_clean.parquet"
TRAIN_PATH = ROOT / "assets/inputs/name-that-llm/train.csv"
LOG_PATH = ROOT / "tmp/20_blend_svc_prefit.log"
BEST_PROBS_PATH = OUT / "probs_best_blend_matched.npy"


def log(msg: str, lines: list[str]) -> None:
    print(msg)
    lines.append(msg)


def load_canonical_encoder(train_csv: Path) -> tuple[LabelEncoder, list[str]]:
    train = pd.read_csv(train_csv)
    le = LabelEncoder()
    le.fit(train["model"])
    return le, list(le.classes_)


def reorder_probs(
    probs: np.ndarray, src_labels: list[str], dst_labels: list[str], name: str
) -> np.ndarray:
    if probs.shape[1] != len(src_labels):
        raise ValueError(f"{name}: probs cols {probs.shape[1]} != src labels {len(src_labels)}")
    src_idx = {lbl: i for i, lbl in enumerate(src_labels)}
    missing = [lbl for lbl in dst_labels if lbl not in src_idx]
    extra = [lbl for lbl in src_labels if lbl not in set(dst_labels)]
    if missing or extra:
        raise ValueError(f"{name}: label mismatch missing={missing} extra={extra}")
    perm = np.array([src_idx[lbl] for lbl in dst_labels], dtype=int)
    reordered = probs[:, perm]
    # sanity: permutation preserves row sums
    row_sums_src = probs.sum(axis=1)
    row_sums_dst = reordered.sum(axis=1)
    if not np.allclose(row_sums_src, row_sums_dst, atol=1e-8):
        raise AssertionError(f"{name}: row sums changed after reorder")
    return reordered


def ba(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(balanced_accuracy_score(y_true, probs.argmax(axis=1)))


def simplex_weights(n: int, step: float):
    """Yield weight tuples of length n summing to 1 on a grid."""
    if n == 1:
        yield (1.0,)
        return
    levels = int(round(1.0 / step))
    if n == 2:
        for i in range(levels + 1):
            w1 = i * step
            yield (w1, 1.0 - w1)
        return
    if n == 3:
        for i in range(levels + 1):
            w1 = i * step
            rem1 = 1.0 - w1
            jmax = int(round(rem1 / step))
            for j in range(jmax + 1):
                w2 = j * step
                w3 = 1.0 - w1 - w2
                if w3 < -1e-12:
                    continue
                yield (w1, w2, max(0.0, w3))
        return
    if n == 4:
        for i in range(levels + 1):
            w1 = i * step
            rem1 = 1.0 - w1
            jmax = int(round(rem1 / step))
            for j in range(jmax + 1):
                w2 = j * step
                rem2 = 1.0 - w1 - w2
                if rem2 < -1e-12:
                    continue
                kmax = int(round(rem2 / step))
                for k in range(kmax + 1):
                    w3 = k * step
                    w4 = 1.0 - w1 - w2 - w3
                    if w4 < -1e-12:
                        continue
                    yield (w1, w2, w3, max(0.0, w4))
        return
    raise ValueError("simplex_weights supports n<=4")


def eval_blend(y_true: np.ndarray, arrays: list[np.ndarray], weights: tuple[float, ...]) -> float:
    p = np.zeros_like(arrays[0], dtype=np.float64)
    for a, w in zip(arrays, weights):
        if w:
            p += w * a
    return ba(y_true, p)


def grid_search(
    y_true: np.ndarray,
    comps: dict[str, np.ndarray],
    names: list[str],
    step: float,
    topk: int = 10,
) -> list[tuple[float, tuple[float, ...]]]:
    arrays = [comps[n].astype(np.float64, copy=False) for n in names]
    results = []
    for w in simplex_weights(len(names), step):
        score = eval_blend(y_true, arrays, w)
        results.append((score, w))
    results.sort(key=lambda x: (-x[0], x[1]))
    return results[:topk]


def refine_around(
    y_true: np.ndarray,
    comps: dict[str, np.ndarray],
    names: list[str],
    center: tuple[float, ...],
    radius: float,
    step: float,
    topk: int = 10,
) -> list[tuple[float, tuple[float, ...]]]:
    arrays = [comps[n].astype(np.float64, copy=False) for n in names]
    n = len(names)
    # local grid around center projected to simplex
    grids = []
    for c in center:
        lo = max(0.0, c - radius)
        hi = min(1.0, c + radius)
        vals = np.arange(lo, hi + 1e-12, step)
        vals = np.unique(np.clip(np.round(vals / step) * step, 0.0, 1.0))
        grids.append(vals)
    results = []
    if n == 2:
        for w1 in grids[0]:
            w = (float(w1), float(1.0 - w1))
            results.append((eval_blend(y_true, arrays, w), w))
    elif n == 3:
        for w1 in grids[0]:
            for w2 in grids[1]:
                w3 = 1.0 - w1 - w2
                if w3 < -1e-12 or w3 > 1.0 + 1e-12:
                    continue
                if abs(w3 - center[2]) > radius + 1e-12:
                    continue
                w = (float(w1), float(w2), float(max(0.0, w3)))
                results.append((eval_blend(y_true, arrays, w), w))
    elif n == 4:
        for w1 in grids[0]:
            for w2 in grids[1]:
                for w3 in grids[2]:
                    w4 = 1.0 - w1 - w2 - w3
                    if w4 < -1e-12 or w4 > 1.0 + 1e-12:
                        continue
                    if abs(w4 - center[3]) > radius + 1e-12:
                        continue
                    w = (float(w1), float(w2), float(w3), float(max(0.0, w4)))
                    results.append((eval_blend(y_true, arrays, w), w))
    else:
        raise ValueError("refine supports n<=4")
    # dedupe
    uniq = {}
    for score, w in results:
        key = tuple(round(x, 10) for x in w)
        if key not in uniq or score > uniq[key][0]:
            uniq[key] = (score, w)
    out = list(uniq.values())
    out.sort(key=lambda x: (-x[0], x[1]))
    return out[:topk]


def main() -> None:
    lines: list[str] = []

    le, canon_labels = load_canonical_encoder(TRAIN_PATH)
    log(f"Canonical labels ({len(canon_labels)}): {canon_labels}", lines)

    matched = pd.read_parquet(MATCHED_PATH)
    if "model" not in matched.columns or "text" not in matched.columns:
        raise ValueError(f"matched-clean columns unexpected: {matched.columns.tolist()}")
    y_true_names = matched["model"].tolist()
    y_true = le.transform(y_true_names)
    log(f"Matched-clean rows: {len(matched)}", lines)

    # --- svc_prefit ---
    svc_probs = np.load(OUT / "probs_svc_prefit_matched.npy")
    with open(OUT / "probs_svc_prefit_labels.json") as f:
        svc_labels = json.load(f)
    log(f"svc_prefit: shape={svc_probs.shape} dtype={svc_probs.dtype}", lines)
    log(f"svc_prefit label order: {svc_labels}", lines)
    if len(svc_labels) != len(set(svc_labels)):
        raise AssertionError("svc_prefit labels contain duplicates")
    if set(svc_labels) != set(canon_labels):
        raise AssertionError("svc_prefit label set != canonical label set")
    svc_aligned = reorder_probs(svc_probs, svc_labels, canon_labels, "svc_prefit")
    # mapping report
    src_idx = {lbl: i for i, lbl in enumerate(svc_labels)}
    perm = [src_idx[lbl] for lbl in canon_labels]
    log(f"svc_prefit -> canonical column permutation: {perm}", lines)
    log(
        f"svc_prefit row-sum stats: min={svc_aligned.sum(1).min():.6f} max={svc_aligned.sum(1).max():.6f}",
        lines,
    )

    # --- exp18 components ---
    comp_files = {
        "sgd": OUT / "probs_sgd_pool_ext.npy",
        "bank": OUT / "probs_svc_bank_matched.npy",
        "qwen_lr": OUT / "probs_qwen_lr.npy",
        "qwen_hgb": OUT / "probs_qwen_hgb.npy",
    }
    comps: dict[str, np.ndarray] = {"svc_prefit": svc_aligned}
    for name, path in comp_files.items():
        arr = np.load(path)
        if arr.shape != (len(matched), len(canon_labels)):
            raise ValueError(f"{name}: shape {arr.shape} != {(len(matched), len(canon_labels))}")
        comps[name] = arr
        log(
            f"{name}: shape={arr.shape} dtype={arr.dtype} row-sum(min/max)=({arr.sum(1).min():.6f},{arr.sum(1).max():.6f})",
            lines,
        )

    # assume exp18 component columns are already in canonical (LabelEncoder on train.csv) order
    log(
        "Assumption/check: exp18 components (sgd/bank/qwen_*) expected in canonical/alphabetical class order.",
        lines,
    )

    # --- individual BAs ---
    log("\n=== Individual component BAs (matched-clean) ===", lines)
    bas = {}
    for name in ["svc_prefit", "sgd", "bank", "qwen_lr", "qwen_hgb"]:
        b = ba(y_true, comps[name])
        bas[name] = b
        log(f"{name:>10s}: BA={b:.6f}", lines)

    expected = {"svc_prefit": 0.7281, "sgd": 0.4838, "bank": 0.4346}
    log("\nSanity checks vs expected:", lines)
    for k, v in expected.items():
        delta = bas[k] - v
        status = "OK" if abs(delta) <= 0.002 else "CHECK"
        log(f"  {k}: got {bas[k]:.6f}, expected ~{v:.4f}, delta={delta:+.6f} [{status}]", lines)

    # --- grid searches ---
    searches = [
        # required/important pairs & triples & 4-way
        (["svc_prefit", "sgd"], 0.01),
        (["svc_prefit", "bank"], 0.01),
        (["svc_prefit", "qwen_lr"], 0.01),
        (["svc_prefit", "qwen_hgb"], 0.01),
        (["svc_prefit", "sgd", "bank"], 0.02),
        (["svc_prefit", "sgd", "qwen_lr"], 0.02),
        (["svc_prefit", "sgd", "qwen_hgb"], 0.02),
        (["svc_prefit", "bank", "qwen_lr"], 0.02),
        (["svc_prefit", "bank", "qwen_hgb"], 0.02),
        (["svc_prefit", "sgd", "bank", "qwen_lr"], 0.05),
        (["svc_prefit", "sgd", "bank", "qwen_hgb"], 0.05),
        # svc-heavy / broader combos
        (
            [
                "svc_prefit",
                "sgd",
                "bank",
                "qwen_lr",
            ]
            if False
            else ["sgd", "bank", "qwen_lr"],
            0.02,
        ),  # placeholder removed below
    ]
    # fix accidental placeholder: replace last with useful 3-way baseline comparison
    searches = searches[:-1] + [(["sgd", "bank", "qwen_hgb"], 0.02)]

    all_results = []  # (score, names, weights, tag)
    log("\n=== Grid searches ===", lines)
    for names, step in searches:
        top = grid_search(y_true, comps, names, step=step, topk=5)
        log(f"\nCombo {names} (step={step}) top5:", lines)
        for score, w in top:
            ws = ", ".join(f"{n}={wi:.4f}" for n, wi in zip(names, w))
            log(f"  BA={score:.6f}  {ws}", lines)
            all_results.append((score, tuple(names), w, f"grid@{step}"))

    # coarse wide scan including 4-way with finer svc-heavy focus via refinement on best per combo
    log("\n=== Refinement around best per searched combo ===", lines)
    # take best per combo name-set from coarse
    best_by_combo = {}
    for score, names_t, w, tag in all_results:
        key = names_t
        if key not in best_by_combo or score > best_by_combo[key][0]:
            best_by_combo[key] = (score, w, tag)

    refined_results = []
    for names_t, (score0, w0, tag0) in sorted(best_by_combo.items(), key=lambda kv: -kv[1][0]):
        names = list(names_t)
        # two-stage refine: 0.02/0.01 depending
        r1 = refine_around(y_true, comps, names, w0, radius=0.10, step=0.02, topk=5)
        best_r1 = r1[0]
        r2 = refine_around(y_true, comps, names, best_r1[1], radius=0.04, step=0.01, topk=5)
        best_r2 = r2[0]
        ws = ", ".join(f"{n}={wi:.4f}" for n, wi in zip(names, best_r2[1]))
        log(
            f"Refine {names}: coarse_best={score0:.6f} -> r1={best_r1[0]:.6f} -> r2={best_r2[0]:.6f}  {ws}",
            lines,
        )
        refined_results.append((best_r2[0], names_t, best_r2[1], "refined"))
        # also keep top refined candidates
        for sc, ww in r2[:3]:
            refined_results.append((sc, names_t, ww, "refined-cand"))

    # overall best
    combined = all_results + refined_results
    combined.sort(key=lambda x: (-x[0], x[1]))
    best_score, best_names_t, best_w, best_tag = combined[0]
    best_names = list(best_names_t)

    log("\n=== Overall best ===", lines)
    ws = ", ".join(f"{n}={wi:.6f}" for n, wi in zip(best_names, best_w))
    log(f"BEST: BA={best_score:.6f} [{best_tag}]  {ws}", lines)

    # top 20 overall unique
    log("\nTop 20 unique blends:", lines)
    seen = set()
    shown = 0
    for score, names_t, w, tag in combined:
        key = (names_t, tuple(round(x, 6) for x in w))
        if key in seen:
            continue
        seen.add(key)
        ws = ", ".join(f"{n}={wi:.4f}" for n, wi in zip(names_t, w))
        log(f"  {score:.6f}  {list(names_t)}  {ws}  ({tag})", lines)
        shown += 1
        if shown >= 20:
            break

    # deltas
    log("\n=== Deltas ===", lines)
    log(f"Best BA: {best_score:.6f}", lines)
    log(
        f"Delta vs svc_prefit (0.7281 ref / {bas['svc_prefit']:.6f} actual): {best_score - bas['svc_prefit']:+.6f}",
        lines,
    )
    log(f"Delta vs 0.5446 (exp18 best ref): {best_score - 0.5446:+.6f}", lines)

    # save best blended probs
    best_p = np.zeros_like(comps[best_names[0]], dtype=np.float64)
    for n, wi in zip(best_names, best_w):
        if wi:
            best_p += wi * comps[n].astype(np.float64, copy=False)
    best_p_sum = best_p.sum(axis=1)
    log(f"Best blended probs row-sum min/max: {best_p_sum.min():.6f}/{best_p_sum.max():.6f}", lines)
    # normalize defensively
    best_p = best_p / best_p_sum[:, None]
    np.save(BEST_PROBS_PATH, best_p.astype(np.float32))
    log(f"Saved best blended probs -> {BEST_PROBS_PATH}", lines)

    # final summary block
    summary = [
        "\n=== SUMMARY ===",
        f"components: " + ", ".join(f"{k}={v:.6f}" for k, v in bas.items()),
        f"best_combo: {best_names}",
        f"best_weights: {[round(x, 6) for x in best_w]}",
        f"best_ba: {best_score:.6f}",
        f"delta_vs_svc_prefit_actual: {best_score - bas['svc_prefit']:+.6f}",
        f"delta_vs_0.5446: {best_score - 0.5446:+.6f}",
    ]
    for s in summary:
        log(s, lines)

    LOG_PATH.write_text("\n".join(lines) + "\n")
    print(f"\nWrote log -> {LOG_PATH}")


if __name__ == "__main__":
    main()
