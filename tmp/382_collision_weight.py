#!/usr/bin/env python3
"""Pre-declared collision-weight sweep on the stability-passing glm_combo stack.

STATE §69/§76 showed the sibling-collision decoder at T=2, weight=0.5 passes
the strict stability bar on glm_combo but §82 rejected it because its outer0
accuracy delta vs the assembled base was +0.0223 (> +0.01). Only TEMPERATURE
was ever swept (§335); the flip WEIGHT was fixed at the publisher's 0.5. This
script sweeps four pre-declared weights and checks BOTH bars: strict stability
(in-fold >=4/5 blocks, >=3/4 prompt-disjoint outer folds on two FRESH blocks)
AND outer0 delta <= +0.01. No tuning on outer0, no fitted parameter, no test
data. T=2 is frozen from §76's unbiased selection, cut=0.16 from the publisher.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('cw', 'tmp/382_collision_weight.py')  # doctest: +SKIP
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
BAR = 0.765
T = 2.0
CUT = 0.16
WEIGHTS = (0.10, 0.20, 0.30, 0.50)
OUTER_LIMIT = 0.01
COMBO = "glm_combo"
OUTERS = ("outer1", "outer2", "outer3", "outer4")
BLOCKS = {
    "fresh8000": list(range(8000, 8128)),
    "fresh16000": list(range(16000, 16128)),
    "canonical": list(range(0, 128)),
}


def load_mod(alias: str, filename: str):
    """Import a numbered tmp experiment module.

    Args:
        alias: stable alias.
        filename: file name under tmp/.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('m321', '321_k3_decoder_sweep.py')  # doctest: +SKIP
        >>> callable(m.k_groups)  # doctest: +SKIP
        True
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    if spec is None or spec.loader is None:
        raise ImportError(filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ba(preds: np.ndarray, y: np.ndarray, samples: list[list[np.ndarray]]) -> float:
    """Balanced accuracy over fold-wise pre-drawn k=2 samples.

    Args:
        preds: global predicted class vector.
        y: global true labels.
        samples: per-fold lists of row samples.

    Returns:
        Mean BA.

    Examples::

        >>> ba(np.zeros(4), np.zeros(4), [[np.arange(4)]])  # doctest: +SKIP
        1.0
    """
    return float(np.mean([
        np.mean([balanced_accuracy_score(y[s], preds[s]) for s in sf]) for sf in samples
    ]))


def main(argv: list[str] | None = None) -> None:
    """Sweep the four weights and persist the atomic report.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--combo", default="glm_combo")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--out", type=Path, default=OUT / "collision_weight_meta.json")
    args = ap.parse_args(argv)
    t0 = time.time()
    m321 = load_mod("m321_382", "321_k3_decoder_sweep.py")
    m257 = load_mod("m257_382", "257_pb115_inferred_groups.py")
    m334 = load_mod("m334_382", "334_new_kernel_wave_rules.py")

    ctx = cg.context()
    ref = float(cg.baseline(ctx)["baseline_nm"])
    if abs(ref - cg.REF) >= 1e-9:
        raise RuntimeError(f"REF drift {ref}")
    sets = m321.build_signal_sets()
    Z = sets[args.combo]
    ids = ctx["train"]["id"].astype(str).tolist()
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    links = m334.blind_neighbors(texts, ids, k=args.k)
    y = ctx["y"]

    logits = m257.crossfit_weights(Z, ctx).sum(0)
    arg = logits.argmax(1)
    prob = softmax(T * logits, axis=1)
    fold_rows = [np.where(ctx["folds"] == f)[0] for f in range(5)]
    fold_groups = [m321.k_groups(te, ctx, 2) for te in fold_rows]
    samples = {
        b: [[m321.sample_k(gs, sd, 2) for sd in seeds] for gs in fold_groups]
        for b, seeds in BLOCKS.items()
    }
    o0 = ctx["m0"]
    base_o0 = float((arg[o0] == y[o0]).mean())
    groups_inferred = m257.infer_groups(texts, 150)

    report: dict[str, Any] = {
        "combo": args.combo,
        "T": T,
        "cut": CUT,
        "weights": list(WEIGHTS),
        "bar": BAR,
        "outer0_delta_limit": OUTER_LIMIT,
        "ref": cg.REF,
        "ref_reproduced": ref,
        "base_outer0": base_o0,
        "variants": {},
    }
    for w in WEIGHTS:
        col = m334.apply_collision(prob, arg, cg.CLASSES, links, ids, cut=CUT, weight=w)
        flips = int((col != arg).sum())
        o0_delta = float((col[o0] == y[o0]).mean()) - base_o0
        entry: dict[str, Any] = {
            "flips": flips,
            "outer0_delta": o0_delta,
            "in_fold": {b: {"argmax": ba(arg, y, sm), "collision": ba(col, y, sm)} for b, sm in samples.items()},
            "outer": {},
        }
        for b in BLOCKS:
            entry["in_fold"][b]["delta"] = entry["in_fold"][b]["collision"] - entry["in_fold"][b]["argmax"]
        for name in OUTERS:
            rows = m257.outer_rows(ctx, name)
            loc = [ids[i] for i in rows]
            lk = m334.blind_neighbors([texts[i] for i in rows], loc, k=args.k)
            lo = m257.crossfit_weights(Z, ctx, fit_rows=np.setdiff1d(np.arange(ctx["N"]), rows)).sum(0)[rows]
            co = m334.apply_collision(
                softmax(T * lo, axis=1), lo.argmax(1), cg.CLASSES, lk, loc, cut=CUT, weight=w
            )
            pa = np.full(ctx["N"], -1, dtype=int)
            pc = np.full(ctx["N"], -1, dtype=int)
            pa[rows], pc[rows] = lo.argmax(1), co
            e: dict[str, Any] = {}
            for b, seeds in BLOCKS.items():
                so = [m321.sample_k(m321.k_groups(rows, ctx, 2), sd, 2) for sd in seeds]
                si = [m321.sample_k(m257.groups_on_rows(groups_inferred, rows), sd, 2) for sd in seeds]
                e[b] = {
                    "oracle": {"argmax": ba(pa, y, [so]), "collision": ba(pc, y, [so])},
                    "inferred": {"argmax": ba(pa, y, [si]), "collision": ba(pc, y, [si])},
                }
            entry["outer"][name] = e
        for mode in ("oracle", "inferred"):
            for b in BLOCKS:
                vals = [entry["outer"][f][b][mode]["collision"] for f in OUTERS]
                entry[f"outer_{b}_{mode}"] = {
                    "mean": float(np.mean(vals)),
                    "npass_4": int(sum(v >= BAR for v in vals)),
                }
        n_in = sum(entry["in_fold"][b]["collision"] >= BAR for b in BLOCKS)
        n_out = sum(entry[f"outer_{b}_oracle"]["npass_4"] >= 3 for b in ("fresh8000", "fresh16000"))
        n_inferred = sum(entry[f"outer_{b}_inferred"]["npass_4"] >= 3 for b in ("fresh8000", "fresh16000"))
        entry.update({
            "in_blocks_ge_bar": n_in,
            "in_blocks_total": len(BLOCKS),
            "outer_blocks_ge3of4": n_out,
            "outer_blocks_total": 2,
            "outer_inferred_ge3of4": n_inferred,
            "stable": bool(n_in == len(BLOCKS) and n_out == 2),
            "f1_delta_ok": bool(o0_delta <= OUTER_LIMIT),
        })
        report["variants"][f"w{w:g}"] = entry
        print(
            f"w={w:.2f} flips={flips:4d} o0delta={o0_delta:+.6f} "
            f"in {n_in}/3 outer {n_out}/2 stable={entry['stable']} f1ok={entry['f1_delta_ok']}",
            flush=True,
        )
    report["winners"] = [
        k for k, v in report["variants"].items() if v["stable"] and v["f1_delta_ok"]
    ]
    report["elapsed_s"] = round(time.time() - t0, 1)
    dest = args.out
    t = dest.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(dest)
    print(f"WINNERS={report['winners']} -> {dest}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
