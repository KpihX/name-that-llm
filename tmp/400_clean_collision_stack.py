#!/usr/bin/env python3
"""Pre-declared collision decoder on a fully clean, low-correlation stack.

All prior collision tests used base12 (outer0 ~0.75 -> delta +0.02..0.035) or
the weak clean trio (BA 0.55). This tests a NEW clean stack of the four
guard-passing low-corr signals (pb115, famspec_center_k100, fullpool_train,
matched_clean_train) WITHOUT base12, under the frozen T=2/cut=0.16/w=0.5
label-free sibling-collision decoder. F1 outer0 of this stack is expected <0.75
so the corrected-F1 guard may pass while the decoder adds its +0.03 lift. No tuning.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('c', 'tmp/400_clean_collision_stack.py')  # doctest: +SKIP
"""

from __future__ import annotations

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
T, CUT, WEIGHT = 2.0, 0.16, 0.5
BLOCKS = {
    "canonical": list(range(16)),
    "fresh8000": list(range(8000, 8016)),
    "fresh16000": list(range(16000, 16016)),
}
OUTERS = ("outer1", "outer2", "outer3", "outer4")
SIGNALS = {
    "pb115": "pb115_oof_logits.npy",
    "famspec_center_k100": "famspec_center_k100_oof.npy",
    "fullpool_train": "fullpool_train_oof.npy",
    "matched_clean_train": "matched_clean_train_oof.npy",
}
STACKS = {
    "4_clean": list(SIGNALS),
    "3_clean_no_matched": ["pb115", "famspec_center_k100", "fullpool_train"],
    "3_clean_no_pb115": ["famspec_center_k100", "fullpool_train", "matched_clean_train"],
}


def load_mod(alias: str, filename: str):
    """Import a numbered tmp experiment module.

    Args:
        alias: stable alias.
        filename: file name under tmp/.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('m334', '334_new_kernel_wave_rules.py')  # doctest: +SKIP
        >>> callable(m.apply_collision)  # doctest: +SKIP
        True
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    if spec is None or spec.loader is None:
        raise ImportError(filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ba(preds: np.ndarray, y: np.ndarray, s: np.ndarray) -> float:
    """Balanced accuracy on sampled rows.

    Args:
        preds: global predictions.
        y: labels.
        s: sampled rows.

    Returns:
        BA.

    Examples::

        >>> ba(np.zeros(4), np.zeros(4), np.arange(4))  # doctest: +SKIP
        1.0
    """
    return float(balanced_accuracy_score(y[s], preds[s]))


def main() -> None:
    """Score all clean stacks under argmax/collision and persist.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    m321 = load_mod("m321_400", "321_k3_decoder_sweep.py")
    m257 = load_mod("m257_400", "257_pb115_inferred_groups.py")
    m334 = load_mod("m334_400", "334_new_kernel_wave_rules.py")
    ctx = cg.context()
    ref = float(cg.baseline(ctx)["baseline_nm"])
    if abs(ref - cg.REF) >= 1e-9:
        raise RuntimeError(f"REF drift {ref}")
    z = {k: cg.normz(np.load(OUT / fn)) for k, fn in SIGNALS.items()}
    ids = ctx["train"]["id"].astype(str).tolist()
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    y = ctx["y"]
    links = m334.blind_neighbors(texts, ids, k=8)
    o0 = ctx["m0"]
    report: dict[str, Any] = {
        "ref": cg.REF,
        "ref_reproduced": ref,
        "T": T,
        "cut": CUT,
        "weight": WEIGHT,
        "stacks": {},
    }
    for label, names in STACKS.items():
        Z = {k: z[k] for k in names}
        W = m257.crossfit_weights(Z, ctx, fit_rows=None)
        logits = W.sum(0)
        arg = logits.argmax(1)
        col = m334.apply_collision(
            softmax(T * logits, axis=1), arg, cg.CLASSES, links, ids, cut=CUT, weight=WEIGHT
        )
        o0_delta = float((col[o0] == y[o0]).mean()) - float((arg[o0] == y[o0]).mean())
        assembled_o0 = float((arg[o0] == y[o0]).mean())
        entry: dict[str, Any] = {
            "assembled_outer0": assembled_o0,
            "outer0_delta": o0_delta,
            "flips": int((col != arg).sum()),
            "in_fold": {},
            "outer": {},
        }
        for b, seeds in BLOCKS.items():
            gs = [m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2) for f in range(5)]
            sm = [m321.sample_k(g, sd, 2) for g in gs for sd in seeds]
            entry["in_fold"][b] = {
                "argmax": float(np.mean([ba(arg, y, s) for s in sm])),
                "collision": float(np.mean([ba(col, y, s) for s in sm])),
            }
        for name in OUTERS:
            rows = m257.outer_rows(ctx, name)
            fit_rows = np.setdiff1d(np.arange(ctx["N"]), rows)
            lo = m257.crossfit_weights(Z, ctx, fit_rows).sum(0)[rows]
            loc = [ids[i] for i in rows]
            lk = m334.blind_neighbors([texts[i] for i in rows], loc, k=8)
            co = m334.apply_collision(
                softmax(T * lo, axis=1), lo.argmax(1), cg.CLASSES, lk, loc, cut=CUT, weight=WEIGHT
            )
            fa = np.full(ctx["N"], -1, dtype=int)
            fc = np.full(ctx["N"], -1, dtype=int)
            fa[rows], fc[rows] = lo.argmax(1), co
            e: dict[str, Any] = {}
            for b, seeds in BLOCKS.items():
                so = [m321.sample_k(m321.k_groups(rows, ctx, 2), sd, 2) for sd in seeds]
                e[b] = {"argmax": ba(fa, y, so[0]), "collision": ba(fc, y, so[0])}
            entry["outer"][name] = e
        in_ok = sum(v["collision"] >= BAR for v in entry["in_fold"].values())
        outer_ok = sum(
            sum(entry["outer"][f][b]["collision"] >= BAR for f in OUTERS) >= 3 for b in BLOCKS
        )
        entry.update({
            "in_blocks_ge_bar": in_ok,
            "outer_blocks_ge3of4": outer_ok,
            "f1_ok": bool(assembled_o0 < 0.75 and o0_delta <= 0.01),
            "stable": bool(in_ok >= 3 and outer_ok >= 2),
        })
        report["stacks"][label] = entry
        print(
            f"{label:22s} outer0={assembled_o0:.4f} delta={o0_delta:+.4f} "
            f"in {in_ok}/3 outer {outer_ok}/3 stable={entry['stable']} f1={entry['f1_ok']}",
            flush=True,
        )
    dest = OUT / "clean_collision_stack_meta.json"
    t = dest.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(dest)
    print(f"DONE -> {dest} ({round(time.time()-t0,1)}s)", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
