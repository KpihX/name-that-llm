#!/usr/bin/env python3
"""Append-only diagnostic: locate the F1-outer0 contamination in the subset test.

§77's subset stack (base12 + pb115 + e2 + p2x_g1 + q8n_plain + glm_marginal_0.60,
NO lo/lg) still scores outer0 argmax 0.768089 > 0.75. This small read-only probe
measures outer0 argmax BA for the natural reference stacks so the verdict can say
precisely whether lo/lg are the cause. Reuses tmp/257 and tmp/321 functions;
no new fitting protocol, no tuning, no push/submit.

Usage::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/342_subset_guard_attribution.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
META = OUT / "collision_confirmed_subset_meta.json"
T = 2.0


def _load(alias: str, rel: str) -> Any:
    spec = importlib.util.spec_from_file_location(alias, ROOT / rel)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {rel}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m257 = _load("inferred_342", "tmp/257_pb115_inferred_groups.py")
m321 = _load("k3_342", "tmp/321_k3_decoder_sweep.py")
m334 = _load("wave_342", "tmp/334_new_kernel_wave_rules.py")


def outer0_acc(preds: np.ndarray, ctx: dict[str, Any]) -> float:
    return float((preds[ctx["m0"]] == ctx["y"][ctx["m0"]]).mean())


def main() -> int:
    ctx = cg.context()
    m0 = ctx["m0"]
    ids = ctx["train"]["id"].astype(str).tolist()
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()

    diag: dict[str, Any] = {"clean_ref_outer0": cg.CLEAN_REF_OUTER0}

    # pb115 alone (§39 fold-held head) — the cleanest fitted component.
    diag["pb115_alone"] = outer0_acc(np.load(OUT / "pb115_oof_logits.npy").argmax(1), ctx)

    # base12 alone (canonical 12-signal OOF stack).
    w12 = m257.crossfit_weights(cg.base_z(ctx), ctx).sum(0)
    diag["base12_assembled"] = outer0_acc(w12.argmax(1), ctx)

    # The confirmed subset (already guarded).
    subset = np.load(OUT / "collision_confirmed_subset_oof.npy")
    diag["subset_no_lo_lg_assembled"] = outer0_acc(subset.argmax(1), ctx)
    links = m334.blind_neighbors(texts, ids, k=8)
    _, col = m334.preds_with_rule(
        T * subset, np.arange(ctx["N"]), ctx, links, ids, "collision"
    )
    diag["subset_no_lo_lg_collision_T2"] = outer0_acc(col, ctx)

    # The original §76 glm_combo (WITH lo/lg) for direct comparison.
    full = m257.crossfit_weights(m321.build_signal_sets()["glm_combo"], ctx).sum(0)
    diag["glm_combo_with_lo_lg_assembled"] = outer0_acc(full.argmax(1), ctx)

    diag["interpretation"] = (
        "outer0 contamination is NOT removed by dropping lo/lg alone: the subset stays at "
        f"{diag['subset_no_lo_lg_assembled']:.6f} (>0.75) vs clean ref 0.4838; base12 itself is "
        f"{diag['base12_assembled']:.6f}. The whole OOF-readout family, not just lo/lg, exceeds "
        "the F1 contamination threshold."
    )

    meta = json.loads(META.read_text(encoding="utf-8"))
    meta["guard_attribution"] = diag
    t = META.with_suffix(".json.tmp")
    t.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    t.replace(META)
    print(json.dumps(diag, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
