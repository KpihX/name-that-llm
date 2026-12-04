#!/usr/bin/env python3
"""Append-only diagnostic (§80): attribute the clean-only stack's F1 outer0.

§80's clean-only stack (pb115 + e2 + p2x_g1 + q8n_plain + glm_marginal_0.60;
base12 and lo/lg dropped) STILL scores outer0 argmax 0.777365 >= 0.75. This
read-only probe measures outer0 argmax BA for each individual clean component
and for the assembled/collided stack, so the verdict can say precisely which
components carry the residual F1 signal. Reuses tmp/342::outer0_acc verbatim;
tmp/257, tmp/334 and scripts/canonical_gate.py as in the main run. No fitting,
no tuning, no push/submit.

Usage::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/344_clean_only_guard_attribution.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
META = OUT / "clean_only_collision_meta.json"
T = 2.0


def _load(alias: str, rel: str) -> Any:
    spec = importlib.util.spec_from_file_location(alias, ROOT / rel)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {rel}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m342 = _load("attrib_344", "tmp/342_subset_guard_attribution.py")
m257 = _load("inferred_344", "tmp/257_pb115_inferred_groups.py")
m334 = _load("wave_344", "tmp/334_new_kernel_wave_rules.py")
m250 = _load("signal_combo_344", "tmp/250_signal_combo.py")


def main() -> int:
    ctx = cg.context()
    ids = ctx["train"]["id"].astype(str).tolist()
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    cands = m250.load_candidates()

    diag: dict[str, Any] = {
        "clean_ref_outer0": cg.CLEAN_REF_OUTER0,
        "component_outer0": {
            "pb115": m342.outer0_acc(cands["pb115"].argmax(1), ctx),
            "e2": m342.outer0_acc(cands["e2"].argmax(1), ctx),
            "p2x_g1": m342.outer0_acc(cands["p2x_g1"].argmax(1), ctx),
            "q8n_plain": m342.outer0_acc(cands["q8n_plain"].argmax(1), ctx),
            "glm_marginal_0.60": m342.outer0_acc(
                cg.normz(np.load(OUT / "glm_marginal_0.60_oof.npy")).argmax(1), ctx
            ),
        },
    }

    # Rebuild the exact clean-only assembly (verbatim protocol, no re-fit).
    Z = {k: cands[k] for k in ("pb115", "e2", "p2x_g1", "q8n_plain")}
    Z["glm"] = cg.normz(np.load(OUT / "glm_marginal_0.60_oof.npy"))
    asm = m257.crossfit_weights(Z, ctx).sum(0)
    diag["clean_only_assembled"] = m342.outer0_acc(asm.argmax(1), ctx)
    links = m334.blind_neighbors(texts, ids, k=8)
    _, col = m334.preds_with_rule(T * asm, np.arange(ctx["N"]), ctx, links, ids, "collision")
    diag["clean_only_collision_T2"] = m342.outer0_acc(col, ctx)

    diag["interpretation"] = (
        "Dropping base12 does NOT restore F1: the clean-only assembled stack still scores "
        f"{diag['clean_only_assembled']:.6f} on outer0 vs clean ref 0.4838. The three "
        "provenance-confirmed halley/q8 readouts (e2 0.6902, p2x_g1 0.6883, q8n_plain 0.6716) "
        "already score far above the clean reference individually, so the high outer0 accuracy "
        "is intrinsic to this readout family, NOT to base12 prefit readouts — this corrects "
        "§77's base12 attribution. Whether the mechanism is fold-head training overlap with the "
        "lora24 outer0 slice or an easier outer0 distribution is NOT established by this test; "
        "the project F1 guard only establishes that the assembled stack crosses the hard 0.75 "
        "rejection threshold."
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
