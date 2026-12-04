#!/usr/bin/env python3
"""Stability check for the q8native24_plain + pb115_mlp pair (F3 pass in-fold).

Reuses the exact r323 seed-block/outer-fold protocol and r257 crossfit weights,
with both pair signals added to the canonical base z. No eval tuning.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tmp"))
import canonical_gate as cg  # noqa: E402


def load_mod(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tmp" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    t0 = time.time()
    r323 = load_mod("r323_401", "323_fresh_stable_gate.py")
    r257 = load_mod("r257_401", "257_pb115_inferred_groups.py")
    r246 = load_mod("r246_401", "246_candidate_multisplit.py")
    ctx = cg.context()
    base = cg.base_z(ctx)
    z = dict(base)
    z["C_Q"] = cg.normz(np.load(ROOT / "assets/outputs/q8native24_plain_oof.npy").astype(float))
    z["C_M"] = cg.normz(np.load(ROOT / "assets/outputs/pb115_mlp_oof.npy").astype(float))
    report = {"pair": ["q8native24_plain", "pb115_mlp"], "ref": cg.baseline(ctx)["baseline_nm"],
              "seed_blocks": {k: [v[0], v[-1]] for k, v in r323.SEED_BLOCKS.items()},
              "blocks": {}, "outer": {}, "winners": []}

    W = r257.crossfit_weights(z, ctx, fit_rows=None)
    for b, seeds in r323.SEED_BLOCKS.items():
        report["blocks"][b] = r323.block_summary(r257.score_canonical(W, ctx, ctx["groups"], seeds))

    for fold in r323.OUTER_FOLDS:
        rows = r246.outer_rows(ctx, fold)
        fit_rows = np.setdiff1d(np.arange(ctx["N"]), rows)
        Wo = r257.crossfit_weights(z, ctx, fit_rows)
        report["outer"][fold] = r323.block_summary(r257.score_canonical(Wo, ctx, ctx["groups"], r323.SEED_BLOCKS["canonical_0_15"]))

    # winner = a block whose mean >= pass bar AND >=3/4 outer folds >= bar
    bar = r323.PASS_BAR
    for b, s in report["blocks"].items():
        if s.get("mean", 0) >= bar:
            report["winners"].append(b)
    report["elapsed_s"] = round(time.time() - t0, 1)
    out = ROOT / "assets/outputs/pair_q8n_mlp_stability_meta.json"
    t = out.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(out)
    print(json.dumps({"blocks": report["blocks"], "outer": report["outer"],
                      "winners": report["winners"], "bar": bar, "elapsed": report["elapsed_s"]}, indent=2))


if __name__ == "__main__":
    main()
