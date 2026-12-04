#!/usr/bin/env python3
"""Stitch 5 prompt-disjoint outer folds from the ntl-oof-validation-cache small files
into leak-free (2699,18) matrices, then run the same F1/F2/F3 guard.

Adds results append-only to the two meta files created by tmp/300/301.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
B = ROOT / "tmp" / "dl_olmo2_native24" / "name-that-llm-artifacts" / "ntl-oof-validation-cache"
# name -> (model prefix, npz key, scenario index)
ITEMS = {
    "valcache_qwen14_cj_s2": ("qwen14", "center_joint", 2),
    "valcache_q35_center_s2": ("q35", "center", 2),
    "valcache_qwen8_cj_s2": ("qwen8", "center_joint", 2),
}


def atomic_json(path: Path, obj: dict) -> None:
    t = path.with_suffix(".json.tmp")
    t.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    t.replace(path)


def main() -> None:
    ctx = cg.context()
    decoded_meta = json.loads((OUT / "olmo2_native24_decode_meta.json").read_text())
    mining = json.loads((OUT / "olmo2_native24_mining_meta.json").read_text())
    new_names: list[str] = []

    for name, (model, key, s) in ITEMS.items():
        folds = [np.load(B / f"{model}__outer{k}.npz", allow_pickle=True) for k in range(5)]
        ids = [i for z in folds for i in z["ids"].tolist()]
        if len(ids) != len(set(ids)) or len(set(ids)) != ctx["N"]:
            raise ValueError(f"{name}: fold ids do not cover 2699 unique rows")
        lab = list(folds[0]["labels"])
        perm = [lab.index(c) for c in cg.CLASSES]
        a = np.full((ctx["N"], cg.K), np.nan)
        for z in folds:
            rows = np.array([ctx["id2row"][i] for i in z["ids"]])
            a[rows] = np.asarray(z[key], dtype=float)[s][:, perm]
        if not np.isfinite(a).all():
            raise ValueError(f"{name}: non-finite rows after stitching")
        p = OUT / f"{name}_oof.npy"
        t = p.with_suffix(".npy.tmp")
        with t.open("wb") as fh:
            np.save(fh, a)
        t.replace(p)
        decoded_meta["decoded"].append(
            {
                "signal": name,
                "source_file": f"ntl-oof-validation-cache/{model}__outer0..4.npz (5 small files)",
                "source_key": f"{key}[scenario={s}]",
                "slice": s,
                "id_alignment": "ids (5 disjoint outer folds, 539 rows each, union = 2699 unique)",
                "provenance_note": f"publisher fold-held {model} head; train_sha256 40a22ce8 matches official train",
                "decoded_shape": list(a.shape),
                "saved_to": str(p.relative_to(ROOT)),
                "argmax_ba_full": round(float((a.argmax(1) == ctx["y"]).mean()), 6),
                "argmax_acc_outer0": round(
                    float((a[ctx["m0"]].argmax(1) == ctx["y"][ctx["m0"]]).mean()), 6
                ),
                "value_range": [round(float(a.min()), 6), round(float(a.max()), 6)],
            }
        )
        new_names.append(name)
    atomic_json(OUT / "olmo2_native24_decode_meta.json", decoded_meta)

    t0 = time.time()
    base = cg.baseline(ctx)
    for name in new_names:
        g = cg.guarded_accept(np.load(OUT / f"{name}_oof.npy"), name, ctx, base)
        atomic_json(
            OUT / f"canonical_gate_{name}.json",
            {
                "baseline_nm": base["baseline_nm"],
                "reference": cg.REF,
                "distinct": base["distinct"],
                "per_fold": base["folds"],
                "guard": g,
            },
        )
        mining["results"].append(
            {
                **next(d for d in decoded_meta["decoded"] if d["signal"] == name),
                "guard": g,
                "meta_file": f"assets/outputs/canonical_gate_{name}.json",
            }
        )
        print(
            f"{name:24} outer0={g['outer0']:.6f} corr={g['corr']:.6f} "
            f"gate={g['gate']:.9f} gain={g['gain']:+.9f} "
            f"F1/F2/F3={g['F1']}/{g['F2']}/{g['F3']} PASS={g['all_guards_pass']}",
            flush=True,
        )
    mining["accepted"] = [r["signal"] for r in mining["results"] if r["guard"]["all_guards_pass"]]
    mining["verdict"] = (
        "PASS: " + ", ".join(mining["accepted"])
        if mining["accepted"]
        else "NO SIGNAL PASSES F1/F2/F3; no promotion, no submission."
    )
    mining["elapsed_s"] = round(mining.get("elapsed_s", 0) + time.time() - t0, 1)
    mining["valcache_stitch_added"] = new_names
    atomic_json(OUT / "olmo2_native24_mining_meta.json", mining)
    print(mining["verdict"], flush=True)


if __name__ == "__main__":
    main()
