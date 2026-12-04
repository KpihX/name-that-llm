#!/usr/bin/env python3
"""Decode the two previously size-excluded OOF npz files into canonical (2699,18) signals.

Pre-declared decode grid (no outcome-dependent selection): for each source file,
keys `nested`, `nested_calibrated`, `selected`, scenarios 1/3/6 (axis 0 = sparse
validation context with max 1/3/6 replies per prompt, per the companion reports).
The `reference` key is byte-identical in both files and is decoded once as `ref_*`
(declared descriptive-only by the publisher: public weights, post-selection).

Every matrix is scattered by train `id`, permuted to canonical CLASSES order and
saved atomically to assets/outputs/<name>_oof.npy. No fitting, no tuning.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

B = ROOT / "assets/inputs/new_oof5/lightning_large/name-that-llm-artifacts/ntl-oof-validation-cache"
OUT = ROOT / "assets" / "outputs"
MANIFEST_PATH = (
    ROOT / "tmp/dl_olmo2_native24/name-that-llm-artifacts/"
    "ntl-oof-validation-cache/remote_cache_manifest.json"
)
MANIFEST = json.loads(MANIFEST_PATH.read_text())
KEYS = {
    "nested": "n",
    "nested_calibrated": "ncal",
    "selected": "sel",
    "reference": "ref",
}
SCENARIOS = (1, 3, 6)  # axis 0, 0-based index = scenario-1


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_save(path: Path, obj: np.ndarray | dict) -> None:
    t = path.with_suffix(path.suffix + ".tmp")
    if isinstance(obj, np.ndarray):
        with t.open("wb") as fh:
            np.save(fh, obj)
    else:
        t.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    t.replace(path)


def decode_one(z: dict, key: str, sidx: int, name: str, source: str) -> dict:
    ctx = cg.context()
    ids = z["ids"].tolist()
    if len(ids) != len(set(ids)) or len(ids) != ctx["N"]:
        raise ValueError(f"{name}: ids are not a unique full train coverage")
    labels = list(z["labels"])
    if set(labels) != set(cg.CLASSES):
        raise ValueError(f"{name}: label vocabulary mismatch")
    perm = [labels.index(c) for c in cg.CLASSES]
    raw = np.asarray(z[key], dtype=float)
    if raw.ndim != 3 or raw.shape[1:] != (ctx["N"], cg.K):
        raise ValueError(f"{name}: unexpected shape {raw.shape} for key {key}")
    a = np.full((ctx["N"], cg.K), np.nan)
    rows = np.array([ctx["id2row"][str(i)] for i in ids])
    a[rows] = raw[sidx][:, perm]
    if not np.isfinite(a).all():
        raise ValueError(f"{name}: non-finite rows after id scattering")
    ysrc = np.asarray(z["y"], dtype=int)
    # `y` in these dumps is integer-coded in `labels` order; map to CLASSES order.
    y_mapped = np.array([cg.CLASSES.index(labels[int(v)]) for v in ysrc])
    if not np.array_equal(y_mapped[rows], ctx["y"][rows]):
        raise ValueError(f"{name}: y disagrees with canonical train labels after alignment")
    p = OUT / f"{name}_oof.npy"
    atomic_save(p, a)
    return {
        "signal": name,
        "source_file": source,
        "source_key": key,
        "scenario": SCENARIOS[sidx],
        "array_shape": list(raw.shape),
        "decoded_shape": list(a.shape),
        "id_alignment": "2699 unique train ids scattered by id2row; labels permuted to CLASSES",
        "saved_to": str(p.relative_to(ROOT)),
        "argmax_ba_full": round(float((a.argmax(1) == ctx["y"]).mean()), 6),
        "argmax_acc_outer0": round(
            float((a[ctx["m0"]].argmax(1) == ctx["y"][ctx["m0"]]).mean()), 6
        ),
        "value_range": [round(float(a.min()), 6), round(float(a.max()), 6)],
    }


def main() -> None:
    ctx = cg.context()
    results: list[dict] = []
    files = {
        "dv": "diverse_oof.npz",
        "ft": "finetuned_oof.npz",
    }
    hashes: dict[str, dict] = {}
    zs: dict[str, dict] = {}
    for prefix, fname in files.items():
        p = B / fname
        digest = sha256(p)
        expected = MANIFEST["checksums"][fname]
        hashes[fname] = {"sha256": digest, "manifest_sha256": expected, "match": digest == expected}
        if digest != expected:
            raise ValueError(f"{fname}: checksum mismatch")
        zs[prefix] = dict(np.load(p, allow_pickle=True))
    # confirm `reference` is identical (decode it once)
    for key in ("reference",):
        for s in range(3):
            if not np.array_equal(zs["dv"][key][s], zs["ft"][key][s]):
                raise ValueError(f"{key}: reference differs between files")
    grid = [
        (p, k, s)
        for p in ("dv", "ft")
        for k in ("nested", "nested_calibrated", "selected")
        for s in range(3)
    ]
    grid += [("dv", "reference", s) for s in range(3)]
    for prefix, key, s in grid:
        short = KEYS[key]
        name = f"{prefix}_{short}_s{SCENARIOS[s]}"
        results.append(decode_one(zs[prefix], key, s, name, files[prefix]))
        print(
            f"{name:18s} full={results[-1]['argmax_ba_full']:.6f} "
            f"outer0={results[-1]['argmax_acc_outer0']:.6f}",
            flush=True,
        )
    meta = {
        "task": "decode the two >20 MB OOF files skipped in §37/§38",
        "source": "lightningv08/ntl-olmo2-native24-final-inference-assets :: "
        "name-that-llm-artifacts/ntl-oof-validation-cache/{diverse,finetuned}_oof.npz",
        "exact_paths": [
            "name-that-llm-artifacts/ntl-oof-validation-cache/diverse_oof.npz",
            "name-that-llm-artifacts/ntl-oof-validation-cache/finetuned_oof.npz",
        ],
        "checksums": hashes,
        "axis0_semantics": "3 sparse validation contexts with max 1/3/6 replies per prompt "
        "(source report limitation; test context composition unknown)",
        "keys": {
            "nested": "candidate: 5 outer prompt folds x 3 inner prompt folds for greedy weights",
            "nested_calibrated": "nested candidate + calibration",
            "selected": "publisher final weight selection (descriptive; selection provenance not fully nested)",
            "reference": "public post-selection reference weights; identical in both files, decoded once",
        },
        "pre_declared_grid": f"{len(results)} = 2 files x 3 keys x 3 scenarios + 3 shared reference",
        "decoded": results,
    }
    atomic_save(OUT / "large_oof_decode_meta.json", meta)
    print(
        f"decoded {len(results)} signals -> {OUT / 'large_oof_decode_meta.json'}", file=sys.stderr
    )


if __name__ == "__main__":
    main()
