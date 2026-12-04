#!/usr/bin/env python3
"""exp517 LOCAL collector: copy back remote OOF, gate, stability, combo.

Orchestration only.  Never writes to Kaggle.  Creates only NEW assets/outputs/
multitask_* artifacts plus a local copy of the remote meta/log.

Examples::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/517_collect.py --tag lam0p3
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
HOST = "baudroie"
REMOTE = "/tmp/ntl/multitask/out"


def run(cmd: str) -> None:
    print("RUN", cmd[:200], flush=True)
    subprocess.run(cmd, shell=True, check=True)


def py() -> str:
    return str(ROOT / ".venv" / "bin" / "python")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default="lam0p3")
    args = ap.parse_args(argv)
    t0 = time.time()
    tag = args.tag
    chk = subprocess.run(
        ["xssh", "-m", HOST, "run", f"test -f {REMOTE}/DONE_{tag}.flag && echo DONE || echo PENDING"],
        check=True, capture_output=True, text=True,
    )
    if "DONE" not in chk.stdout:
        print("REMOTE NOT DONE -- nothing copied back; re-run this collector later", file=sys.stderr)
        return 2

    for name, dest_name in (
        (f"oof_{tag}.npy", f"multitask_remote_oof_{tag}.npy"),
        (f"final_meta_{tag}.json", f"multitask_remote_meta_{tag}.json"),
        (f"train_{tag}.log", f"multitask_remote_train_{tag}.log"),
    ):
        dest = OUT / dest_name
        run(f"xssh -m {HOST} scp :{REMOTE}/{name} {dest}")
        print(f"copied {name} ({dest.stat().st_size} bytes)", flush=True)

    arr = np.load(OUT / f"multitask_remote_oof_{tag}.npy")
    if arr.shape != (cg.context()["N"], cg.K) or not np.isfinite(arr).all():
        raise RuntimeError(f"bad remote OOF {arr.shape}")
    dest = OUT / "multitask_oof.npy"
    with dest.open("wb") as fh:
        np.save(fh, arr.astype(np.float64))
    print(f"multitask_oof.npy: shape={arr.shape} finite=True", flush=True)
    meta = json.loads((OUT / f"multitask_remote_meta_{tag}.json").read_text())
    if meta["classes"] != cg.CLASSES:
        raise RuntimeError("canonical class-order mismatch in remote meta")

    # Exact canonical gate command from the experiment brief.
    run(f"OMP_NUM_THREADS=1 {py()} scripts/canonical_gate.py "
        "--signal assets/outputs/multitask_oof.npy --name multitask "
        "--out assets/outputs/multitask_gate.json")
    gate = json.loads((OUT / "multitask_gate.json").read_text())["guard"]

    run(f"OMP_NUM_THREADS=1 {py()} tmp/379_signal_stability.py "
        "--signal assets/outputs/multitask_oof.npy --name multitask "
        "--out assets/outputs/multitask_stability_meta.json")
    stab = json.loads((OUT / "multitask_stability_meta.json").read_text())

    combo: dict = {"status": "skipped", "reason": "guards did not all pass"}
    if gate["all_guards_pass"]:
        run(f"OMP_NUM_THREADS=1 {py()} tmp/517_combo.py "
            "--out assets/outputs/multitask_combo_meta.json")
        combo = json.loads((OUT / "multitask_combo_meta.json").read_text())

    verdict = {
        "experiment": "exp517 multi-task auxiliary-family training (CE18 + lambda*CE6), "
                      "Qwen3-Emb-0.6B, fold-held centred ridge readout",
        "host": HOST, "tag": tag, "remote_meta": meta,
        "oof": {"path": str(dest), "shape": list(arr.shape), "finite": True,
                "full_argmax_ba": float((arr.argmax(1) == cg.context()["y"]).mean())},
        "gate": gate, "gate_ref": cg.REF,
        "stability_winners": stab["winners"], "stability_guard": stab["guard"],
        "combo": combo,
        "promotion": "LOCAL_BEST research only; NEVER promote to BASELINE",
        "elapsed_s": round(time.time() - t0, 1),
    }
    p = OUT / f"multitask_final_report_{tag}.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    print(json.dumps({k: v for k, v in verdict.items() if k != "remote_meta"}, indent=2),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
