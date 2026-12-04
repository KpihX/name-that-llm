#!/usr/bin/env python3
"""exp560 LOCAL collector: copy back SupCon OOF, gate, stability, combo.

Orchestration only.  Never writes to Kaggle.  Creates only NEW assets/outputs/
supcon_* artifacts plus a local copy of the remote meta/log.

Examples::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/560_supcon_collect.py
"""

from __future__ import annotations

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
PY = ROOT / ".venv" / "bin" / "python"
HOST = "saumon"
REMOTE = "/tmp/ntl/supcon/out"


def run(cmd: list[str], *, capture: bool = False) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    print("RUN", " ".join(str(c) for c in cmd[:7]), flush=True)
    return subprocess.run(cmd, check=True, capture_output=capture, text=capture, env=env)


def xrun(cmd: str, *, capture: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["xssh", "-m", HOST, "run", cmd], check=True,
                          capture_output=capture, text=capture)


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    t0 = time.time()
    chk = xrun(f"test -f {REMOTE}/560_DONE.flag && echo DONE || echo PENDING")
    if "DONE" not in chk.stdout:
        print("REMOTE NOT DONE -- nothing copied back; re-run this collector later", file=sys.stderr)
        return 2

    for name in ("560_oof.npy", "560_final_meta.json", "train.log"):
        dest = OUT / f"supcon_remote_{name}"
        run(["xssh", "-m", HOST, "scp", f":{REMOTE}/{name}", str(dest)])
        print(f"copied {name} ({dest.stat().st_size} bytes)", flush=True)

    arr = np.load(OUT / "supcon_remote_560_oof.npy")
    ctx = cg.context()
    if arr.shape != (ctx["N"], cg.K) or not np.isfinite(arr).all():
        raise RuntimeError(f"bad remote OOF {arr.shape}")
    dest = OUT / "supcon_oof.npy"
    with dest.open("wb") as fh:
        np.save(fh, arr.astype(np.float64))
    print(f"supcon_oof.npy: shape={arr.shape} finite=True", flush=True)
    meta = json.loads((OUT / "supcon_remote_560_final_meta.json").read_text())
    if meta["classes"] != cg.CLASSES:
        raise RuntimeError("canonical class-order mismatch in remote meta")

    gate_path = OUT / "supcon_gate.json"
    run([str(PY), str(ROOT / "scripts/canonical_gate.py"), "--signal", str(dest),
         "--name", "supcon", "--out", str(gate_path)])
    gate = json.loads(gate_path.read_text())["guard"]
    print("GATE", json.dumps(gate), flush=True)

    stab_path = OUT / "supcon_stability_meta.json"
    run([str(PY), str(ROOT / "tmp/379_signal_stability.py"), "--signal", str(dest),
         "--name", "supcon", "--out", str(stab_path)])
    stab = json.loads(stab_path.read_text())
    print("STABILITY winners", stab["winners"], flush=True)

    combo_path = OUT / "supcon_combo_meta.json"
    run([str(PY), str(ROOT / "tmp/560_supcon_combo.py"), "--signal", str(dest),
         "--out", str(combo_path)])
    combo = json.loads(combo_path.read_text())
    print("COMBO", json.dumps(combo["gates"], indent=2), flush=True)

    verdict = {
        "experiment": "exp560 supervised contrastive (SupCon) fine-tune, Qwen3-0.6B, "
                      "fold-held centred balanced-ridge readout, tau=0.07",
        "host": HOST, "remote_meta": meta,
        "oof": {"path": str(dest), "shape": list(arr.shape), "finite": True,
                "full_argmax_ba": float((arr.argmax(1) == ctx["y"]).mean())},
        "gate": gate, "gate_ref": cg.REF,
        "stability_winners": stab["winners"],
        "stability_guard": stab["guard"],
        "combo": combo,
        "promotion": "PROMOTABLE" if gate["all_guards_pass"] else "NOT PROMOTED",
        "elapsed_s": round(time.time() - t0, 1),
    }
    atomic_json(OUT / "supcon_final_report.json", verdict)
    print(json.dumps({k: v for k, v in verdict.items() if k != "remote_meta"}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
