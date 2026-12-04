#!/usr/bin/env python3
"""exp516 LOCAL collector: verify remote completion, copy OOF, report artifacts.

Orchestration only; no Kaggle operations. The gate/stability commands are
reproduced verbatim from the exp516 protocol after the copy.

Examples::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/516_promptadv_collect.py --lamb 0.1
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
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

HOST = "saumon"
REMOTE = Path("/tmp/ntl/promptadv/out")
PY = ROOT / ".venv" / "bin" / "python"


def run(cmd: list[str], *, capture: bool = False) -> subprocess.CompletedProcess:
    """Run a local command with bounded BLAS threads."""
    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    print("RUN", " ".join(str(c) for c in cmd[:8]), flush=True)
    return subprocess.run(cmd, check=True, capture_output=capture, text=capture, env=env)


def xrun(cmd: str, *, capture: bool = True) -> subprocess.CompletedProcess:
    """Run a small remote check command."""
    return subprocess.run(["xssh", "-m", HOST, "run", cmd], check=True,
                          capture_output=capture, text=capture)


def atomic_json(path: Path, obj: dict) -> None:
    """Atomically persist a JSON report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def tag_of(lamb: float) -> str:
    """Stable file tag for a lambda value."""
    return f"lam{str(lamb).replace('.', 'p')}"


def main() -> int:
    """Copy the completed OOF, validate it, and report exact gate/stability."""
    t0 = time.time()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lamb", type=float, default=0.1)
    args = ap.parse_args()
    tag = tag_of(args.lamb)
    chk = xrun(f"test -f {REMOTE}/DONE_{tag}.flag && echo DONE || echo PENDING")
    if "DONE" not in chk.stdout:
        print("REMOTE NOT DONE -- nothing copied back", file=sys.stderr)
        return 2

    for name, dest in (
        (f"oof_{tag}.npy", f"promptadv_remote_oof_{tag}.npy"),
        (f"final_meta_{tag}.json", f"promptadv_remote_meta_{tag}.json"),
        (f"train_{tag}.log", f"promptadv_remote_train_{tag}.log"),
    ):
        src = REMOTE / name if name.startswith(("oof_", "final_meta_")) else Path("/tmp/ntl/promptadv") / name
        run(["xssh", "-m", HOST, "scp", f":{src}", str(OUT / dest)])
        print(f"copied {name} -> {dest}", flush=True)

    arr = np.load(OUT / f"promptadv_remote_oof_{tag}.npy")
    if arr.shape != (cg.context()["N"], cg.K) or not np.isfinite(arr).all():
        raise RuntimeError(f"bad remote OOF {arr.shape}")
    dest = OUT / "promptadv_oof.npy"
    with dest.open("wb") as fh:
        np.save(fh, arr.astype(np.float64))
    meta = json.loads((OUT / f"promptadv_remote_meta_{tag}.json").read_text())
    if meta["classes"] != cg.CLASSES:
        raise RuntimeError("canonical class-order mismatch in remote meta")

    gate_path = OUT / "promptadv_gate.json"
    run([str(PY), str(ROOT / "scripts/canonical_gate.py"), "--signal", str(dest),
         "--name", "promptadv", "--out", str(gate_path)])
    gate = json.loads(gate_path.read_text())["guard"]
    stab_path = OUT / "promptadv_stability_meta.json"
    run([str(PY), str(ROOT / "tmp/379_signal_stability.py"), "--signal", str(dest),
         "--name", "promptadv", "--out", str(stab_path)])
    stab = json.loads(stab_path.read_text())
    run([str(PY), str(ROOT / "tmp/516_promptadv_combo.py")])
    combo = json.loads((OUT / "promptadv_combo_meta.json").read_text())

    verdict = {
        "experiment": "exp516 prompt-adversarial invariance by construction: "
                      "Qwen3-0.6B fine-tuned with gradient reversal on a "
                      "fit-fold prompt-ID classifier, 18-way model head, "
                      "label-free k=100 centred balanced-ridge readout",
        "host": HOST, "lamb": args.lamb, "remote_meta": meta,
        "oof": {"path": str(dest), "shape": list(arr.shape), "finite": True,
                "full_argmax_ba": float((arr.argmax(1) == cg.context()["y"]).mean())},
        "gate": gate, "gate_ref": cg.REF,
        "stability_winners": stab.get("winners"),
        "stability_guard": stab.get("guard"),
        "combo": combo["results"],
        "promotion": "PROMOTABLE" if gate["all_guards_pass"] else "NOT PROMOTED",
        "elapsed_s": round(time.time() - t0, 1),
    }
    atomic_json(OUT / "promptadv_final_report.json", verdict)
    print(json.dumps({k: v for k, v in verdict.items() if k != "remote_meta"}, indent=2),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
