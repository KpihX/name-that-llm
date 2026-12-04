#!/usr/bin/env python3
"""Local orchestration for exp449: copy back, verify, gate, stability, report.

No Kaggle writes, no docs/nbs/scripts modification.  Creates only NEW
assets/outputs/449_* artifacts.  Heavy compute stays on requin.

Examples::

    .venv/bin/python tmp/449_collect.py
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
REMOTE = "/tmp/ntl/449/out"
FILES = [
    "449_center_logits.npy",
    "449_plain_logits.npy",
    "449_official_features.npy",
    "449_triplets.npy",
    "449_triplet_meta.json",
]
# (remote path, local 449_* artifact name): the training log lives at scratch root.
EXTRA = [("/tmp/ntl/449/train.log", "449_train.log")]


def run(cmd: list[str], capture: bool = False) -> subprocess.CompletedProcess:
    """Run a local command with bounded threads."""
    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
    print("RUN", " ".join(str(c) for c in cmd[:6]), flush=True)
    return subprocess.run(cmd, check=True, capture_output=capture, text=capture, env=env)


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    t0 = time.time()
    # Ensure the remote run finished cleanly before copying anything back.
    chk = subprocess.run(
        ["xssh", "-m", "requin", "run", f"test -f {REMOTE}/449_DONE.flag && echo DONE || echo PENDING"],
        capture_output=True, text=True, check=True,
    )
    if "DONE" not in chk.stdout:
        print("REMOTE NOT DONE -- nothing copied back; re-run this collector later", file=sys.stderr)
        return 2
    for name in FILES:
        dest = OUT / name
        run(["xssh", "-m", "requin", "scp", f":{REMOTE}/{name}", str(dest)])
        print(f"copied {name} ({dest.stat().st_size} bytes)", flush=True)
    for remote_path, local_name in EXTRA:
        dest = OUT / local_name
        run(["xssh", "-m", "requin", "scp", f":{remote_path}", str(dest)])
        print(f"copied {local_name} ({dest.stat().st_size} bytes)", flush=True)

    meta = json.loads((OUT / "449_triplet_meta.json").read_text())
    if meta["classes"] != cg.CLASSES:
        raise RuntimeError("canonical class order mismatch in remote meta")
    ctx = cg.context()
    y = ctx["y"]
    results: dict[str, dict] = {}
    for tag, name in (("center", "449_center"), ("plain", "449_plain")):
        arr = np.load(OUT / f"449_{tag}_logits.npy")
        if arr.shape != (ctx["N"], cg.K) or not np.isfinite(arr).all():
            raise RuntimeError(f"bad {tag} logits {arr.shape}")
        results[tag] = {
            "path": str(OUT / f"449_{tag}_logits.npy"),
            "shape": list(arr.shape),
            "full_argmax_ba": float((arr.argmax(1) == y).mean()),
        }
        gate_path = OUT / f"449_{tag}_gate.json"
        run([str(PY), str(ROOT / "scripts/canonical_gate.py"), "--signal",
             str(OUT / f"449_{tag}_logits.npy"), "--name", name, "--out", str(gate_path)])
        results[tag]["gate"] = json.loads(gate_path.read_text())["guard"]
        stab_path = OUT / f"449_{tag}_stability_meta.json"
        run([str(PY), str(ROOT / "tmp/379_signal_stability.py"), "--signal",
             str(OUT / f"449_{tag}_logits.npy"), "--name", name, "--out", str(stab_path)])
        stab = json.loads(stab_path.read_text())
        results[tag]["stability"] = {
            "winners": stab["winners"],
            "guard": stab["guard"],
            "combinations": {
                k: {
                    "canonical": v["blocks"]["canonical_0_15"]["mean"],
                    "fresh8k": v["blocks"]["fresh_8000_8015"]["mean"],
                    "fresh16k": v["blocks"]["fresh_16000_16015"]["mean"],
                    "outer8k": v["outer_fresh_8000_8015"]["mean"],
                    "outer8k_npass": v["outer_fresh_8000_8015"]["npass_4"],
                    "stable": v["stable"],
                }
                for k, v in stab["combinations"].items()
            },
        }

    best = "center" if results["center"]["gate"]["gate"] >= results["plain"]["gate"]["gate"] else "plain"
    verdict = {
        "experiment": "449 same-prompt-triplet ModernBERT-large on 103k novel rows",
        "remote": "requin", "remote_meta": meta,
        "structural_caveat": (
            "0 same-model duplicate rows across 16,637 real novel prompt groups: "
            "the literal same-model/same-prompt positive requested in the brief "
            "does not exist in the data. Pre-declared feasible substitute: "
            "same-model positive from a DIFFERENT prompt + different-model "
            "negative from the SAME prompt."
        ),
        "design_caveat": (
            "novel-only training is fold-independent, so ONE fit produced all "
            "2699 official logits; official labels were never used in training, "
            "giving strictly stronger fold leakage protection than 5 fold fits."
        ),
        "results": results,
        "best_arm": best,
        "gate_ref": cg.REF,
        "all_guards_pass": bool(results[best]["gate"]["all_guards_pass"]),
        "stable_winners": results[best]["stability"]["winners"],
        "promotion": (
            "PROMOTABLE" if results[best]["gate"]["all_guards_pass"]
            and results[best]["stability"]["winners"] else "NOT PROMOTED"
        ),
        "elapsed_s": round(time.time() - t0, 1),
    }
    atomic_json(OUT / "449_final_report.json", verdict)
    print(json.dumps({
        "best_arm": best,
        "center_gate": results["center"]["gate"],
        "plain_gate": results["plain"]["gate"],
        "center_winners": results["center"]["stability"]["winners"],
        "plain_winners": results["plain"]["stability"]["winners"],
        "promotion": verdict["promotion"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
