#!/usr/bin/env python3
"""exp505 local collector: copy back fold artifacts, assemble OOFs, gate, report.

LOCAL ONLY (light metric gates, no training, no Kaggle writes).  Copies the
per-fold atomic OOF files from the assigned xssh host, assembles every
(cell, arm) into a finite (2699, 18) matrix in canonical CLASSES order, selects
the PRE-DECLARED primary arm, runs the canonical F1/F2/F3 guard, the 379
fresh-seed + prompt-disjoint stability protocol, and the FAM+GLM gate_nm combo.

Primary selection rule (fixed, declared before any result was seen): the first
supported cell in the fixed order (1.0,0.6), (1.0,0.8), (0.5,0.6), (0.5,0.8),
``filtered`` arm.  A cell is unsupported if fewer than 18 novel rows survived.

Examples::

    OMP_NUM_THREADS=1 .venv/bin/python tmp/505_finalize.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
PARTS = OUT / "pseudolabel_parts"
PY = ROOT / ".venv" / "bin" / "python"
HOST = os.environ.get("EXP505_HOST", "gymnote")
PREFIX = os.environ.get("EXP505_PREFIX", "505")
REMOTE = os.environ.get("EXP505_REMOTE", "/tmp/ntl/505")
CELL_ORDER = tuple(
    (float(c.split(":")[0]), float(c.split(":")[1]))
    for c in os.environ.get(
        "EXP505_CELLS", "1.0:0.6,1.0:0.8,0.5:0.6,0.5:0.8"
    ).split(",")
    if c.strip()
)
ARMS = ("filtered", "control")


def run(cmd: list[str], *, capture: bool = False) -> subprocess.CompletedProcess:
    """Run a local command with bounded BLAS threads.

    Args:
        cmd: argv list.
        capture: capture stdout/stderr when True.

    Returns:
        CompletedProcess.
    """
    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    print("RUN", " ".join(str(c) for c in cmd[:7]), flush=True)
    return subprocess.run(cmd, check=True, capture_output=capture, text=capture, env=env)


def xrun(cmd: str, *, capture: bool = False) -> subprocess.CompletedProcess:
    """Run a remote check command on HOST via xssh.

    Args:
        cmd: remote shell command string.
        capture: capture stdout/stderr when True.

    Returns:
        CompletedProcess.
    """
    return run(["xssh", "-m", HOST, "run", cmd], capture=capture)


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    """Atomically write a JSON report.

    Args:
        path: destination path.
        obj: JSON-serializable dictionary.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def cell_name(T: float, t: float) -> str:
    """Filename stem for a (temperature, threshold) cell.

    Args:
        T: teacher softmax temperature.
        t: confidence threshold.

    Returns:
        Stem such as ``T1p0_t0p6``.
    """
    return f"T{str(T).replace('.', 'p')}_t{str(t).replace('.', 'p')}"


def main() -> int:
    """Assemble, gate and report every cell/arm; persist the verdict.

    Returns:
        0 on success, 2 if the remote job is not finished.
    """
    t0 = time.time()
    chk = xrun(f"test -f {REMOTE}/out/{PREFIX}_DONE.flag && echo DONE || echo PENDING", capture=True)
    if "DONE" not in chk.stdout:
        print("REMOTE JOB NOT DONE -- nothing copied back; re-run later", file=sys.stderr)
        print(chk.stdout, file=sys.stderr)
        return 2

    ctx = cg.context()
    PARTS.mkdir(parents=True, exist_ok=True)
    meta_files = [f"{PREFIX}_meta.json"] + [f"{PREFIX}_fold{f}_meta.json" for f in range(5)]
    for name in meta_files:
        dest = PARTS / name
        run(["xssh", "-m", HOST, "scp", f":{REMOTE}/out/{name}", str(dest)])

    # Assemble every available (cell, arm) OOF from five per-fold files.
    assembled: dict[str, np.ndarray] = {}
    fold_reports: dict[str, dict[str, Any]] = {}
    for f in range(5):
        fold_reports[str(f)] = json.loads((PARTS / f"{PREFIX}_fold{f}_meta.json").read_text())

    for T, t in CELL_ORDER:
        stem = cell_name(T, t)
        for arm in ARMS:
            blocks = []
            ok = True
            for f in range(5):
                name = f"{PREFIX}_fold{f}_{stem}_{arm}_oof.npy"
                dest = PARTS / name
                run(["xssh", "-m", HOST, "scp", f":{REMOTE}/out/{name}", str(dest)])
                arr = np.load(dest)
                if arr.shape != (len(np.where(ctx["folds"] == f)[0]), cg.K) or not np.isfinite(arr).all():
                    print(f"BAD fold block {name}: {arr.shape}", file=sys.stderr)
                    ok = False
                    break
                blocks.append((int(np.where(ctx["folds"] == f)[0][0]), arr))
            if not ok or len(blocks) != 5:
                print(f"SKIP {stem}/{arm}: incomplete folds", file=sys.stderr)
                continue
            oof = np.zeros((ctx["N"], cg.K), dtype=np.float64)
            for start, arr in blocks:
                te = np.where(ctx["folds"] == ctx["folds"][start])[0]
                oof[te] = arr
            if not np.isfinite(oof).all():
                raise RuntimeError(f"non-finite assembled OOF for {stem}/{arm}")
            path = OUT / f"{PREFIX}_{stem}_{arm}_oof.npy"
            tmp = path.with_suffix(".npy.tmp")
            with tmp.open("wb") as fh:
                np.save(fh, oof)
            os.replace(tmp, path)
            assembled[f"{stem}/{arm}"] = oof

    if not assembled:
        print("NO OOF ASSEMBLED", file=sys.stderr)
        return 2

    # Pre-declared primary selection.
    primary_key = None
    for T, t in CELL_ORDER:
        stem = cell_name(T, t)
        key = f"{stem}/filtered"
        if key in assembled:
            f0 = fold_reports["0"]["cells"].get(stem, {})
            if int(f0.get("n_kept", 0)) >= cg.K:
                primary_key = key
                break
    if primary_key is None:
        print("NO SUPPORTED PRIMARY CELL", file=sys.stderr)
        return 2

    primary = assembled[primary_key]
    dest = OUT / "pseudolabel_oof.npy"
    tmp = dest.with_suffix(".npy.tmp")
    with tmp.open("wb") as fh:
        np.save(fh, primary)
    os.replace(tmp, dest)

    report: dict[str, Any] = {
        "experiment": 505,
        "hypothesis": "self-training / pseudo-label denoising of the noisy novel pool",
        "teacher_substitution": (
            "FOLD-HELD compact TF-IDF word(1,2)+char_wb(3,5) -> SVD256 -> LR(C=1,balanced); "
            "the 14-signal v47 OOF stack has no extractor for arbitrary novel text"
        ),
        "agreement_filter": "teacher top-1 == noisy source label",
        "thresholds": [0.6, 0.8],
        "temperatures": [1.0, 0.5],
        "ref": cg.REF,
        "primary_key": primary_key,
        "primary_oof": str(dest.relative_to(ROOT)),
        "gates": {},
        "stability": {},
        "combo": {},
        "fold_reports": fold_reports,
    }

    for key, _arr in assembled.items():
        gate_path = OUT / f"{PREFIX}_{key.replace('/', '_')}_gate.json"
        run([
            str(PY), str(ROOT / "scripts/canonical_gate.py"),
            "--signal", str(OUT / f"{PREFIX}_{key.replace('/', '_')}_oof.npy"),
            "--name", key.replace("/", "_"), "--out", str(gate_path),
        ])
        report["gates"][key] = json.loads(gate_path.read_text())["guard"]
        print(
            f"{key:20s} gate={report['gates'][key]['gate']:.6f} "
            f"gain={report['gates'][key]['gain']:+.6f} "
            f"F1/F2/F3={report['gates'][key]['F1']}/{report['gates'][key]['F2']}/{report['gates'][key]['F3']}",
            flush=True,
        )

    # Stability on the primary and on the row-count-matched control of the same cell.
    stab_targets = [primary_key] + [k for k in assembled if k.startswith(primary_key.split("/")[0] + "/") and k != primary_key]
    ctrl_key = primary_key.split("/")[0] + "/control"
    if ctrl_key in assembled:
        stab_targets = [primary_key, ctrl_key]
    for key in stab_targets:
        name = PREFIX + "_" + key.replace("/", "_")
        stab_path = OUT / f"{name}_stability_meta.json"
        run([
            str(PY), str(ROOT / "tmp/379_signal_stability.py"),
            "--signal", str(OUT / f"{name}_oof.npy"), "--name", name, "--out", str(stab_path),
        ])
        stab = json.loads(stab_path.read_text())
        report["stability"][key] = {
            "winners": stab["winners"],
            "guard": stab["guard"],
            "blocks": {k: v["mean"] for k, v in stab["combinations"]["standalone_in_base"]["blocks"].items()},
            "outer": stab["combinations"]["standalone_in_base"]["outer"],
        }

    # FAM+GLM gate_nm combo (tmp/486 recipe) with the new signal as an extra head.
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    trial = dict(cg.base_z(ctx))
    trial["FAM"], trial["GLM"] = fam, glm
    trial["PSEUDO"] = cg.normz(primary)
    combo_gate, detail = cg.gate_nm(trial, ctx)
    report["combo"] = {
        "recipe": "base12 + FAM + GLM + PSEUDO, canonical gate_nm (weights fit on 4 folds, scored on 5th)",
        "gate": float(combo_gate),
        "gain_vs_ref": float(combo_gate - cg.REF),
        "folds": {str(k): float(v) for k, v in detail.items()},
    }

    report["verdict"] = (
        "PROMOTED_CANDIDATE"
        if report["gates"][primary_key]["all_guards_pass"]
        and report["stability"].get(primary_key, {}).get("winners")
        else "NO_PROMOTION: self-training signal did not pass guards + strict stability"
    )
    report["elapsed_s"] = round(time.time() - t0, 1)
    atomic_json(OUT / f"{PREFIX}_final_report.json", report)

    # Remote scratch cleanup only after every artifact is safely local.
    xrun(f"rm -rf {REMOTE} && echo CLEANED")
    print(f"PRIMARY={primary_key} VERDICT={report['verdict']}", flush=True)
    print(f"-> {OUT / f'{PREFIX}_final_report.json'} in {report['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
