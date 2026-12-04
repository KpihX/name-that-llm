#!/usr/bin/env python3
"""exp478 local collector: copy back, gate, stability-check, report, clean up.

LOCAL-ONLY orchestration.  Waits for the three remote arm DONE flags, copies
every artifact into NEW ``assets/outputs/478_*`` files, verifies canonical
class order and shapes, runs the canonical F1/F2/F3 guard and the 379
fresh-seed + prompt-disjoint stability protocol on all six OOF matrices
(3 margin thresholds x {filter, row-count-matched control}), then writes an
honest verdict.  No Kaggle writes; no docs/nbs/scripts modification.

Examples::

    .venv/bin/python tmp/478_collect.py

    >>> from pathlib import Path  # doctest: +SKIP
    >>> Path('assets/outputs').is_dir()  # doctest: +SKIP
    True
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
PY = ROOT / ".venv" / "bin" / "python"
HOST = "requin"
REMOTE = "/tmp/ntl/478"
ARMS = ("0.3", "0.6", "1.0")
VARIANTS = ("filter", "control")


def run(cmd: list[str], *, capture: bool = False) -> subprocess.CompletedProcess:
    """Run a local command with bounded BLAS threads.

    Args:
        cmd: argv list.
        capture: capture stdout/stderr when True.

    Returns:
        CompletedProcess.

    Examples::

        >>> run(['echo', 'ok'], capture=True).stdout.strip()  # doctest: +SKIP
        'ok'
    """
    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
    print("RUN", " ".join(str(c) for c in cmd[:6]), flush=True)
    return subprocess.run(cmd, check=True, capture_output=capture, text=capture, env=env)


def xrun(cmd: str, *, capture: bool = False) -> subprocess.CompletedProcess:
    """Run a remote check command on HOST via xssh.

    Args:
        cmd: remote shell command (single-quoted by caller).
        capture: capture stdout/stderr when True.

    Returns:
        CompletedProcess.

    Examples::

        >>> xrun('echo ok', capture=True).stdout.strip()  # doctest: +SKIP
        '── requin.polytechnique.fr ──\\nok'
    """
    return run(["xssh", "-m", HOST, "run", cmd], capture=capture)


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    """Atomically write a JSON report.

    Args:
        path: destination path.
        obj: JSON-serializable dictionary.

    Returns:
        None.

    Examples::

        >>> atomic_json(Path('/tmp/x.json'), {'a': 1})  # doctest: +SKIP
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def tag(t: str) -> str:
    """Turn a threshold into an artifact-safe tag.

    Args:
        t: threshold string such as ``0.3``.

    Returns:
        Tag string such as ``0p3``.

    Examples::

        >>> tag('0.3')
        '0p3'
        >>> tag('1.0')
        '1p0'
    """
    return t.replace(".", "p")


def main() -> int:
    """Collect and evaluate all six arms; write the final report.

    Returns:
        0 on success, 2 if a remote arm is not finished.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    chk = xrun(
        "for t in 0p3 0p6 1p0; do test -f " + REMOTE + "/out/478_arm_${t}_DONE.flag "
        "&& echo ${t}:DONE || echo ${t}:PENDING; done",
        capture=True,
    )
    if chk.stdout.count(":DONE") != 3:
        print("REMOTE ARMS NOT ALL DONE -- nothing copied back; re-run later", file=sys.stderr)
        print(chk.stdout, file=sys.stderr)
        return 2

    ctx = cg.context()
    report: dict[str, Any] = {
        "experiment": 478,
        "hypothesis": (
            "novel-pool label noise can be filtered by stage-A official-only "
            "decision margin; a clean subset may generalize to unseen official prompts"
        ),
        "protocol": {
            "stageA": "TF-IDF word(1,2)+char_wb(3,5)+SGD(modified_huber) fit on all 2699 official rows; margin=top1-top2",
            "stageB": "fresh identical TF-IDF+SGD on official FIT rows (4/5 folds)+kept novel rows; score held-out fold",
            "thresholds": list(ARMS),
            "control": "row-count-matched uniform novel sample, no margin filter, fixed seed",
            "dedup": "exact normalized-text duplicates of official train removed from novel pool",
            "gate": "scripts/canonical_gate.py F1<0.75, F2<0.88, gain>+0.005, REF exact",
            "stability": "tmp/379_signal_stability.py, 5 seed blocks + outer1-4",
        },
        "ref": cg.REF,
        "arms": {},
    }

    for t in ARMS:
        tg = tag(t)
        metas: dict[str, dict[str, Any]] = {}
        for variant in VARIANTS:
            prefix = f"478_{variant}_{tg}"
            meta_name = f"478_arm_{tg}_meta.json"
            if meta_name not in metas:
                dest_meta = OUT / f"478_arm_{tg}_meta.json"
                run(["xssh", "-m", HOST, "scp", f":{REMOTE}/out/{meta_name}", str(dest_meta)])
                metas[meta_name] = json.loads(dest_meta.read_text())
            meta = metas[meta_name]
            if meta["classes"] != cg.CLASSES:
                raise RuntimeError(f"canonical class order mismatch in {meta_name}")
            dest_oof = OUT / f"{prefix}_oof.npy"
            run(["xssh", "-m", HOST, "scp", f":{REMOTE}/out/{prefix}_oof.npy", str(dest_oof)])
            arr = np.load(dest_oof)
            if arr.shape != (ctx["N"], cg.K) or not np.isfinite(arr).all():
                raise RuntimeError(f"bad OOF {dest_oof}: {arr.shape}")

            gate_path = OUT / f"{prefix}_gate.json"
            run([
                str(PY), str(ROOT / "scripts/canonical_gate.py"),
                "--signal", str(dest_oof), "--name", prefix, "--out", str(gate_path),
            ])
            gate = json.loads(gate_path.read_text())["guard"]

            stab_path = OUT / f"{prefix}_stability_meta.json"
            run([
                str(PY), str(ROOT / "tmp/379_signal_stability.py"),
                "--signal", str(dest_oof), "--name", prefix, "--out", str(stab_path),
            ])
            stab = json.loads(stab_path.read_text())
            combos = stab["combinations"]
            report["arms"][f"{variant}_{tg}"] = {
                "threshold": float(t),
                "variant": variant,
                "oof": str(dest_oof.relative_to(ROOT)),
                "n_kept_filter": int(meta["kept"]["n"]),
                "n_sampled_control": int(meta["control"]["n"]),
                "kept_per_source": meta["kept"]["per_source_counts"],
                "full_argmax_ba": float(meta["arms"][variant]["full_argmax_ba"]),
                "gate": gate,
                "stability": {
                    "winners": stab["winners"],
                    "guard": stab["guard"],
                    "ref_reproduced": stab["ref_reproduced"],
                    "seed_blocks": stab["seed_blocks"],
                    "combinations": {
                        k: {
                            "blocks": {b: v["mean"] for b, v in c["blocks"].items()},
                            "blocks_ge_bar": c["blocks_ge_bar"],
                            "outer1_4": {b: c[f"outer_{b}"] for b in ("fresh_8000_8015", "fresh_16000_16015")},
                            "outer_blocks_ge3of4": c["outer_blocks_ge3of4"],
                            "stable": c["stable"],
                        }
                        for k, c in combos.items()
                    },
                },
            }
            print(
                f"{variant:8s} t={t} kept={meta['kept']['n']} "
                f"gate={gate['gate']:.6f} gain={gate['gain']:+.6f} "
                f"F1/F2/F3={gate['F1']}/{gate['F2']}/{gate['F3']} "
                f"winners={stab['winners']}",
                flush=True,
            )

    # Attributable filter effect: filter minus row-count-matched control.
    for t in ARMS:
        tg = tag(t)
        f = report["arms"][f"filter_{tg}"]
        c = report["arms"][f"control_{tg}"]
        report["arms"][f"filter_{tg}"]["filter_vs_control"] = {
            "gate_gain_delta": float(f["gate"]["gain"] - c["gate"]["gain"]),
            "outer0_delta": float(f["gate"]["outer0"] - c["gate"]["outer0"]),
            "corr_delta": float(f["gate"]["corr"] - c["gate"]["corr"]),
        }

    promoted = [
        k for k, v in report["arms"].items()
        if v["gate"]["all_guards_pass"] and v["stability"]["winners"]
    ]
    report["promoted"] = promoted
    best = max(report["arms"].items(), key=lambda kv: kv[1]["gate"]["gate"])
    report["best_gate"] = {
        "arm": best[0],
        "gate": best[1]["gate"]["gate"],
        "gain": best[1]["gate"]["gain"],
        "all_guards_pass": best[1]["gate"]["all_guards_pass"],
        "stable_winners": best[1]["stability"]["winners"],
        "gap_to_ref": cg.REF - best[1]["gate"]["gate"],
    }
    report["verdict"] = (
        "PROMOTED_CANDIDATE" if promoted else
        "NO_PROMOTION: margin filtering did not produce a guard+stability-passing signal"
    )
    report["elapsed_s"] = round(time.time() - t0, 1)
    atomic_json(OUT / "478_final_report.json", report)

    # Remote scratch cleanup (only after every artifact is safely local).
    xrun(f"rm -rf {REMOTE} && echo CLEANED")
    print(f"WINNERS={promoted} -> {OUT / '478_final_report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
