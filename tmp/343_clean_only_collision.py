#!/usr/bin/env python3
"""ROOT-CAUSE TEST (§80): clean-only OOF stack + frozen collision decoder.

§77 showed the sibling-collision F1-outer0 failure (0.768089 >= 0.75) survives
dropping ``lo``/``lg`` because the confirmed subset STILL contains ``base12``
(12 prefit-contaminated readouts; §78: base12 assembled outer0 = 0.751391).

This is the genuine test: DROP base12 ENTIRELY. Build the stack ONLY from the
five clean, fold-verified leak-free OOF signals:

    pb115, e2, p2x_g1, q8n_plain, glm_marginal_0.60

and ask whether the label-free jtheyogi collision decoder (T = 2.0 frozen from
§76, NO tuning) lifts this CLEAN-ONLY stack to a stable >= 0.765 WITH F1 outer0
< 0.75.

PRE-DECLARED, FROZEN BEFORE ANY SCORING (no eval-block tuning):
  * combo = CLEAN_ONLY (exactly the five signals above; no base12, no lo/lg);
  * weights = exact cross-fitted ``canonical_gate.gate_nm`` Nelder-Mead protocol
    (``cg.FIX`` TS pinned 0.45; there is NO ``TS`` signal in this stack, so all
    five weights are free -- declared here, not selected by any result);
  * T = 2.0 taken verbatim from §76's de-biased pre-declared choice;
  * blocks: selection 24000-24127 / 32000-32127, held-out 8000-8127 /
    16000-16127 / canonical 0-127, outer1-4 with weights fit OUTSIDE each fold;
  * ORACLE prompt_id groups AND label-free text-INFERRED k=150 groups;
  * 128 k=2 draws per block;
  * F1/F2/F3 guard on the RAW assembled OOF via ``canonical_gate.py --signal``.

NOTHING is reimplemented: the neighbor graph, collision rule, cross-fitted
weights, samplers, BA helpers and guard are the verbatim functions of tmp/340,
tmp/334, tmp/257, tmp/321, tmp/341 and scripts/canonical_gate.py. Only the
signal-set builder (base12 deliberately removed) and the thin driver are new.

No push, no submit, no ledger/nbs change. Light local CPU only
(OMP_NUM_THREADS=1); no xssh/GPU/download/test data.

Usage::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      .venv/bin/python tmp/343_clean_only_collision.py \
      --out assets/outputs/clean_only_collision_meta.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"

# ---- PRE-DECLARATION (frozen before any block is touched) ---------------------
BAR = 0.765
T = 2.0  # frozen from §76's pre-declared de-biased choice; NO tuning here
K_INFERRED = 150
COMBO = "clean_only"
CLEAN_NAMES = ("pb115", "e2", "p2x_g1", "q8n_plain")
GLM_PATH = OUT / "glm_marginal_0.60_oof.npy"
OOF_PATH = OUT / "clean_only_oof.npy"
GUARD_PATH = OUT / "canonical_gate_clean_only.json"
SELECTION_BLOCKS = {
    "fresh24000": list(range(24000, 24128)),
    "fresh32000": list(range(32000, 32128)),
}
EVAL_BLOCKS = {
    "fresh8000": list(range(8000, 8128)),
    "fresh16000": list(range(16000, 16128)),
    "canonical": list(range(0, 128)),
}
OUTERS = ("outer1", "outer2", "outer3", "outer4")


def _load(alias: str, rel: str) -> Any:
    spec = importlib.util.spec_from_file_location(alias, ROOT / rel)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {rel}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m340 = _load("unbiased_343", "tmp/340_collision_unbiased.py")
m341 = _load("subset_343", "tmp/341_collision_confirmed_subset.py")
m334 = _load("wave_343", "tmp/334_new_kernel_wave_rules.py")
m257 = _load("inferred_343", "tmp/257_pb115_inferred_groups.py")
m321 = _load("k3_343", "tmp/321_k3_decoder_sweep.py")
m250 = _load("signal_combo_343", "tmp/250_signal_combo.py")


def build_clean_only(ctx: dict[str, Any]) -> dict[str, np.ndarray]:
    """ONLY the five clean fold-verified signals -- no base12, no lo/lg.

    Unlike tmp/341::build_confirmed_subset this deliberately does NOT call
    ``cg.base_z(ctx)``. Every component is a leak-free OOF readout per §§34/39
    and ``glm_marginal_oof_meta.json``.
    """
    cands = m250.load_candidates()
    Z = {name: cands[name] for name in CLEAN_NAMES}
    Z["glm"] = cg.normz(np.load(GLM_PATH))
    base_keys = set(cg.base_z(ctx)) | {"lo", "lg"}
    leaked = base_keys.intersection(Z)
    if leaked:
        raise RuntimeError(f"base12/lo/lg leaked into clean-only stack: {sorted(leaked)}")
    for name, arr in Z.items():
        if arr.shape != (ctx["N"], cg.K) or not np.isfinite(arr).all():
            raise RuntimeError(f"clean signal {name} failed shape/finite assertion")
    return Z


def run_guard(oof: np.ndarray) -> dict[str, Any]:
    """RAW assembled OOF -> F1/F2/F3 via ``scripts/canonical_gate.py --signal``."""
    with OOF_PATH.open("wb") as fh:
        np.save(fh, oof)
    env = dict(os.environ)
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cp = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "canonical_gate.py"),
            "--signal",
            str(OOF_PATH),
            "--name",
            "clean_only",
            "--out",
            str(GUARD_PATH),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"canonical_gate.py --signal failed: {cp.stderr.strip()}")
    guard = json.loads(GUARD_PATH.read_text(encoding="utf-8"))["guard"]
    if guard["signal"] != "clean_only":
        raise RuntimeError("guard report name mismatch")
    return guard


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT / "clean_only_collision_meta.json")
    args = ap.parse_args(argv)
    t0 = time.time()

    ctx = cg.context()
    ref = float(cg.baseline(ctx)["baseline_nm"])
    assert abs(ref - cg.REF) < 1e-9, f"REF drift: {ref} != {cg.REF}"
    print(f"REF reproduced: {ref:.16f}", flush=True)

    Z = build_clean_only(ctx)
    y = ctx["y"]
    ids = ctx["train"]["id"].astype(str).tolist()
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    links_full = m334.blind_neighbors(texts, ids, k=8)

    # Exact cross-fitted NM weights (cg.FIX TS pinned 0.45; no TS signal here so
    # all five weights are free), identical protocol to §76/tmp/341.
    gate, _ = cg.gate_nm(Z, ctx)
    W = m257.crossfit_weights(Z, ctx, fit_rows=None)
    logits = W.sum(0)
    arg = logits.argmax(1)
    sweep_canon = m321.score_in_fold_k(W, ctx, 2, list(range(16)), "argmax")["mean"]
    assert abs(sweep_canon - gate) < 1e-9, f"clean sweep {sweep_canon} != gate {gate}"
    prob = softmax(T * logits, axis=1)
    col = m334.apply_collision(prob, arg, cg.CLASSES, links_full, ids)
    n_flipped = int((col != arg).sum())
    print(f"clean-only gate={gate:.9f}; sweep={sweep_canon:.9f}; T={T:g}; "
          f"flips={n_flipped}", flush=True)

    # Fold-wise pre-drawn k=2 samples, identical RNG protocol to tmp/340/341.
    fold_rows = [np.where(ctx["folds"] == f)[0] for f in range(5)]
    fold_groups = [m321.k_groups(te, ctx, 2) for te in fold_rows]
    sel_samples = {
        b: m340.sample_matrix(fold_groups, seeds) for b, seeds in SELECTION_BLOCKS.items()
    }
    eval_samples = {
        b: m340.sample_matrix(fold_groups, seeds) for b, seeds in EVAL_BLOCKS.items()
    }

    report: dict[str, Any] = {
        "rule": "jtheyogi exp28/29 cell 36 sibling collision (verbatim tmp/334; cut=0.16, weight=0.5, k=8)",
        "purpose": "ROOT-CAUSE TEST §80: does clean-only stack (base12 dropped) + frozen collision reach stable >=0.765 WITH F1 outer0 < 0.75?",
        "ref": cg.REF,
        "ref_reproduced": ref,
        "pre_declaration": {
            "combo": COMBO,
            "signals": list(CLEAN_NAMES) + ["glm_marginal_0.60"],
            "base12": "DROPPED ENTIRELY (the §77 root cause)",
            "lo_lg": "DROPPED",
            "weights": "exact canonical_gate.gate_nm cross-fitted NM, cg.FIX TS pinned 0.45 "
                       "(no TS signal in this stack -> all 5 weights free)",
            "T": T,
            "T_source": "frozen from §76 pre-declared de-biased choice (24000/32000 only)",
            "tuning_here": "NONE - no sweep, no combo/seed/temperature selection on any block",
            "draws_per_block": 128,
            "groups": "ORACLE prompt_id AND label-free text-INFERRED k=150",
            "frozen_before_scoring": True,
        },
        "provenance": {
            "pb115": "§39 fold-held 115-feature head",
            "e2": "§34 halley1812 per-fold head (provenance-confirmed)",
            "p2x_g1": "§34 halley1812 per-fold head (provenance-confirmed)",
            "q8n_plain": "§39/§37 fold-held q8-native24 plain readout",
            "glm_marginal_0.60": "deterministic on fold-held PB115 logits + frozen base stack, "
                                 "fold-local temperature match on unlabeled logits "
                                 "(glm_marginal_oof_meta.json)",
            "all_fold_verified": True,
        },
        "weights": {
            "clean_only_gate_nm": gate,
            "clean_only_sweep_canon16": sweep_canon,
            "abs_diff": abs(sweep_canon - gate),
        },
        "collision": {
            "source": "verbatim tmp/334 apply_collision / collision_step / blind_neighbors",
            "cut": 0.16,
            "weight": 0.5,
            "k": 8,
            "families": ["gpt-", "claude-", "gemini-"],
            "n_flipped_infold": n_flipped,
            "leakage": "text TF-IDF word(1,2)+char_wb(4,5) mutual neighbors (0.65/0.35, sim>=0.08); "
                       "zero labels in the rule",
        },
        "bar": BAR,
        "selection_blocks": {},
        "held_out_in_fold": {},
        "outer": {},
        "npass": {},
    }

    # ---- Selection blocks: transparency only, T was frozen before touching ----
    for b, samples in sel_samples.items():
        r = m341.block_result(col, arg, y, samples)
        report["selection_blocks"][b] = r
        print(f"selection   {b:10s} arg={r['argmax']:.6f} col={r['collision']:.6f} "
              f"delta={r['delta']:+.6f} pass={r['pass']}", flush=True)

    # ---- Held-out in-fold blocks ----
    for b, samples in eval_samples.items():
        r = m341.block_result(col, arg, y, samples)
        report["held_out_in_fold"][b] = r
        print(f"held in-fold {b:10s} arg={r['argmax']:.6f} col={r['collision']:.6f} "
              f"delta={r['delta']:+.6f} pass={r['pass']}", flush=True)

    # ---- Prompt-disjoint outer1-4, weights fit OUTSIDE each fold ----
    groups_inferred = m257.infer_groups(texts, K_INFERRED)
    for name in OUTERS:
        rows = m257.outer_rows(ctx, name)
        loc = [ids[i] for i in rows]
        lk = m334.blind_neighbors([texts[i] for i in rows], loc, k=8)
        lo = m257.crossfit_weights(
            Z, ctx, fit_rows=np.setdiff1d(np.arange(ctx["N"]), rows)
        ).sum(0)[rows]
        _, co = m334.preds_with_rule(T * lo, rows, ctx, lk, loc, "collision")
        pa = np.full(ctx["N"], -1, dtype=int)
        pc = np.full(ctx["N"], -1, dtype=int)
        pa[rows], pc[rows] = lo.argmax(1), co
        entry: dict[str, Any] = {}
        for b, seeds in EVAL_BLOCKS.items():
            so = [m321.sample_k(m321.k_groups(rows, ctx, 2), sd, 2) for sd in seeds]
            si = [
                m321.sample_k(m257.groups_on_rows(groups_inferred, rows), sd, 2)
                for sd in seeds
            ]
            entry[b] = {
                "oracle": {
                    "argmax": m340.ba_from_samples(pa, y, [so])["mean"],
                    "collision": m340.ba_from_samples(pc, y, [so])["mean"],
                },
                "inferred": {
                    "argmax": m340.ba_from_samples(pa, y, [si])["mean"],
                    "collision": m340.ba_from_samples(pc, y, [si])["mean"],
                },
            }
            entry[b]["oracle"]["pass"] = bool(entry[b]["oracle"]["collision"] >= BAR)
            entry[b]["inferred"]["pass"] = bool(entry[b]["inferred"]["collision"] >= BAR)
        report["outer"][name] = entry
        print(f"held outer {name:7s} " + " ".join(
            f"{b}:O {entry[b]['oracle']['argmax']:.4f}->{entry[b]['oracle']['collision']:.4f} "
            f"I {entry[b]['inferred']['argmax']:.4f}->{entry[b]['inferred']['collision']:.4f}"
            for b in EVAL_BLOCKS
        ), flush=True)

    # ---- npass summary --------------------------------------------------------
    npass: dict[str, Any] = {
        "selection_in_fold_blocks": sum(v["pass"] for v in report["selection_blocks"].values()),
        "selection_in_fold_total": len(SELECTION_BLOCKS),
        "held_out_in_fold_blocks": sum(v["pass"] for v in report["held_out_in_fold"].values()),
        "held_out_in_fold_total": len(EVAL_BLOCKS),
        "outer_folds": {},
    }
    for mode in ("oracle", "inferred"):
        npass["outer_folds"][mode] = {
            b: {
                "n_ge_bar": sum(report["outer"][n][b][mode]["pass"] for n in OUTERS),
                "total": len(OUTERS),
            }
            for b in EVAL_BLOCKS
        }
    report["npass"] = npass

    # ---- Mandatory F1/F2/F3 guard on the RAW assembled OOF --------------------
    guard = run_guard(logits)
    report["f1_outer0_guard"] = guard
    print(f"guard F1 outer0={guard['outer0']:.6f} (F1_pass={guard['F1']}) "
          f"F2 corr={guard['corr']:.6f} (F2_pass={guard['F2']}) "
          f"F3 gain={guard['gain']:+.6f} (F3_pass={guard['F3']}) "
          f"all={guard['all_guards_pass']}", flush=True)

    # ---- Verdict --------------------------------------------------------------
    held_pass = npass["held_out_in_fold_blocks"] == npass["held_out_in_fold_total"]
    oracle_ge3 = all(v["n_ge_bar"] >= 3 for v in npass["outer_folds"]["oracle"].values())
    inferred_ge3 = all(v["n_ge_bar"] >= 3 for v in npass["outer_folds"]["inferred"].values())
    oracle_all4 = all(v["n_ge_bar"] == 4 for v in npass["outer_folds"]["oracle"].values())
    inferred_all4 = all(v["n_ge_bar"] == 4 for v in npass["outer_folds"]["inferred"].values())
    stable = bool(held_pass and oracle_ge3 and inferred_ge3)
    legitimate = bool(stable and guard["F1"])
    report["verdict"] = {
        "bar": BAR,
        "held_out_in_fold_all_pass": bool(held_pass),
        "outer_oracle_at_least_3of4_all_blocks": bool(oracle_ge3),
        "outer_inferred_at_least_3of4_all_blocks": bool(inferred_ge3),
        "outer_oracle_all_4folds_all_blocks": bool(oracle_all4),
        "outer_inferred_all_4folds_all_blocks": bool(inferred_all4),
        "stable_ge_bar": stable,
        "F1_outer0_lt_075": bool(guard["F1"]),
        "F2_corr_lt_088": bool(guard["F2"]),
        "F3_gain_gt_0005": bool(guard["F3"]),
        "first_legitimate_deployment_candidate": legitimate,
        "statement": (
            "CLEAN-ONLY stack + frozen collision reaches stable >=0.765 (held-out 3/3, "
            "outer >=3/4) AND F1 outer0 < 0.75 -> first legitimate deployment candidate"
            if legitimate else
            "CLEAN-ONLY stack + frozen collision FAILS the legitimacy criteria: "
            + ("" if stable else "stable >=0.765 NOT reached; ")
            + ("" if guard["F1"] else
               f"F1 outer0 = {guard['outer0']:.6f} >= 0.75 (clean ref 0.4838) -> FAIL")
        ),
        "f2_f3_note": "F2/F3 on an assembled stack are structural (the guarded object is the whole "
                      "stack, not a new orthogonal candidate signal); §78. The brief's blocking "
                      "criterion is F1 outer0 < 0.75.",
        "caveats": [
            "T=2 inherited from §76 (already de-biased there); no tuning performed in this test",
            "local k=2 proxy; no fresh live LB re-read",
            "rule absent from every submitted kernel; no push/submit",
        ],
    }

    report["leakage_controls"] = [
        "base12 DROPPED ENTIRELY (the §77 contamination root cause); lo/lg also dropped",
        "all five signals fold-verified/provenance-confirmed; glm_marginal_0.60 deterministic "
        "on fold-held PB115 logits with fold-local temperature match on unlabeled logits",
        "ensemble weights are the exact cross-fitted canonical_gate fit (cg.FIX TS pinned 0.45, "
        "no TS signal in this stack -> 5 free weights); outer weights fit without the outer fold's labels",
        "collision graph is text-only mutual TF-IDF neighbors; zero labels in the rule",
        "T=2 frozen from §76; no outer0 tuning, no temperature/seed/combo selection on any held-out block, no test data",
    ]
    report["compute"] = "light local CPU only (OMP_NUM_THREADS=1); no xssh/GPU/download; no push/submit; no ledger/nbs change"
    report["elapsed_s"] = float(time.time() - t0)

    t = args.out.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    t.replace(args.out)
    print(f"meta -> {args.out} ({report['elapsed_s']:.1f}s)", flush=True)
    print(json.dumps(report["verdict"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
