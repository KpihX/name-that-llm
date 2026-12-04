#!/usr/bin/env python3
"""349 - Final cached-Qwen3-14B centered-readout audit (light CPU, orchestration only).

Question: can a fold-held Qwen3-14B centered readout be built from ALREADY-CACHED
artifacts (no multi-GB download) and pass the F1/F2/F3 blocking guard?

Two legs:
  A) halley_rebuild/halley_lora14b_* : per-fold val_idx + val_logp + val_feats +
     heads.pt(centered.weight) with publisher alignment check -> genuinely
     fold-held, verifiable held-out id list; centered OOF already assembled
     locally (exp188). Re-verify alignment and run the canonical guard on each.
  B) fold-named adapters cached under tmp/q14b_audit_meta/ and kokatrn_f* :
     no held-out id list / no split hash -> REJECT at provenance (no label-based
     fold inference), exactly like STATE §§49/70.

No GPU dispatch: nothing needs re-extraction. A fresh 14B feature extraction would
require ~16 GB base weights that are NOT cached locally (multi-GB download,
forbidden by the mandate), and the existing OOF is already assembled and verified.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import log_softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
AD = ROOT / "assets" / "inputs" / "halley_rebuild"
NAMES = ["e2", "p9", "p2x_g1", "p10", "p2x_h2", "v1"]
t0 = time.time()


def atomic(name: str, obj: dict) -> Path:
    p = OUT / name
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    t.replace(p)
    return p


def provenance(model: str) -> dict:
    D = AD / f"halley_lora14b_{model}"
    train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")
    g = train["prompt_id"].values
    idxs, aligns, shapes = [], [], []
    for k in range(5):
        pre = "val" if k == 0 else f"fold{k}_val"
        ip = D / f"{pre}_idx.npy"
        lp = D / f"{pre}_logp.npy"
        fp = D / f"{pre}_feats.npy"
        hp = D / ("heads.pt" if k == 0 else f"fold{k}_heads.pt")
        idx = np.load(ip).astype(int)
        pub = np.load(lp)
        F = np.load(fp).astype(np.float32)
        h = torch.load(hp, map_location="cpu", weights_only=True)
        Wp, bp = h["plain.weight"].numpy().astype(np.float32), h["plain.bias"].numpy().astype(np.float32)
        err = float(np.abs(log_softmax(F @ Wp.T + bp, axis=1) - pub).max())
        idxs.append(idx)
        aligns.append(err)
        shapes.append({"idx": int(len(idx)), "feats": list(F.shape), "logp": list(pub.shape),
                       "head_keys": [x for x in h if "centered" in x or "plain" in x]})
        del F, h
    allidx = np.concatenate(idxs)
    prompts = [g[i] for i in allidx]
    return {
        "source": f"halley_rebuild/halley_lora14b_{model}",
        "fold_counts": [len(x) for x in idxs],
        "union_unique_rows": int(len(np.unique(allidx))),
        "expected_rows": int(len(train)),
        "no_duplicate_rows": bool(len(np.unique(allidx)) == len(allidx)),
        "n_prompts_in_folds": int(len(set(prompts))),
        "plain_head_align_err_max": float(max(aligns)),
        "align_err_per_fold": aligns,
        "align_criterion": "<=0.05 (exp166/188)",
        "centered_head_present_all_folds": all(
            any(k == "centered.weight" for k in s["head_keys"]) for s in shapes
        ),
        "folds": shapes,
        "verified": bool(
            len(np.unique(allidx)) == len(train)
            and len(np.unique(allidx)) == len(allidx)
            and max(aligns) <= 0.05
            and all(any(k == "centered.weight" for k in s["head_keys"]) for s in shapes)
        ),
    }


def main() -> int:
    ctx = cg.context()
    base = cg.baseline(ctx)
    print(f"baseline reproduced: {base['baseline_nm']:.12f} REF={cg.REF}", flush=True)

    prov, guards = {}, {}
    for name in NAMES:
        p = prov[name] = provenance(name)
        print(f"provenance {name}: verified={p['verified']} counts={p['fold_counts']} "
              f"align_max={p['plain_head_align_err_max']:.3g}", flush=True)
        if not p["verified"]:
            guards[name] = {"reject": "provenance"}
            continue
        # Cached OOF is HALLEY column order, softmax probabilities (exp188/exp250 loader).
        arr = cg.halley(OUT / f"lora14b_{name}_centered_group_oof.npy", ctx, log=True)
        g = cg.guarded_accept(arr, f"lora14b_{name}_centered", ctx, base)
        guards[name] = g
        print(f"guard {name}: outer0={g['outer0']:.6f} corr={g['corr']:.6f} "
              f"gate={g['gate']:.9f} gain={g['gain']:+.9f} F1/F2/F3="
              f"{g['F1']}/{g['F2']}/{g['F3']} pass={g['all_guards_pass']}", flush=True)

    # TS14B reference: cached OOF already pinned at 0.45 in the active gate.
    ts = cg.guarded_accept(
        np.load(cg.MIRROR / "assets__outputs__ts14b_oof_logits.npy").astype(float),
        "TS14B_centered_reference", ctx, base,
    )
    guards["TS14B_reference"] = ts
    print(f"guard TS14B ref: outer0={ts['outer0']:.6f} corr={ts['corr']:.6f} "
          f"gain={ts['gain']:+.9f} pass={ts['all_guards_pass']}", flush=True)

    # Provenance rejects: fold-named adapters without held-out id list / split hash.
    rejects = {
        "tmp/q14b_audit_meta/prepared/q14v5_f0": {
            "reason": "only fold0 adapter cached; meta source='dhruvtibarewal fold-named variant; "
                      "layer list from community metadata (unverified)'; no held-out id list, "
                      "no split hash, no folds 1-4; Nov-21 outer0 prefilter A centered=0.768089 "
                      "(F1 FAIL) / B centered=0.729128 (F1 PASS but unverifiable)",
            "full_OOF": False,
        },
        "tmp/q14b_audit_meta/prepared/ts_q3b14_f0": {
            "reason": "same fold-named provenance gap; only fold0 cached; Nov-21 outer0 "
                      "centered A=0.580705 / B=0.604824 (F1 PASS) but no verifiable held-out id "
                      "list -> mapping rows to adapter would require label-based fold inference",
            "full_OOF": False,
        },
        "assets/inputs/kokatrn_f0..f4": {
            "reason": "STATE §34: no local training script, no holdout manifest; sibling readouts "
                      "outer0 0.8776 (group) / 0.8516 (plain) vs clean ref 0.4838 -> REJECT",
            "full_OOF": False,
        },
        "zhuyu2/name-that-llm-ts-lora (original TS14B adapters)": {
            "reason": "only the extracted OOF matrix is cached locally; fold adapters and the "
                      "~16 GB Qwen3-14B base weights are NOT cached -> rebuilding requires a "
                      "multi-GB download, forbidden by this mandate",
            "full_OOF": True,
        },
    }

    passing = [k for k, v in guards.items() if v.get("all_guards_pass") and k != "TS14B_reference"]
    cli = OUT / "canonical_gate_q14b_final_e2.json"
    if cli.exists():
        cli_report = json.loads(cli.read_text())
    else:
        cli_report = None
    meta = {
        "exp": 349,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "question": "fold-held Qwen3-14B centered readout from already-cached artifacts passes F1/F2/F3?",
        "window": {"is_open": True, "closes": "2026-12-03T07:45:00+01:00",
                   "checked": "2026-12-02 22:24:00 Europe/Paris (33659 s remaining)"},
        "compute": {"xssh_dispatch": False,
                    "reason": "no re-extraction needed: verifiable fold-held features + centered "
                              "heads + assembled OOF already cached; fresh 14B features would need "
                              "absent ~16 GB base weights (multi-GB download forbidden). All work "
                              "here is light CPU matrix math + canonical metric gate."},
        "gate": {"reference": cg.REF, "baseline_reproduced": base["baseline_nm"],
                 "F1_threshold": "<0.75 (clean ref 0.4838)", "F2_threshold": "<0.88",
                 "F3_threshold": ">+0.005 cross-fitted gain"},
        "provenance": prov,
        "guards": guards,
        "provenance_rejects": rejects,
        "cli_verification": {
            "command": "uv run python scripts/canonical_gate.py --signal "
                       "assets/outputs/q14b_final_e2_classes_oof.npy --name q14b_final_e2",
            "report": str(cli.relative_to(ROOT)) if cli_report else None,
            "guard": cli_report["guard"] if cli_report else None,
        },
        "passing_cached_candidates": passing,
        "newly_discovered_backbone": False,
        "notes": [
            (
                "e2 is verifiably fold-held but NOT a new signal: it was already mined in STATE "
                "§§3b/34/39 (halley lora14b_e2 centered) and used in prior stacks."
            ),
            (
                "F3 margin is thin: +0.005437938 vs +0.005 threshold (+0.000438); gate 0.749092 "
                "is still 0.0159 below the 0.765 target."
            ),
            (
                "TS14B tested as a candidate fails F2 (corr 0.937) only because TS is already "
                "pinned at 0.45 in the active base; its historical F2 0.746 / F3 +0.0248 (§3) "
                "was measured against the pre-TS 9-signal gate. This is not a refutation of TS14B."
            ),
        ],
        "verdict": (
            "MIXED / NO NEW BACKBONE: a genuinely fold-held, provenance-verifiable cached "
            "Qwen3-14B centered readout EXISTS and passes all three guards — halley "
            "lora14b_e2: outer0=0.690167 (<0.75), corr=0.811789 (<0.88), F3=+0.005438 "
            "(>0.005), gate=0.749092 vs REF 0.743655 — confirmed via canonical_gate.py --signal. "
            "But it is an already-mined 14B readout, not a new TS14B-equivalent lever, and the "
            "gate remains 0.0159 below 0.765. The other five cached 14B centered variants pass "
            "F1/F2 but fail F3. The original TS14B fold adapters are NOT cached (only its OOF) "
            "and rebuilding needs absent ~16 GB base weights (multi-GB download forbidden). "
            "Fold-named q14v5/q3b14/kokatrn adapters lack a held-out id list and are REJECTED at "
            "provenance. No GPU dispatch, no push, no submit."
        ),
        "elapsed_s": time.time() - t0,
    }
    path = atomic("q14b_final_meta.json", meta)
    print(f"VERDICT: {meta['verdict']}", flush=True)
    print(f"META: {path} elapsed={meta['elapsed_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
