#!/usr/bin/env python3
"""Full canonical gate for the top first-pass OOF audit candidates.

exp563 screened all (2699,18) OOF artifacts and shortlisted 94 clean positive
additive signals. This fully evaluates the top ones: guarded_accept F1/F2/F3,
gate_nm combo with FAM+GLM and with v49's bias-folded GLM, and the fixed-weight
deployment k=2 BA. A candidate is a deployable v50 only if guards PASS, the
fixed-weight deployment BA improves, and stability is non-empty.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/564_top_oof_gate.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
TOPS = [
    "kokatrn_centered_pref_oof.npy",
    "pool14b_oof_logits.npy",
    "lora14b_e2_centered_group_oof.npy",
    "lora14b_e2_centered_loo_oof.npy",
    "yuna_q8native_cal_oof.npy",
    "425_cMB_k150_oof.npy",
    "491_triple_full_oof.npy",
    "425_cTSVM_k150_oof.npy",
    "q14b_final_e2_classes_oof.npy",
    "wemm4_center_oof.npy",
]


def load_mod(alias: str, filename: str) -> Any:
    """Import a numbered tmp experiment module.

    Args:
        alias: import alias.
        filename: file under ``tmp/``.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('m321', '321_k3_decoder_sweep.py')  # doctest: +SKIP
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    """Fully gate the shortlisted OOF candidates.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_564", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    bctx = cg.baseline(ctx)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    glmb = cg.normz(np.load(OUT / "glm_folded_bias_oof.npy"))
    y, folds = ctx["y"], ctx["folds"]
    groups = [gg for f in range(5) for gg in m321.k_groups(np.where(folds == f)[0], ctx, 2)]
    rows = [m321.sample_k(groups, s, 2) for s in range(8000, 8064)]
    zsum = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * bctx["signals"][k]
               for k in sorted(bctx["signals"]))
    report: dict[str, Any] = {}
    for fn in TOPS:
        p = OUT / fn
        if not p.exists():
            continue
        sig = cg.normz(np.asarray(np.load(p), dtype=np.float64))
        g = cg.guarded_accept(sig, fn, ctx, bctx)
        t = dict(bctx["signals"])
        t["FAM"], t["GLM"], t["S"] = fam, glm, sig
        gate48, _ = cg.gate_nm(t, ctx)
        t["GLM"] = glmb
        gate49, _ = cg.gate_nm(t, ctx)
        V = zsum + 0.02671 * fam + 0.07963 * glmb + 0.10 * sig
        pv = V.argmax(1)
        deploy = float(np.mean([balanced_accuracy_score(y[rr], pv[rr]) for rr in rows]))
        row = {
            "F1": bool(g["F1"]), "F2": bool(g["F2"]), "F3": bool(g["F3"]),
            "guards": bool(g["all_guards_pass"]), "gain": float(g["gain"]),
            "gate_with_v48": float(gate48), "gate_with_v49": float(gate49),
            "deploy_k2": deploy,
        }
        report[fn] = row
        print(f"{fn:44s} guards={row['guards']} F3={row['gain']:+.5f} "
              f"gate48={gate48:.6f} gate49={gate49:.6f} deploy={deploy:.6f}",
              flush=True)
    p = OUT / "top_oof_gate_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
