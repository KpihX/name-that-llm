#!/usr/bin/env python3
"""Pre-declared nearest-class-prototype readout on centered PB-115 features.

All prior alt heads on centered PB-115 were discriminative (LR/LDA/HGB/RBF/SVC).
A generative nearest-prototype head (per-class mean of centered features,
negative squared distance as logits) is structurally different and may be
orthogonal to FAM/GLM. Fold-held, full blocking guard + FAM+GLM combo.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/515_prototype_head.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
SCALES = (0.5, 1.0, 2.0)


def load_mod(alias: str, filename: str) -> Any:
    """Import a numbered tmp experiment module.

    Args:
        alias: import alias.
        filename: file under ``tmp/``.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('m307', '307_pb115_alt_heads_oof.py')  # doctest: +SKIP
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    """Build fold-held prototype OOFs and gate them.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m307 = load_mod("m307_515", "307_pb115_alt_heads_oof.py")
    m257 = load_mod("m257_515", "257_pb115_inferred_groups.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    X = np.asarray(m307._load_pb115_module().load_features(), dtype=float)
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    groups = m257.infer_groups(texts, 100)
    Xc = X.copy()
    for g in groups:
        if len(g) >= 2:
            Xc[g] -= Xc[g].mean(0, keepdims=True)
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    y, folds = ctx["y"], ctx["folds"]
    report: dict[str, Any] = {}
    for scale in SCALES:
        logp = np.zeros((ctx["N"], cg.K), dtype=float)
        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]
            proto = np.stack([Xc[tr][y[tr] == c].mean(0) for c in range(cg.K)])
            d2 = ((Xc[te][:, None, :] - proto[None, :, :]) ** 2).sum(2)
            ll = -scale * d2
            m = ll.max(1, keepdims=True)
            logp[te] = ll - m - np.log(np.exp(ll - m).sum(1, keepdims=True))
        g = cg.guarded_accept(logp, f"proto{scale}", ctx, base)
        trial = dict(base["signals"])
        trial["FAM"], trial["GLM"], trial["P"] = fam, glm, cg.normz(logp)
        combo, _ = cg.gate_nm(trial, ctx)
        report[f"s{scale}"] = {"guard": g, "combo": float(combo)}
        print(f"scale={scale} outer0={g['outer0']:.4f} corr={g['corr']:.4f} "
              f"gate={g['gate']:.6f} gain={g['gain']:+.6f} F3={g['F3']} "
              f"FAMGLM+P={combo:.6f}", flush=True)
    p = OUT / "prototype_head_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
