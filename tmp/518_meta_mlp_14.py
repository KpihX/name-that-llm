#!/usr/bin/env python3
"""Pre-declared cross-fitted meta MLP on the 14 deployable signals.

The canonical gate is a LINEAR weighted sum of z-scored signals. A small MLP
trained on the per-row signal vector (14 signals x 18 classes -> hidden -> 18)
could capture interactions a linear sum cannot. exp433 tested an MLP on PB-115
FEATURES (not signals); this tests an MLP on the SIGNAL VECTOR, fold-held with
k=2 BA objective, pre-declared architecture.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/518_meta_mlp_14.py  # doctest: +SKIP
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
from sklearn.neural_network import MLPRegressor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
HIDDEN = (32, 64)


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
    """Fit cross-fitted meta MLPs and gate them.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m321 = load_mod("m321_518", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    keys = sorted(base["signals"])
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    sigs = [base["signals"][k] for k in keys] + [fam, glm]
    S = np.concatenate(sigs, axis=1)  # (2699, 14*18)
    y, folds = ctx["y"], ctx["folds"]
    report: dict[str, Any] = {}
    for h in HIDDEN:
        Z = np.zeros((ctx["N"], cg.K), dtype=float)
        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]
            model = MLPRegressor(hidden_layer_sizes=(h,), max_iter=120, random_state=0,
                                 alpha=1.0, early_stopping=False)
            model.fit(S[tr], np.eye(cg.K)[y[tr]])
            Z[te] = model.predict(S[te])
        g = cg.guarded_accept(Z, f"meta{h}", ctx, base)
        groups = [g2 for f in range(5) for g2 in m321.k_groups(np.where(folds == f)[0], ctx, 2)]
        fresh = float(np.mean([balanced_accuracy_score(y[m321.sample_k(groups, s, 2)],
                                                        Z.argmax(1)[m321.sample_k(groups, s, 2)])
                               for s in range(8000, 8032)]))
        report[f"h{h}"] = {"guard": g, "fresh": fresh}
        print(f"hidden={h}: outer0={g['outer0']:.4f} corr={g['corr']:.4f} "
              f"gate={g['gate']:.6f} gain={g['gain']:+.6f} F3={g['F3']} fresh={fresh:.6f}", flush=True)
    p = OUT / "meta_mlp_14_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
