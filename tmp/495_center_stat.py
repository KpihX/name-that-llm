#!/usr/bin/env python3
"""Pre-declared centering-statistic sweep for the famspec head.

exp383/494 subtract the group MEAN from unlabeled PB-115 features. This tests
MEDIAN centering (robust to outlier rows) and NO centering as controls, with
the identical 5-family famspec head, fold-held. Pre-declared only; canonical
guard + FAM+GLM combination.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/495_center_stat.py  # doctest: +SKIP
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
STATS = ("mean", "median", "none")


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
    """Build and gate the centering-statistic variants.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m307 = load_mod("m307_495", "307_pb115_alt_heads_oof.py")
    m257 = load_mod("m257_495", "257_pb115_inferred_groups.py")
    ctx = cg.context()
    base = cg.baseline(ctx)
    X = np.asarray(m307._load_pb115_module().load_features(), dtype=float)
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    groups = m257.infer_groups(texts, 100)
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    report: dict[str, Any] = {}
    for stat in STATS:
        Xc = X.copy()
        if stat != "none":
            for g in groups:
                if len(g) >= 2:
                    Xc[g] -= np.median(X[g], axis=0) if stat == "median" else X[g].mean(0)
        oof, _ = m307.build_head_oof("famspec", Xc, ctx["y"], ctx["folds"])
        assert np.isfinite(oof).all()
        np.save(OUT / f"495_famspec_{stat}_oof.npy", oof)
        g = cg.guarded_accept(oof, f"fam_{stat}", ctx, base)
        trial = dict(base["signals"])
        trial["FAM"] = cg.normz(oof)
        trial["GLM"] = glm
        gate, _ = cg.gate_nm(trial, ctx)
        report[stat] = {"guard": g, "glm_gate": float(gate)}
        print(f"{stat:6s} outer0={g['outer0']:.4f} corr={g['corr']:.4f} "
              f"F3={g['gain']:+.6f} pass={g['all_guards_pass']} "
              f"+GLM gate={gate:.6f}", flush=True)
    p = OUT / "center_stat_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
