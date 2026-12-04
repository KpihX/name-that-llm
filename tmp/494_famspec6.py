#!/usr/bin/env python3
"""Pre-declared 6-family famspec head on group-centered PB-115 features.

exp383's famspec uses 5 families (claude/gemini/glm/gpt/other), merging kimi
and qwen into `other`. This tests the natural 6-family split (kimi and qwen
separate) with the SAME centered-feature recipe, fold-held, then gates it and
combines with GLM. Small head, deployable if it wins.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/494_famspec6.py  # doctest: +SKIP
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
FAMS6 = ("claude", "gemini", "glm", "gpt", "kimi", "qwen")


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
    """Build and gate the 6-family centered famspec OOF.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m307 = load_mod("m307_494", "307_pb115_alt_heads_oof.py")
    m257 = load_mod("m257_494", "257_pb115_inferred_groups.py")

    def six_families() -> dict[str, list[int]]:
        out = {f: [] for f in FAMS6}
        for i, name in enumerate(cg.CLASSES):
            fam = next((f for f in FAMS6 if name.startswith(f)), "other")
            if fam in out:
                out[fam].append(i)
        assert all(out.values()), out
        return out

    m307._family_groups = six_families
    ctx = cg.context()
    base = cg.baseline(ctx)
    X = np.asarray(m307._load_pb115_module().load_features(), dtype=float)
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    groups = m257.infer_groups(texts, 100)
    Xc = X.copy()
    for g in groups:
        if len(g) >= 2:
            Xc[g] -= Xc[g].mean(0, keepdims=True)
    oof, _ = m307.build_head_oof("famspec", Xc, ctx["y"], ctx["folds"])
    assert np.isfinite(oof).all() and oof.shape == (ctx["N"], cg.K)
    np.save(OUT / "494_famspec6_center_k100_oof.npy", oof)
    g = cg.guarded_accept(oof, "famspec6", ctx, base)
    print("famspec6", f"outer0={g['outer0']:.4f}", f"corr={g['corr']:.4f}",
          f"gate={g['gate']:.6f}", f"gain={g['gain']:+.6f}",
          f"pass={g['all_guards_pass']}", flush=True)
    glm = cg.normz(np.load(OUT / "glm_marginal_0.50_oof.npy"))
    trial = dict(base["signals"])
    trial["FAM6"] = cg.normz(oof)
    trial["GLM"] = glm
    gate, _ = cg.gate_nm(trial, ctx)
    print(f"famspec6+GLM crossfit gate={gate:.6f} gain={gate - cg.REF:+.6f}", flush=True)
    fam5 = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    trial5 = dict(base["signals"])
    trial5["FAM"] = fam5
    trial5["FAM6"] = cg.normz(oof)
    trial5["GLM"] = glm
    gate5, _ = cg.gate_nm(trial5, ctx)
    print(f"FAM5+FAM6+GLM crossfit gate={gate5:.6f} gain={gate5 - cg.REF:+.6f}", flush=True)
    report = {"famspec6_guard": g, "fam6_glm_gate": float(gate), "fam5_fam6_glm_gate": float(gate5)}
    p = OUT / "famspec6_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)


if __name__ == "__main__":
    main()
