#!/usr/bin/env python3
"""Pre-declared family-marginal log-odds rule on PB-115 ll_18 for all 6 families.

The ONLY mechanism producing corr<0.4 with gain>+0.012 is the public GLM
marginal log-odds update (perturbs just glm-5.3/glm-5.3-flash). Generalizing it
to all six families (family vs non-family log-odds from ll_18, entropy-matched
blend) has never been tested. Label-free, deterministic; pre-declared alpha grid.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/464_family_marginal.py  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import log_softmax

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

ALPHAS = (0.30, 0.60)
FAMS = {
    "claude": ("claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"),
    "gemini": ("gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"),
    "glm": ("glm-5.3", "glm-5.3-flash"),
    "gpt": ("gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"),
    "kimi": ("kimi-k3",),
    "qwen": ("qwen3.8-max",),
}


def load_mod(name: str, alias: str) -> Any:
    """Load a numbered tmp helper module.

    Args:
        name: file name inside ``tmp/``.
        alias: import alias.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('311_glm_marginal_oof.py', 'p')  # doctest: +SKIP
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / name)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def atomic(obj: dict[str, Any]) -> None:
    """Persist the report atomically.

    Args:
        obj: result dict.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'})  # doctest: +SKIP
    """
    path = OUT / "family_marginal_meta.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def family_marginal(ll: np.ndarray, labels: list[str], fam_names: tuple[str, ...]) -> np.ndarray:
    """Family-vs-non-family log-odds update, zero outside the family.

    Args:
        ll: (N,18) log-probs.
        labels: canonical class names.
        fam_names: classes of one family.

    Returns:
        (N,18) marginal term (nonzero only on fam columns).

    Examples::

        >>> family_marginal(np.log(np.ones((2,3))/3), ['a','b','c'], ('a',)).shape
        (2, 3)
    """
    cols = [labels.index(c) for c in fam_names]
    inside = np.zeros(len(labels), dtype=bool)
    inside[cols] = True
    p18 = np.clip(np.exp(ll), 1e-8, 1.0)
    p_out = np.clip(p18[:, ~inside].sum(1), 1e-8, 1.0)
    out_prior = np.log(1.0 / float((~inside).sum()))
    res = np.zeros_like(ll)
    res[:, cols] = np.log(p18[:, cols]) - (np.log(p_out)[:, None] + out_prior)
    return res


def main() -> None:
    """Gate family-marginal variants.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    m311 = load_mod("311_glm_marginal_oof.py", "p311")
    ctx = cg.context()
    base = cg.baseline(ctx)
    if abs(float(base["baseline_nm"]) - cg.REF) >= 1e-9:
        raise RuntimeError("REF drift")
    ll = np.load(OUT / "pb115_oof_logits.npy").astype(float)
    labels = list(cg.CLASSES)
    z = cg.base_z(ctx)
    zl = log_softmax(sum(float(w) * z[k] for k, w in cg.BASE_REFERENCE_WEIGHTS.items()), axis=1)
    marg_all = np.zeros_like(ll)
    for members in FAMS.values():
        marg_all += family_marginal(ll, labels, members)
    glm_marg = m311.marginal_logodds(ll, labels)
    report: dict[str, Any] = {"ref": cg.REF, "cells": {}}
    for alpha in ALPHAS:
        for mode, marg in (("family_only", marg_all - glm_marg), ("family_plus_glm", marg_all)):
            name = f"fmarg_{mode}_a{str(alpha).replace('.', '')}"
            delta = np.zeros_like(ll)
            for f in range(5):
                te = np.where(ctx["folds"] == f)[0]
                d, _ = m311.compute_hybrid_delta(
                    zl[te], ll[te], labels, m311.W, m311.ENTROPY_REF,
                    hybrid_alpha=alpha, marg_w=m311.MARG_W, marg_href=m311.MARG_HREF,
                    ll_m3_override=marg[te],
                )
                delta[te] = d
            path = OUT / f"464_{name}_oof.npy"
            tmp = path.with_suffix(".npy.tmp")
            with tmp.open("wb") as fh:
                np.save(fh, delta)
            tmp.replace(path)
            g = cg.guarded_accept(delta, name, ctx, base)
            report["cells"][name] = g
            print(name, "corr", round(g["corr"], 4), "gain", round(g["gain"], 6), "pass", g["all_guards_pass"], flush=True)
    report["passing"] = [k for k, v in report["cells"].items() if v["all_guards_pass"]]
    atomic(report)
    print("PASSING", report["passing"])


if __name__ == "__main__":
    main()
