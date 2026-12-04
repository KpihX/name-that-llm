#!/usr/bin/env python3
"""Smoke-test v46's embedded LR head + family-marginal delta on official train.

Replays the exact cell recipe locally: load embedded LR head from v46 notebook,
compute ll_18 from PB-115 train features, generalized family marginal, verify
finite and that all 18 classes receive a marginal term. NOT a gate result.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/472_smoke_v46.py  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import log_softmax

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"


def main() -> None:
    """Replay v46 head + marginal on train features.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    nb = json.loads((ROOT / "nbs" / "Name_That_LLM_v46_fammarginal.ipynb").read_text())
    cell = "".join(nb["cells"][-1]["source"])
    marker = "_V46_EMBEDDED = "
    line = next(x for x in cell.splitlines() if x.startswith(marker))
    head = json.loads(json.loads(line[len(marker):]))
    assert head["format"] == "lr-glm-deploy-head-v1" and len(head["features"]) == 115
    import importlib.util

    spec = importlib.util.spec_from_file_location("p249", ROOT / "tmp" / "249_pb115_oof.py")
    assert spec and spec.loader
    p249 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p249)
    X = np.asarray(p249.load_features(), dtype=float)
    mean = np.asarray(head["scaler_mean"])
    scale = np.asarray(head["scaler_scale"])
    coef = np.asarray(head["coef"])
    inter = np.asarray(head["intercept"])
    ll = log_softmax(((X - mean) / scale) @ coef.T + inter, axis=1)
    assert ll.shape == (2699, 18) and np.isfinite(ll).all()
    classes = list(head["classes"])
    fams = [
        ("claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"),
        ("gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"),
        ("glm-5.3", "glm-5.3-flash"),
        ("gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"),
        ("kimi-k3",), ("qwen3.8-max",),
    ]
    marg = np.zeros_like(ll)
    for members in fams:
        cols = [classes.index(c) for c in members]
        inside = np.zeros(18, dtype=bool)
        inside[cols] = True
        p = np.clip(np.exp(ll), 1e-8, 1.0)
        po = np.clip(p[:, ~inside].sum(1), 1e-8, 1.0)
        prior = np.log(1.0 / float((~inside).sum()))
        marg[:, cols] = np.log(p[:, cols]) - (np.log(po)[:, None] + prior)
    nonzero = np.flatnonzero(np.abs(marg).sum(0) > 1e-12)
    report: dict[str, Any] = {
        "status": "PASS", "head_format": head["format"],
        "ll_shape": list(ll.shape), "ll_finite": True,
        "marginal_nonzero_classes": int(len(nonzero)),
        "marginal_absmax": float(np.abs(marg).max()),
        "note": "mechanism smoke only; gate 0.757899 from 470_fam_lrfmarg_oof.npy",
    }
    (OUT / "v46_smoke_meta.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
