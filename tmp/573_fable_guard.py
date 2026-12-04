#!/usr/bin/env python3
"""Test the public 0.721 kernel's `fable_return` guard on local deployable logits.

The unexamined `zayd88903/0-721-name-that-llm` kernel keeps claude-fable-5 when
likelihood raises its lead over the GLM siblings by >=0.30 logit and the final
lead is >=0.25. Its sibling-residual mechanism was already falsified locally,
but this specific protected-Fable decision rule was never tested by name.

BASE = v49 deployable mix; POST = BASE + corrected centered7 ENS (w=0.10).
Pre-declared thresholds from the public kernel: 0.30 lead gain, 0.25 final lead.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/573_fable_guard.py  # doctest: +SKIP
    base... guarded... changed=N
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
sys.path.insert(0, str(ROOT / "scripts"))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings("ignore")
GAIN, FINAL = 0.30, 0.25


def main() -> None:
    """Score the Fable-protection guard under k=2 sampling.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    spec = importlib.util.spec_from_file_location("m321", ROOT / "tmp/321_k3_decoder_sweep.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    ctx = cg.context()
    b = cg.baseline(ctx)
    z = sum(float(cg.BASE_REFERENCE_WEIGHTS.get(k, 0.05)) * b["signals"][k]
            for k in sorted(b["signals"]))
    fam = cg.normz(np.load(OUT / "famspec_center_k100_oof.npy"))
    glmb = cg.normz(np.load(OUT / "glm_folded_bias_oof.npy"))
    ens = np.load(OUT / "centered7_ensemble_cls_oof.npy")
    base = z + 0.02671 * fam + 0.07963 * glmb
    post = base + 0.10 * ens
    f = cg.CLASSES.index("claude-fable-5")
    glm = [cg.CLASSES.index(c) for c in ("glm-5.3", "glm-5.3-flash")]
    before = base[:, f] - base[:, glm].max(1)
    after = post[:, f] - post[:, glm].max(1)
    mask = (np.isin(base.argmax(1), glm) & (post.argmax(1) == f)
            & ((after - before) >= GAIN) & (after >= FINAL))
    pred = post.argmax(1).copy()
    pred[mask] = f
    groups = [gg for fold in range(5)
              for gg in m.k_groups(np.where(ctx["folds"] == fold)[0], ctx, 2)]
    rows = [m.sample_k(groups, s, 2) for s in range(20000, 20100)]
    plain = float(np.mean([balanced_accuracy_score(ctx["y"][r], post.argmax(1)[r])
                           for r in rows]))
    guarded = float(np.mean([balanced_accuracy_score(ctx["y"][r], pred[r]) for r in rows]))
    report = {"gain": GAIN, "final": FINAL, "changed": int(mask.sum()),
              "post_k2": plain, "guarded_k2": guarded, "delta": guarded - plain}
    p = OUT / "fable_guard_meta.json"
    t = p.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(p)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
