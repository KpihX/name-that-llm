#!/usr/bin/env python3
"""Pre-declared raw hgb_l31 (not the centered 432 variant) in FAM+GLM combo.

exp307's `hgb_l31` head scored gate 0.758888 (F3 +0.015233) on raw PB-115,
distinct from the centered `432_hgb_l31_ck150` used in the combo search. This
tests `hgb_l31_oof.npy` as an addition to the FAM+GLM pair.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/514_hgb_raw_combo.py  # doctest: +SKIP
"""

from __future__ import annotations

import sys
import warnings

import numpy as np

ROOT = __import__('pathlib').Path(__file__).resolve().parents[1]
OUT = ROOT / 'assets' / 'outputs'
sys.path.insert(0, str(ROOT / 'scripts'))
import canonical_gate as cg  # noqa: E402

warnings.filterwarnings('ignore')


def main() -> None:
    """Gate raw HGB alone and in combos with FAM+GLM.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    ctx = cg.context()
    base = cg.baseline(ctx)
    fam = cg.normz(np.load(OUT / 'famspec_center_k100_oof.npy'))
    glm = cg.normz(np.load(OUT / 'glm_marginal_0.50_oof.npy'))
    hgb = cg.normz(np.load(OUT / 'hgb_l31_oof.npy'))
    g = cg.guarded_accept(hgb, 'hgb_l31_raw', ctx, base)
    print(f"hgb raw: outer0={g['outer0']:.4f} corr={g['corr']:.4f} "
          f"gate={g['gate']:.6f} gain={g['gain']:+.6f} pass={g['all_guards_pass']}", flush=True)
    combos = {
        'FAM+GLM': [fam, glm],
        'FAM+GLM+HGBraw': [fam, glm, hgb],
        'GLM+HGBraw': [glm, hgb],
        'FAM+HGBraw': [fam, hgb],
    }
    for name, sigs in combos.items():
        trial = dict(base['signals'])
        for i, s in enumerate(sigs):
            trial[f'X{i}'] = s
        gate, _ = cg.gate_nm(trial, ctx)
        print(f'{name:18s}: crossfit gate={gate:.6f} gain={gate - cg.REF:+.6f}', flush=True)


if __name__ == '__main__':
    main()
