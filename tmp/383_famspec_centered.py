#!/usr/bin/env python3
"""Pre-declared famspec head on label-free prompt-CENTERED PB-115 features.

`famspec` (STATE §45) is the most orthogonal guard-passing signal of the
campaign (F1 0.122, corr 0.101, F3 +0.0156). The project's center trick
(subtract a prompt-group mean from unlabeled features) strengthened LoRA
readouts elsewhere. This script applies the same label-free transform to the
115 PB-115 features using text-inferred groups (no prompt_id, no labels in the
centering statistic), then refits the VERBATIM famspec head of tmp/307 strictly
inside each prompt-disjoint utkarsh fold and re-runs the canonical guard.

No tuning, no test data, light local CPU only.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('fc', 'tmp/383_famspec_centered.py')  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
KS = (100, 150, 180)


def load_mod(alias: str, filename: str):
    """Import a numbered tmp experiment module.

    Args:
        alias: stable alias.
        filename: file name under tmp/.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('m307', '307_pb115_alt_heads_oof.py')  # doctest: +SKIP
        >>> callable(m.build_head_oof)  # doctest: +SKIP
        True
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    if spec is None or spec.loader is None:
        raise ImportError(filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    """Build centered-feature famspec OOFs at each k and gate them.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    m307 = load_mod("m307_383", "307_pb115_alt_heads_oof.py")
    m257 = load_mod("m257_383", "257_pb115_inferred_groups.py")
    ctx = cg.context()
    X = m307._load_pb115_module().load_features()
    y = ctx["y"]
    folds = ctx["folds"]
    texts = ctx["train"]["text"].fillna("").astype(str).tolist()
    report: dict[str, Any] = {
        "base_famspec": cg.guarded_accept(np.load(OUT / "famspec_oof.npy"), "famspec"),
        "variants": {},
    }
    for k in KS:
        groups = m257.infer_groups(texts, k)
        Xc = X.copy()
        for g in groups:
            if len(g) >= 2:
                Xc[g] -= Xc[g].mean(0, keepdims=True)
        oof, per_fold = m307.build_head_oof("famspec", Xc, y, folds)
        guard = cg.guarded_accept(oof, f"famspec_center_k{k}")
        p = OUT / f"famspec_center_k{k}_oof.npy"
        t = p.with_suffix(".npy.tmp")
        with t.open("wb") as fh:
            np.save(fh, oof)
        t.replace(p)
        report["variants"][f"k{k}"] = {
            "guard": guard,
            "per_fold_argmax": per_fold,
            "path": str(p),
        }
        print(
            f"k={k:3d} outer0={guard['outer0']:.6f} corr={guard['corr']:.6f} "
            f"gain={guard['gain']:+.6f} pass={guard['all_guards_pass']}",
            flush=True,
        )
    dest = OUT / "famspec_centered_meta.json"
    t = dest.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(dest)
    print(f"DONE -> {dest}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
