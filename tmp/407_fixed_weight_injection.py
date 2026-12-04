#!/usr/bin/env python3
"""Fixed-weight injection of guard-passing signals into the frozen base stack.

Every prior combo used cross-fitted Nelder-Mead weights fitted on 4 folds; this
test injects the new signal at a PRE-DECLARED fixed weight into the frozen
BASE_REFERENCE_WEIGHTS stack (no fitting at all), so no weight can overfit the
evaluation fold. Three signals x four fixed weights, strict five-block +
prompt-disjoint outer1-4 protocol.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('f', 'tmp/407_fixed_weight_injection.py')  # doctest: +SKIP
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import canonical_gate as cg  # noqa: E402

OUT = ROOT / "assets" / "outputs"
REF = 0.7436545527933395
BAR = 0.765
WEIGHTS = (0.05, 0.10, 0.20, 0.30)
SIGNALS = {
    "famspec_center_k100": "famspec_center_k100_oof.npy",
    "fullpool_train": "fullpool_train_oof.npy",
    "pb115_mlp": "pb115_mlp_oof.npy",
}
BLOCKS = {
    "canonical": list(range(16)),
    "fresh8000": list(range(8000, 8016)),
    "fresh16000": list(range(16000, 16016)),
    "fresh24000": list(range(24000, 24016)),
    "fresh32000": list(range(32000, 32016)),
}
OUTER_FOLDS = ("outer1", "outer2", "outer3", "outer4")


def load_mod(alias: str, filename: str):
    """Import a numbered tmp experiment module.

    Args:
        alias: stable alias.
        filename: file name under tmp/.

    Returns:
        Imported module.

    Examples::

        >>> m = load_mod('m321', '321_k3_decoder_sweep.py')  # doctest: +SKIP
        >>> callable(m.sample_k)  # doctest: +SKIP
        True
    """
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tmp" / filename)
    if spec is None or spec.loader is None:
        raise ImportError(filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    """Score fixed-weight injections and persist the atomic report.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    t0 = time.time()
    m321 = load_mod("m321_407", "321_k3_decoder_sweep.py")
    ctx = cg.context()
    ref = float(cg.baseline(ctx)["baseline_nm"])
    if abs(ref - REF) >= 1e-9:
        raise RuntimeError(f"REF drift {ref}")
    base = cg.baseline(ctx)["base_reference"]
    y = ctx["y"]
    z = {k: cg.normz(np.load(OUT / fn)) for k, fn in SIGNALS.items()}
    report: dict[str, Any] = {
        "ref": REF,
        "ref_reproduced": ref,
        "bar": BAR,
        "weights": list(WEIGHTS),
        "variants": {},
    }
    for name, sig in z.items():
        for w in WEIGHTS:
            preds = (base + w * sig).argmax(1)
            entry: dict[str, Any] = {"blocks": {}, "outer": {}}
            for b, seeds in BLOCKS.items():
                gs = [g for f in range(5) for g in m321.k_groups(np.where(ctx["folds"] == f)[0], ctx, 2)]
                accs = []
                for sd in seeds:
                    s = m321.sample_k(gs, sd, 2)
                    accs.append(balanced_accuracy_score(y[s], preds[s]))
                entry["blocks"][b] = float(np.mean(accs))
            for name_f in OUTER_FOLDS:
                rows = np.where(ctx["folds"] == int(name_f[-1]))[0]
                gs = m321.k_groups(rows, ctx, 2)
                accs = []
                for sd in range(8000, 8016):
                    s = m321.sample_k(gs, sd, 2)
                    accs.append(balanced_accuracy_score(y[s], preds[s]))
                entry["outer"][name_f] = float(np.mean(accs))
            n_in = int(sum(v >= BAR for v in entry["blocks"].values()))
            n_out = int(sum(v >= BAR for v in entry["outer"].values()))
            entry.update({"blocks_ge": n_in, "folds_ge": n_out, "stable": bool(n_in >= 4 and n_out >= 3)})
            report["variants"][f"{name}_w{w}"] = entry
            print(
                f"{name:20s} w={w:<5} canon={entry['blocks']['canonical']:.6f} "
                f"fresh8k={entry['blocks']['fresh8000']:.6f} "
                f"outer={np.mean(list(entry['outer'].values())):.6f} ({n_out}/4) stable={entry['stable']}",
                flush=True,
            )
    report["winners"] = [k for k, v in report["variants"].items() if v["stable"]]
    report["elapsed_s"] = round(time.time() - t0, 1)
    dest = OUT / "fixed_weight_injection_meta.json"
    t = dest.with_suffix(".json.tmp")
    t.write_text(json.dumps(report, indent=2) + "\n")
    t.replace(dest)
    print(f"WINNERS={report['winners']} -> {dest}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
