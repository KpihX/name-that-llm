#!/usr/bin/env python3
"""Synthetic smoke test of the v49 final cell: math, ids, fallbacks, guard."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
           "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
           "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
           "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
           "kimi-k3", "qwen3.8-max"]
N = 300


def cell_namespace(td: Path, enabled: bool = True, frac: float = 0.30) -> dict:
    nb = json.loads((ROOT / "nbs" / "Name_That_LLM_v49_biasglm.ipynb").read_text())
    src = "".join(nb["cells"][-1]["source"])
    src = src.replace("\n_v49_apply()\n", "\n")  # do not auto-run on import
    ns: dict = {"V1_DIR": str(td / "v1"), "V1_OUT": str(td / "out"),
                "FINAL_LOGITS": str(td / "final.npz"), "OUT": str(td / "sub.parquet"),
                "V1_ENABLED": enabled, "FAST_COMMIT": False}
    exec(compile(src, "v49_cell", "exec"), ns)  # noqa: S102 - test harness
    ns["_V49_MAX_CHANGED_FRAC"] = frac
    return ns


def setup(td: Path, base: np.ndarray, fam: np.ndarray, glm: np.ndarray) -> None:
    v1 = td / "v1"
    v1.mkdir(exist_ok=True)
    (td / "out").mkdir(exist_ok=True)
    ids = np.array([f"id{i:04d}" for i in range(N)])
    np.savez(td / "final.npz", ids=ids, labels=np.array(CLASSES), logits=base)
    for tag, mat in (("fam", fam), ("glm", glm)):
        np.save(v1 / f"{tag}_delta_ids.npy", ids)
        np.save(v1 / f"{tag}_delta.npy", mat)
    base_pred = np.asarray(CLASSES)[base.argmax(1)]
    pd.DataFrame({"id": ids, "model": base_pred}).to_parquet(td / "sub.parquet", index=False)


def report(td: Path) -> dict:
    return json.loads((td / "out" / "v49_report.json").read_text())


def main() -> None:
    rng = np.random.default_rng(42)
    base = rng.normal(0, 0.4, (N, 18))
    base[np.arange(N), rng.integers(0, 18, N)] += 1.2
    fam = rng.normal(0, 0.6, (N, 18))
    glm = rng.normal(0, 0.3, (N, 18))

    # --- 1. happy path: runtime bias, exact match, ids preserved ----------
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        setup(td, base, fam, glm)
        ns = cell_namespace(td)
        ns["_v49_apply"]()
        rep = report(td)
        assert rep["status"] == "applied", rep
        assert rep["bias_source"] == "runtime_predicted_marginal", rep
        V = base + 0.02671 * ns["_v49_normz"](fam) + 0.07963 * ns["_v49_normz"](glm)
        pc = np.bincount(V.argmax(1), minlength=18).astype(float) / N
        b = -np.log(np.clip(pc, 1e-4, 1.0)) / 2.0
        b -= b.mean()
        expected = np.asarray(CLASSES)[(V + b[None, :]).argmax(1)]
        out = pd.read_parquet(td / "sub.parquet")
        assert list(out.id.astype(str)) == [f"id{i:04d}" for i in range(N)]
        assert np.array_equal(out.model.to_numpy(), expected), "bias math mismatch"
        assert np.allclose(rep["bias"], b), "reported bias mismatch"
        assert np.isfinite(V + b[None, :]).all()
        print("1 happy path: OK  changed=", rep["changed"],
              " changed_vs_prior=", rep["changed_vs_prior"])

    # --- 2. degenerate marginal -> embedded fixed fallback ----------------
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        degenerate = np.tile(np.eye(18)[0] * 3.0, (N, 1))
        setup(td, degenerate, fam, glm)
        ns = cell_namespace(td)
        ns["_v49_apply"]()
        rep = report(td)
        assert rep["status"] == "applied", rep
        assert rep["bias_source"].startswith("embedded_fixed_train"), rep
        assert np.allclose(rep["bias"], ns["_V49_FIXED_BIAS"])
        print("2 embedded fallback: OK  reason=", rep["bias_source"][:70])

    # --- 3. disabled pipeline -> no-op ------------------------------------
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        setup(td, base, fam, glm)
        before = pd.read_parquet(td / "sub.parquet")
        ns = cell_namespace(td, enabled=False)
        ns["_v49_apply"]()
        after = pd.read_parquet(td / "sub.parquet")
        assert report(td)["status"] == "skipped"
        assert before.equals(after)
        print("3 no-op when disabled: OK")

    # --- 4. bounded-change guard -> no-op ---------------------------------
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        setup(td, base, fam, glm)
        before = pd.read_parquet(td / "sub.parquet")
        ns = cell_namespace(td, frac=0.0)
        ns["_v49_apply"]()
        after = pd.read_parquet(td / "sub.parquet")
        assert report(td)["status"] == "error_sanity", report(td)
        assert before.equals(after)
        print("4 bounded-change guard: OK")

    # --- 5. non-finite delta -> no-op -------------------------------------
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        bad_fam = fam.copy()
        bad_fam[0, 0] = np.nan
        setup(td, base, bad_fam, glm)
        before = pd.read_parquet(td / "sub.parquet")
        ns = cell_namespace(td)
        ns["_v49_apply"]()
        after = pd.read_parquet(td / "sub.parquet")
        assert report(td)["status"] == "skipped", report(td)
        assert before.equals(after)
        print("5 non-finite fallback: OK")

    print("ALL V49 SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
