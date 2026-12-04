#!/usr/bin/env python3
"""Synthetic smoke test of the v47 final cell's math and no-op fallbacks.

Executes the exact last code cell from nbs/Name_That_LLM_v47_famglm.ipynb with
stubbed globals and random arrays: checks id alignment, shapes, finiteness,
the bounded-change guard and that every failure mode preserves the prior
submission byte-for-byte. No Kaggle assets or real data are used.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/489_smoke_v47.py  # doctest: +SKIP
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "nbs" / "Name_That_LLM_v47_famglm.ipynb"
SCRATCH = Path("/tmp/opencode/v47_smoke")
CLASSES = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
           "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
           "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
           "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
           "kimi-k3", "qwen3.8-max"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_cell(cell: str, enabled: bool = True) -> dict[str, Any]:
    ns: dict[str, Any] = {
        "V1_ENABLED": enabled, "FAST_COMMIT": False,
        "V1_DIR": str(SCRATCH), "V1_OUT": str(SCRATCH),
        "FINAL_LOGITS": str(SCRATCH / "final-logits.npz"),
        "OUT": str(SCRATCH / "submission.parquet"),
        "__name__": "__smoke__",
    }
    exec(compile(cell, "v47_final_cell", "exec"), ns)  # noqa: S102 - controlled local cell
    return json.loads((SCRATCH / "v47_report.json").read_text())


def make_inputs(n: int, rng: np.random.Generator, delta_scale: float = 3.0,
                poison: str | None = None) -> dict[str, Any]:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    ids = np.asarray(["id%05d" % i for i in range(n)])
    labels = list(CLASSES)
    rng.shuffle(labels)
    logits = rng.normal(size=(n, 18)) * 2.0
    np.savez(SCRATCH / "final-logits.npz", ids=ids, labels=np.asarray(labels), logits=logits)

    fam = np.clip(rng.normal(size=(n, 18)) * (delta_scale / 3.0), -delta_scale, delta_scale)
    glm = np.clip(rng.normal(size=(n, 18)) * (delta_scale / 3.0), -delta_scale, delta_scale)
    if poison == "fam":
        fam[3, 4] = np.nan
    if poison == "glm":
        glm[5, 6] = np.inf
    # Save with SHUFFLED id order: the cell must align by id, not by row order.
    perm = rng.permutation(n)
    np.save(SCRATCH / "fam_delta_ids.npy", ids[perm])
    np.save(SCRATCH / "fam_delta.npy", fam[perm])
    perm2 = rng.permutation(n)
    np.save(SCRATCH / "glm_delta_ids.npy", ids[perm2])
    np.save(SCRATCH / "glm_delta.npy", glm[perm2])

    cur = np.asarray(CLASSES)[logits[:, [CLASSES.index(c) for c in labels]].argmax(axis=1)]
    pd.DataFrame({"id": ids, "model": cur}).to_parquet(SCRATCH / "submission.parquet", index=False)
    return {"ids": ids, "labels": labels, "logits": logits, "fam": fam, "glm": glm, "cur": cur}


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    nb = json.loads(NB.read_text(encoding="utf-8"))
    cell = "".join(nb["cells"][-1]["source"])
    assert "def _v47_apply()" in cell and "_V47_W_FAM = 0.02671" in cell
    rng = np.random.default_rng(4700)
    n = 240
    results: dict[str, Any] = {"status": "PASS", "n": n}

    data = make_inputs(n, rng)
    before = sha(SCRATCH / "submission.parquet")
    rep = run_cell(cell)
    assert rep["status"] == "applied", rep
    assert rep["n"] == n and rep["mapped_fam"] == n and rep["mapped_glm"] == n
    assert 0 <= rep["changed"] <= int(0.30 * n), rep
    out = pd.read_parquet(SCRATCH / "submission.parquet")
    assert list(out.id.astype(str)) == list(data["ids"])
    assert set(out.model) <= set(CLASSES)
    base = data["logits"][:, [CLASSES.index(c) for c in data["labels"]]]
    expected = np.asarray(CLASSES)[
        (base + 0.02671 * data["fam"] + 0.07963 * data["glm"]).argmax(axis=1)
    ]
    assert np.array_equal(out.model.to_numpy(), expected), "combined-math mismatch"
    results["applied"] = {"changed": rep["changed"], "changed_vs_prior": rep["changed_vs_prior"],
                          "math_match": True, "ids_preserved": True}

    # Guard trip: huge deltas -> >30% changes -> no write.
    make_inputs(n, rng, delta_scale=400.0)
    before_guard = sha(SCRATCH / "submission.parquet")
    rep = run_cell(cell)
    assert rep["status"] == "error_sanity" and rep["changed"] > rep["limit"], rep
    assert sha(SCRATCH / "submission.parquet") == before_guard, "guard path modified submission"
    results["guard_trip"] = {"status": rep["status"], "changed": rep["changed"],
                             "limit": rep["limit"], "submission_unchanged": True}

    # Non-finite delta -> skipped, no write.
    make_inputs(n, rng, poison="fam")
    before_poison = sha(SCRATCH / "submission.parquet")
    rep = run_cell(cell)
    assert rep["status"] == "skipped" and "non-finite" in rep["reason"], rep
    assert sha(SCRATCH / "submission.parquet") == before_poison
    results["non_finite"] = {"status": rep["status"], "submission_unchanged": True}

    # Disabled runtime -> skipped, no write.
    make_inputs(n, rng)
    before_disabled = sha(SCRATCH / "submission.parquet")
    rep = run_cell(cell, enabled=False)
    assert rep["status"] == "skipped" and "FAST_COMMIT" in rep["reason"], rep
    assert sha(SCRATCH / "submission.parquet") == before_disabled
    results["disabled"] = {"status": rep["status"], "submission_unchanged": True}

    out_meta = ROOT / "assets" / "outputs" / "v47_smoke_meta.json"
    out_meta.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
