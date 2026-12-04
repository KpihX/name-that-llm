#!/usr/bin/env python3
"""Stdlib-only smoke check for the v48 deployment-fidelity z-score fix.

Extracts the REAL _v48_normz function from the final code cell of
nbs/Name_That_LLM_v48_zscoredelta.ipynb and checks, on synthetic arrays:
  1. row-wise (mean 0, std 1) standardisation is finite and exact;
  2. all-zero rows (unmapped ids) stay exactly zero;
  3. base + W_FAM*z_fam + W_GLM*z_glm reproduces the validated z-space mix
     bit-for-bit, while applying the same weights to RAW deltas does not;
  4. id alignment preserves submission ids/order;
  5. the bounded-change guard is a true no-op on failure/error.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "nbs" / "Name_That_LLM_v48_zscoredelta.ipynb"
W_FAM, W_GLM = 0.02671, 0.07963

# 1. Pull the real function out of the notebook's final code cell.
nb = json.loads(NB.read_text(encoding="utf-8"))
source = "".join(nb["cells"][-1]["source"])
tree = ast.parse(source)
fn_node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_v48_normz")
ns: dict = {"np": np}
exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "v48_cell", "exec"), ns)
normz = ns["_v48_normz"]

rng = np.random.default_rng(523)
n, k = 400, 18

# Synthetic RAW deltas with deliberately different per-row scales, mimicking
# the v47 caveat (FAM raw std ~1.16, GLM raw std ~0.32).
fam_raw = rng.normal(0, 1.16, size=(n, k))
glm_raw = rng.normal(0, 0.32, size=(n, k))
fam_raw -= fam_raw.mean(axis=1, keepdims=True)
glm_raw -= glm_raw.mean(axis=1, keepdims=True)
# Two unmapped rows -> all-zero deltas.
fam_raw[3] = 0.0
glm_raw[7] = 0.0
base = rng.normal(0, 2.0, size=(n, k))
base -= base.mean(axis=1, keepdims=True)

# Reference z-space mix (independent computation, the validated recipe).
def ref_z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)

z_fam_ref, z_glm_ref = ref_z(fam_raw), ref_z(glm_raw)
expected = base + W_FAM * z_fam_ref + W_GLM * z_glm_ref

# 2-3. Real function, exact reproduction, finite, zero rows preserved.
z_fam, z_glm = normz(fam_raw), normz(glm_raw)
assert np.isfinite(z_fam).all() and np.isfinite(z_glm).all()
assert np.allclose(z_fam.mean(axis=1), 0, atol=1e-12)
nonzero = [i for i in range(n) if i != 7]
assert np.allclose(z_glm[nonzero].std(axis=1), 1, atol=1e-4)  # +1e-6 shrinks std ~1e-6; row 7 is all-zero
assert np.array_equal(z_fam[3], np.zeros(k)) and np.array_equal(z_glm[7], np.zeros(k))
got = base + W_FAM * z_fam + W_GLM * z_glm
assert np.array_equal(got, expected), "z-mix must be bit-identical to validated z-space mix"

# Same weights on RAW deltas is a DIFFERENT deployment (the v47 bug).
raw_mix = base + W_FAM * fam_raw + W_GLM * glm_raw
assert not np.array_equal(raw_mix, expected)
assert not np.allclose(raw_mix, expected, atol=1e-3)
print(f"z-mix exact match OK; raw-vs-z max abs diff = {np.abs(raw_mix - expected).max():.4f}")

# 4. id alignment preserves submission ids/order; unmapped rows stay zero.
sub_ids = [f"id{i:05d}" for i in range(n)]
perm = rng.permutation(n)
fam_ids = [sub_ids[i] for i in perm if i not in (5, 11)]  # two ids unmapped
fam_vals = fam_raw[[i for i in perm if i not in (5, 11)]]
pos_fam = {tid: i for i, tid in enumerate(fam_ids)}
fam_full = np.zeros_like(base)
for i, tid in enumerate(sub_ids):
    if tid in pos_fam:
        fam_full[i] = fam_vals[pos_fam[tid]]
unmapped = np.array([5, 11])
mapped = np.array([i for i in range(n) if i not in unmapped])
assert np.array_equal(fam_full[mapped], fam_raw[mapped])
assert np.array_equal(fam_full[unmapped], np.zeros((2, k)))
assert np.array_equal(normz(fam_full)[unmapped], np.zeros((2, k)))
print("id alignment / zero-row preservation OK")

# 5. Bounded-change guard + no-op-on-error fallback.
CLASSES = np.array([f"c{i:02d}" for i in range(k)])
MAX_FRAC = 0.30

def guarded(sub_model: np.ndarray, base_lg: np.ndarray, adj_lg: np.ndarray) -> np.ndarray | None:
    """Return updated labels only when guard passes; otherwise None (no-op)."""
    try:
        if not np.isfinite(adj_lg).all():
            return None
        new = CLASSES[adj_lg.argmax(axis=1)]
        base_pred = CLASSES[base_lg.argmax(axis=1)]
        if int((new != base_pred).sum()) > int(MAX_FRAC * n):
            return None
        return new
    except Exception:
        return None

sub_model = CLASSES[base.argmax(axis=1)].copy()
ok = guarded(sub_model, base, got)
assert ok is not None and np.array_equal(ok, CLASSES[got.argmax(axis=1)])
assert guarded(sub_model, base, np.full_like(got, np.nan)) is None  # non-finite no-op
assert guarded(sub_model, base, -got * 100) is None  # guard breach no-op
assert np.array_equal(sub_model, CLASSES[base.argmax(axis=1)])  # caller output untouched
print("bounded-change guard + no-op fallback OK")

print("ALL V48 Z-SCORE SMOKE CHECKS PASSED")
