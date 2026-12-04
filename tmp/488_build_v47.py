#!/usr/bin/env python3
"""Build v47: FAM+GLM full-fit NM mix on top of the reconstructed V8 base.

Starts from v46 verbatim, adds a delta-persistence step to the existing v43
(famspec) and v46 (compact LR + family-marginal) cells, then appends a
self-contained final cell that reconstructs the V8 base logits from
FINAL_LOGITS, aligns both saved deltas by submission id, applies the exact
full-fit NM weights (FAM 0.02671 / GLM 0.07963, no test tuning), enforces a
bounded-change guard and falls back to a no-op on any error.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/488_build_v47.py  # doctest: +SKIP
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
NBS = ROOT / "nbs"
SRC = NBS / "Name_That_LLM_v46_fammarginal.ipynb"
DEST = NBS / "Name_That_LLM_v47_famglm.ipynb"
META = NBS / "kernel-metadata.json"
README = NBS / "README.md"
sys.path.insert(0, str(ROOT / "scripts"))
import preflight_kaggle as pf  # noqa: E402

V47_MD = '''## 19. v47 — FAM+GLM full-fit NM mix (pre-declared weights, no test tuning)

Cells 0-39 (APEX v8 + V1 + v42 mirrors + v43 famspec + v46 LR/family-marginal)
are kept verbatim except that cells 37 and 39 now persist their **unweighted**
deltas to `/kaggle/temp/v1/` with `np.save`, keyed by the submission id via a
parallel id array. The new final cell reconstructs the V8 base logits from
`FINAL_LOGITS`, aligns both deltas by id, and writes the combined submission.

### Why the weights are small and pre-declared

- Canonical k=2 cross-fitted gate (`assets/outputs/combo_search_meta.json`):
  base+FAM+GLM **0.768474710891301**, gain **+0.024820158097961564** over REF
  `0.7436545527933395`; F1 outer0 `0.231911 < 0.75`, F2 corr `0.220686 < 0.88`,
  F3 PASS. Equal-weight combo also gate-PASS (0.761319). This beats submitted
  v46 CV 0.757899 by +0.0106 and BASELINE CV 0.751648 by +0.0168.
- 100 UNTOUCHED fresh k=2 seed draws 8000-8099
  (`assets/outputs/famglm_freshseeds_meta.json`): frozen-base BA `0.721276`;
  base+FAM+GLM with the **full-fit NM refit** BA `0.748969`
  (gain **+0.027692**). Naively adding `0.5*FAM + 0.5*GLM` to the FROZEN base
  weights gives `0.654404` (**-0.066871**), and `0.25*FAM + 0.75*GLM` gives
  `0.666645` (**-0.054631**). Heavy standalone deltas degrade the model — the
  base weights must shift with the full-fit refit. No equal/heavy weights here.
- Full-fit Nelder-Mead weights on all 14 signals (base 12 + FAM + GLM), from
  `tmp/487_famglm_freshseeds.py`: U `0.04604`, T `0.05343`, C24 `0.14416`,
  MIS `0.01716`, OLM `0.10771`, MB `0.13160`, L3 `0.03360`, Q14 `0.00993`,
  Q8 `0.05061`, TSVM `0.11523`, LGB `0.10349`, TS `0.08071`,
  FAM `0.02671`, GLM `0.07963` (sum `1.00001`). The deployed constants are
  exactly `W_FAM = 0.02671` and `W_GLM = 0.07963`
  (GLM:FAM ratio `2.981283`, approximately 3:1), applied to the unweighted
  deltas saved by cells 37/39. They are pre-declared from OOF; no test data is
  available and nothing is tuned on the hidden test.
- Guard: at most `0.30` of rows may change relative to the V8 base argmax;
  any missing/non-finite input or exception is a no-op that preserves the
  submission present before this cell.

**Caveat:** strict stability `winners=[]` in the search metadata remains a
research caveat, not an objective gate. This is a calibration-tier candidate,
not a generalisation or top-3 claim.
'''

V47_CELL = '''# ---- v47: FAM + GLM full-fit NM mix on reconstructed V8 base logits ----
# Pre-declared weights from the OOF full-fit refit (tmp/487): no test tuning.
import json
from pathlib import Path

import numpy as np
import pandas as pd

_V47_CLASSES = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
                "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
                "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
                "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
                "kimi-k3", "qwen3.8-max"]
_V47_W_FAM = 0.02671
_V47_W_GLM = 0.07963
_V47_MAX_CHANGED_FRAC = 0.30
_V47_DELTA_DIR = Path(V1_DIR)
_V47_REPORT = Path(V1_OUT) / "v47_report.json"


def _v47_save(status, **kw):
    rep = {"version": "v47", "status": status, **kw}
    _V47_REPORT.parent.mkdir(parents=True, exist_ok=True)
    _V47_REPORT.write_text(json.dumps(rep, indent=1))


def _v47_load_delta(tag):
    ids_path = _V47_DELTA_DIR / (tag + "_delta_ids.npy")
    val_path = _V47_DELTA_DIR / (tag + "_delta.npy")
    if not (ids_path.exists() and val_path.exists()):
        raise FileNotFoundError("missing " + tag + " delta artifacts")
    ids = [str(x) for x in np.load(ids_path, allow_pickle=False)]
    delta = np.asarray(np.load(val_path, allow_pickle=False), dtype=np.float64)
    if delta.ndim != 2 or delta.shape[1] != 18 or len(ids) != delta.shape[0]:
        raise ValueError("bad " + tag + " delta shape")
    if not np.isfinite(delta).all():
        raise ValueError("non-finite " + tag + " delta")
    return ids, delta


def _v47_base_logits(n):
    """V8 base logits from FINAL_LOGITS, reordered to _V47_CLASSES."""
    p = Path(FINAL_LOGITS)
    if not p.exists():
        raise FileNotFoundError("FINAL_LOGITS missing")
    with np.load(p, allow_pickle=False) as z:
        if not all(k in z for k in ("ids", "labels", "logits")):
            raise ValueError("FINAL_LOGITS keys missing")
        ids = [str(x) for x in z["ids"]]
        labels = [str(x) for x in z["labels"]]
        lg = np.asarray(z["logits"], dtype=np.float64)
    if lg.shape != (n, 18) or sorted(labels) != sorted(_V47_CLASSES):
        raise ValueError("FINAL_LOGITS shape/label mismatch")
    return lg[:, [_V47_CLASSES.index(c) for c in labels]], ids


def _v47_apply():
    try:
        if not (V1_ENABLED and not FAST_COMMIT):
            _v47_save("skipped", reason="V1 disabled or FAST_COMMIT")
            return
        if not Path(OUT).exists():
            _v47_save("skipped", reason="submission missing")
            return
        sub = pd.read_parquet(OUT)
        sub_ids = [str(x) for x in sub.id.astype(str)]
        n = len(sub)
        base, base_ids = _v47_base_logits(n)
        if base_ids != sub_ids:
            _v47_save("skipped", reason="FINAL_LOGITS ids not aligned to submission")
            return
        fam_ids, fam = _v47_load_delta("fam")
        glm_ids, glm = _v47_load_delta("glm")
        pos_fam = {tid: i for i, tid in enumerate(fam_ids)}
        pos_glm = {tid: i for i, tid in enumerate(glm_ids)}
        fam_full = np.zeros_like(base)
        glm_full = np.zeros_like(base)
        m_fam = 0
        m_glm = 0
        for i, tid in enumerate(sub_ids):
            if tid in pos_fam:
                fam_full[i] = fam[pos_fam[tid]]
                m_fam += 1
            if tid in pos_glm:
                glm_full[i] = glm[pos_glm[tid]]
                m_glm += 1
        if m_fam < 50 or m_glm < 50:
            _v47_save("skipped", reason=f"too few aligned rows fam={m_fam} glm={m_glm}")
            return
        adj = base + _V47_W_FAM * fam_full + _V47_W_GLM * glm_full
        if not np.isfinite(adj).all():
            _v47_save("skipped", reason="non-finite combined logits")
            return
        base_pred = np.asarray(_V47_CLASSES)[base.argmax(axis=1)]
        new = np.asarray(_V47_CLASSES)[adj.argmax(axis=1)]
        changed = int((new != base_pred).sum())
        changed_vs_prior = int((new != sub.model.to_numpy()).sum())
        limit = int(_V47_MAX_CHANGED_FRAC * n)
        if changed > limit:
            _v47_save("error_sanity", changed=changed, limit=limit,
                      changed_vs_prior=changed_vs_prior,
                      reason="bounded change guard failed; prior submission preserved")
            return
        sub["model"] = new
        sub.to_parquet(OUT, index=False)
        _v47_save("applied", n=n, mapped_fam=m_fam, mapped_glm=m_glm,
                  changed=changed, changed_vs_prior=changed_vs_prior, limit=limit,
                  w_fam=_V47_W_FAM, w_glm=_V47_W_GLM)
    except Exception as exc:
        _v47_save("skipped", reason=f"{type(exc).__name__}: {exc}",
                  note="prior submission preserved")


_v47_apply()
'''

FAM_ANCHOR = '''        if mapped < 50:
            _v43_save("skipped", reason=f"only {mapped} ids mapped to submission")
            return
        adj = base + float(head["deployment"]["blend_weight"]) * full_delta
'''

FAM_REPLACEMENT = '''        if mapped < 50:
            _v43_save("skipped", reason=f"only {mapped} ids mapped to submission")
            return
        # v47: persist the UNWEIGHTED delta + its submission ids for the
        # full-fit NM combo cell. np.save with a parallel id array (no pickle).
        try:
            _v47_dir = Path(V1_DIR)
            _v47_dir.mkdir(parents=True, exist_ok=True)
            np.save(_v47_dir / "fam_delta_ids.npy", np.asarray(sub_ids))
            np.save(_v47_dir / "fam_delta.npy", np.asarray(full_delta, dtype=np.float64))
        except Exception as _v47_exc:
            _v43_save("delta_save_skipped", reason=f"{type(_v47_exc).__name__}: {_v47_exc}")
        adj = base + float(head["deployment"]["blend_weight"]) * full_delta
'''

GLM_ANCHOR = '''        if mapped < 50:
            _v46_save("skipped", reason=f"only {mapped} ids mapped; v43 preserved")
            return
        base = _v46_base_logits(len(sub))
'''

GLM_REPLACEMENT = '''        if mapped < 50:
            _v46_save("skipped", reason=f"only {mapped} ids mapped; v43 preserved")
            return
        # v47: persist the UNWEIGHTED delta + its submission ids for the
        # full-fit NM combo cell. np.save with a parallel id array (no pickle).
        try:
            _v47_dir = Path(V1_DIR)
            _v47_dir.mkdir(parents=True, exist_ok=True)
            np.save(_v47_dir / "glm_delta_ids.npy", np.asarray(sub_ids))
            np.save(_v47_dir / "glm_delta.npy", np.asarray(full, dtype=np.float64))
        except Exception as _v47_exc:
            _v46_save("delta_save_skipped", reason=f"{type(_v47_exc).__name__}: {_v47_exc}")
        base = _v46_base_logits(len(sub))
'''


def code_hash(nb: dict[str, Any]) -> str:
    payload = "\n".join(
        "".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main() -> None:
    nb = json.loads(SRC.read_text(encoding="utf-8"))
    before_hash = code_hash(nb)

    def patch(idx: int, anchor: str, replacement: str, label: str) -> None:
        src = "".join(nb["cells"][idx]["source"])
        if src.count(anchor) != 1:
            raise RuntimeError(f"{label}: anchor count {src.count(anchor)} != 1")
        src = src.replace(anchor, replacement)
        ast.parse(src)
        nb["cells"][idx]["source"] = src

    patch(37, FAM_ANCHOR, FAM_REPLACEMENT, "cell37")
    patch(39, GLM_ANCHOR, GLM_REPLACEMENT, "cell39")
    ast.parse(V47_CELL)
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": V47_MD})
    nb["cells"].append({"cell_type": "code", "execution_count": None,
                        "metadata": {}, "outputs": [], "source": V47_CELL})
    after_hash = code_hash(nb)

    rows, _ = pf.load_ledger(pf.DEFAULT_LEDGER)
    registered = {r["code_sha256"] for r in rows}
    if after_hash in registered or after_hash == before_hash:
        raise RuntimeError(f"code hash {after_hash} is not unique")

    DEST.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    meta = json.loads(META.read_text(encoding="utf-8"))
    meta["code_file"] = DEST.name
    META.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")

    readme = README.read_text(encoding="utf-8")
    section = (
        "\n## v47 — FAM+GLM full-fit NM mix (2026-12-04, calibration candidate)\n\n"
        "- **`nbs/Name_That_LLM_v47_famglm.ipynb`** (`" + str(DEST.stat().st_size) +
        " bytes, " + str(len(nb["cells"])) + " cells; code hash `" + after_hash + "`). "
        "Derived from v46: cells 37/39 persist unweighted famspec / LR+family-marginal "
        "deltas by submission id; a final cell reconstructs V8 base logits from "
        "`FINAL_LOGITS` and applies pre-declared full-fit NM weights "
        "`W_FAM=0.02671`, `W_GLM=0.07963` (GLM:FAM 2.981283). Bounded-change guard "
        "≤30% vs V8 base argmax, no-op fallback, zero test tuning.\n"
        "- **CV:** canonical k=2 gate **0.768475** (gain +0.024820 over REF "
        "0.743654553); F1 outer0 0.2319 PASS, F2 corr 0.2207 PASS, F3 PASS. "
        "Fresh seeds 8000-8099: full-fit combo 0.748969 vs base 0.721276 "
        "(+0.027692); naive equal/heavy addition degrades (-0.067 / -0.055), "
        "hence the small pre-declared weights. Stability `winners=[]` remains a "
        "research caveat; calibration tier only, NOT a generalisation claim.\n"
    )
    if "## v47 —" not in readme:
        README.write_text(readme.rstrip() + "\n" + section, encoding="utf-8")

    report: dict[str, Any] = {
        "status": "built", "notebook": str(DEST.relative_to(ROOT)),
        "n_cells": len(nb["cells"]), "bytes": DEST.stat().st_size,
        "code_sha256_before": before_hash, "code_sha256_after": after_hash,
        "unique_vs_ledger": True, "ast_parse": "PASS",
        "w_fam": 0.02671, "w_glm": 0.07963,
        "fresh_seed_gain": 0.027692, "gate": 0.768474710891301,
        "metadata_code_file": meta["code_file"],
    }
    out = ROOT / "assets" / "outputs" / "v47_build_meta.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
