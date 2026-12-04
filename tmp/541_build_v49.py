#!/usr/bin/env python3
"""Build nbs/Name_That_LLM_v49_biasglm.ipynb from the verbatim v48 notebook.

v49 adds a label-free class-prior bias (derived from the predicted class
marginal of the v48 z-mix over submission rows) to the deployed v48 mix.
Runtime marginals are preferred; an embedded train-OOF lam=1.0 vector is the
fallback. No v48 cell is modified.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/541_build_v49.py  # doctest: +SKIP
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "nbs" / "Name_That_LLM_v48_zscoredelta.ipynb"
DST = ROOT / "nbs" / "Name_That_LLM_v49_biasglm.ipynb"
META = ROOT / "nbs" / "kernel-metadata.json"
README = ROOT / "nbs" / "README.md"
BIAS = ROOT / "assets" / "outputs" / "glm_folded_bias_vector.npy"

MD = """## 21. v49 — label-free class-prior bias folded into the v48 z-mix

Cells 0-42 are kept **verbatim** from v48 (APEX v8 + V1 + v42 mirrors + v43
famspec + v46 LR/family-marginal + v47 full-fit NM mix + v48 row-wise z-score
fix). The new final cell re-reads the submission left by cell 42, reconstructs
the identical v48 z-mix `V = base + 0.02671*z_fam + 0.07963*z_glm`, and adds a
single **18-vector class bias** to every row:

```
pred_c = bincount(V.argmax(1), minlength=18) / n          # label-free marginal
bias   = -log(clip(pred_c, 1e-4, 1)) / (1 + 1.0); bias -= bias.mean()
adj    = V + bias[None, :]
```

This is the deployment-matched form validated in `tmp/535_bias_deploy_cv.py`
(bias added at full weight to the fixed-weight v48 mix). At test time the
marginal comes only from predicted labels, so no hidden label is used. If the
runtime marginal is degenerate (too few rows, non-finite, <2 occupied
classes), the cell falls back to the fixed lam=1.0 train-OOF vector embedded
below (`assets/outputs/glm_folded_bias_vector.npy`) and records which source
was used in `v49_report.json`.

**Verified gate** (`assets/outputs/glm_folded_bias_gate.json`): the folded GLM
signal passes F1 outer0 `0.26345 < 0.75`, F2 corr `0.24857 < 0.88`,
F3 gain `+0.01574 > +0.005`, all guards true. Two-candidate combo
FAM+(GLM+bias) via `gate_nm` scores **0.7709877925128384** vs FAM+GLM control
0.768474710891301 (`tmp/540_bias_into_glm.py`) — a +0.0025 CV gain over v48
and +0.0193 over BASELINE CV 0.751648. Deployment-matched fresh k=2 seeds:
k1 0.7399 -> 0.7543, k2 0.7477 -> 0.7615, k3 0.7472 -> 0.7600. Paired
bootstrap of the bias gain +0.0117 CI [+0.0091, +0.0144], 5/5 folds.

Caveats unchanged from v47/v48: strict stability `winners=[]`, a single
cross-fitted gate point estimate, and a live Top-3 of 0.813 far above this
candidate. This is a **calibration-tier** candidate, not a top-3 or
generalisation claim. The bounded-change guard (0.30 vs V8 base argmax),
finite checks and no-op-on-error fallback are preserved; exact 18 classes,
zero PII.
"""

CODE = '''# ---- v49: label-free class-prior bias on the v48 z-scored mix ----
# v48 cells 0-42 are untouched. This cell re-reads their submission, rebuilds
# the identical v48 z-mix, and adds the label-free 18-vector class bias.
import json
from pathlib import Path

import numpy as np
import pandas as pd

_V49_CLASSES = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
                "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
                "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
                "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
                "kimi-k3", "qwen3.8-max"]
_V49_W_FAM = 0.02671
_V49_W_GLM = 0.07963
_V49_LAM = 1.0
_V49_MAX_CHANGED_FRAC = 0.30
_V49_DELTA_DIR = Path(V1_DIR)
_V49_REPORT = Path(V1_OUT) / "v49_report.json"
# Fixed lam=1.0 train-OOF fallback (assets/outputs/glm_folded_bias_vector.npy).
_V49_FIXED_BIAS = np.array([__BIAS__], dtype=np.float64)


def _v49_save(status, **kw):
    rep = {"version": "v49", "status": status, **kw}
    _V49_REPORT.parent.mkdir(parents=True, exist_ok=True)
    _V49_REPORT.write_text(json.dumps(rep, indent=1))


def _v49_normz(x):
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)


def _v49_load_delta(tag):
    ids_path = _V49_DELTA_DIR / (tag + "_delta_ids.npy")
    val_path = _V49_DELTA_DIR / (tag + "_delta.npy")
    if not (ids_path.exists() and val_path.exists()):
        raise FileNotFoundError("missing " + tag + " delta artifacts")
    ids = [str(x) for x in np.load(ids_path, allow_pickle=False)]
    delta = np.asarray(np.load(val_path, allow_pickle=False), dtype=np.float64)
    if delta.ndim != 2 or delta.shape[1] != 18 or len(ids) != delta.shape[0]:
        raise ValueError("bad " + tag + " delta shape")
    if not np.isfinite(delta).all():
        raise ValueError("non-finite " + tag + " delta")
    return ids, delta


def _v49_base_logits(n):
    """V8 base logits from FINAL_LOGITS, reordered to _V49_CLASSES."""
    p = Path(FINAL_LOGITS)
    if not p.exists():
        raise FileNotFoundError("FINAL_LOGITS missing")
    with np.load(p, allow_pickle=False) as z:
        if not all(k in z for k in ("ids", "labels", "logits")):
            raise ValueError("FINAL_LOGITS keys missing")
        ids = [str(x) for x in z["ids"]]
        labels = [str(x) for x in z["labels"]]
        lg = np.asarray(z["logits"], dtype=np.float64)
    if lg.shape != (n, 18) or sorted(labels) != sorted(_V49_CLASSES):
        raise ValueError("FINAL_LOGITS shape/label mismatch")
    return lg[:, [_V49_CLASSES.index(c) for c in labels]], ids


def _v49_apply():
    try:
        if not (V1_ENABLED and not FAST_COMMIT):
            _v49_save("skipped", reason="V1 disabled or FAST_COMMIT")
            return
        if not Path(OUT).exists():
            _v49_save("skipped", reason="submission missing")
            return
        sub = pd.read_parquet(OUT)
        sub_ids = [str(x) for x in sub.id.astype(str)]
        n = len(sub)
        base, base_ids = _v49_base_logits(n)
        if base_ids != sub_ids:
            _v49_save("skipped", reason="FINAL_LOGITS ids not aligned to submission")
            return
        fam_ids, fam = _v49_load_delta("fam")
        glm_ids, glm = _v49_load_delta("glm")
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
            _v49_save("skipped", reason=f"too few aligned rows fam={m_fam} glm={m_glm}")
            return
        # Rebuild the exact v48 deployment mix (row-wise z-scored deltas).
        V = base + _V49_W_FAM * _v49_normz(fam_full) + _V49_W_GLM * _v49_normz(glm_full)
        if not np.isfinite(V).all():
            _v49_save("skipped", reason="non-finite v48 mix")
            return
        # Label-free class bias from the predicted marginal of the v48 mix.
        source = "runtime_predicted_marginal"
        try:
            pred = V.argmax(axis=1)
            pc = np.bincount(pred, minlength=18).astype(np.float64) / n
            bias = -np.log(np.clip(pc, 1e-4, 1.0)) / (1.0 + _V49_LAM)
            bias -= bias.mean()
            if (bias.shape != (18,)) or (not np.isfinite(bias).all()) or (np.count_nonzero(pc) < 2):
                raise ValueError("degenerate runtime marginal")
        except Exception as exc:
            bias = _V49_FIXED_BIAS.copy()
            source = f"embedded_fixed_train ({type(exc).__name__}: {exc})"
        if not np.isfinite(bias).all():
            _v49_save("skipped", reason="non-finite bias")
            return
        adj = V + bias[None, :]
        if not np.isfinite(adj).all():
            _v49_save("skipped", reason="non-finite biased logits")
            return
        base_pred = np.asarray(_V49_CLASSES)[base.argmax(axis=1)]
        new = np.asarray(_V49_CLASSES)[adj.argmax(axis=1)]
        changed = int((new != base_pred).sum())
        changed_vs_prior = int((new != sub.model.to_numpy()).sum())
        limit = int(_V49_MAX_CHANGED_FRAC * n)
        if changed > limit:
            _v49_save("error_sanity", changed=changed, limit=limit,
                      changed_vs_prior=changed_vs_prior,
                      reason="bounded change guard failed; prior submission preserved")
            return
        sub["model"] = new
        sub.to_parquet(OUT, index=False)
        _v49_save("applied", n=n, mapped_fam=m_fam, mapped_glm=m_glm,
                  changed=changed, changed_vs_prior=changed_vs_prior, limit=limit,
                  w_fam=_V49_W_FAM, w_glm=_V49_W_GLM, lam=_V49_LAM,
                  bias_source=source, bias=[float(x) for x in bias])
    except Exception as exc:
        _v49_save("skipped", reason=f"{type(exc).__name__}: {exc}",
                  note="prior submission preserved")


_v49_apply()
'''


def code_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


def main() -> None:
    nb = json.loads(SRC.read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 43, "unexpected v48 cell count"
    bias = np.load(BIAS, allow_pickle=False)
    assert bias.shape == (18,) and np.isfinite(bias).all()
    code = CODE.replace("__BIAS__", ", ".join(repr(float(x)) for x in bias))
    nb["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": MD.splitlines(keepends=True),
    })
    nb["cells"].append(code_cell(code))
    tmp = DST.with_suffix(".ipynb.tmp")
    tmp.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(DST)

    meta = json.loads(META.read_text(encoding="utf-8"))
    meta["code_file"] = DST.name
    mtmp = META.with_suffix(".json.tmp")
    mtmp.write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    mtmp.replace(META)

    with README.open("a", encoding="utf-8") as fh:
        fh.write("\n## v49 — label-free class-prior bias (calibration candidate)\n\n"
                 "- `Name_That_LLM_v49_biasglm.ipynb` — v48 verbatim + new final cell: "
                 "adds the runtime label-free 18-vector class bias "
                 "`-log(pred_c)/(1+1.0)` (mean-centered) to the v48 z-mix; embedded "
                 "train-OOF vector fallback. Folded-GLM gate F1/F2/F3 all PASS "
                 "(outer0 0.26345, corr 0.24857, gain +0.01574); combo gate "
                 "0.770988 vs v48 0.768475 and BASELINE CV 0.751648. "
                 "Calibration tier only; live Top-3 0.813.\n")

    # Report the exact preflight-style code hash.
    import hashlib
    payload = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    print("notebook:", DST.name)
    print("cells:", len(nb["cells"]))
    print("code_sha256:", hashlib.sha256(payload.encode("utf-8")).hexdigest())


if __name__ == "__main__":
    main()
