#!/usr/bin/env python3
"""Build v46: v43 famspec + embedded compact LR family-marginal delta.

v43 cells 0-38 are kept verbatim (famspec head embedded, cell 37 writes the
submission). A new self-contained cell 39 reads that submission, recomputes
PB-115 test features, applies the embedded compact LR head, computes the
generalized family-marginal log-odds rule, and applies a bounded delta at
pre-declared w=0.20. All helpers defined inline; no-op on any error.

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/471_build_v46.py  # doctest: +SKIP
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
NBS = ROOT / "nbs"
SRC = NBS / "Name_That_LLM_v43_famspec_center.ipynb"
DEST = NBS / "Name_That_LLM_v46_fammarginal.ipynb"
META = NBS / "kernel-metadata.json"
LR_HEAD = NBS / "lr_glm_deploy_head.json"

V46_MD = '''## 18. v46 — generalized family-marginal log-odds + famspec head

Cells 0-38 (APEX v8 + V1 + v42 mirrors + v43 famspec head) are kept verbatim.
A new self-contained cell applies the embedded compact LR PB-115 head (~67 KB),
computes family-vs-non-family log-odds for all six families, entropy-matches the
base logits, and blends a bounded delta at pre-declared weight **0.20** into the
v43 submission. No large head, no runtime training, no undefined helpers;
no-op on any missing/non-finite input.

**Leak-free CV:** `assets/outputs/470_fam_lrfmarg_oof.npy` — canonical k=2 gate
**0.757899** > BASELINE CV 0.751648 (+0.006251); F1 0.1769 / F2 corr 0.1514 /
F3 +0.014245 all PASS; REF 0.7436545527933395 exact. Strict stability
`winners=[]` (same caveat as v43-v45) — calibration candidate only, NOT a
generalisation claim.
'''

V46_CELL = '''# ---- v46: compact LR PB-115 head + generalized family marginal ----
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

_V46_CLASSES = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
                "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
                "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash",
                "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
                "kimi-k3", "qwen3.8-max"]
_V46_FAMS = [
    ("claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"),
    ("gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"),
    ("glm-5.3", "glm-5.3-flash"),
    ("gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"),
    ("kimi-k3",),
    ("qwen3.8-max",),
]
_V46_EMBEDDED = __EMBEDDED_LR_HEAD__
_V46_REPORT = Path(V1_OUT) / "v46_report.json"


def _v46_save(status, **kw):
    rep = {"version": "v46", "status": status, **kw}
    _V46_REPORT.parent.mkdir(parents=True, exist_ok=True)
    _V46_REPORT.write_text(json.dumps(rep, indent=1))


def _v46_entropy(z):
    return float(-(np.exp(z) * z).sum(1).mean())


def _v46_match_temp(z, h_ref):
    lo, hi = 1e-3, 1e3
    if _v46_entropy(log_softmax(z * hi, 1)) > h_ref or _v46_entropy(log_softmax(z * lo, 1)) < h_ref:
        raise ValueError("entropy_ref out of reach")
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if _v46_entropy(log_softmax(z * mid, 1)) > h_ref:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def _v46_marginal(ll, members):
    cols = [_V46_CLASSES.index(c) for c in members]
    inside = np.zeros(18, dtype=bool)
    inside[cols] = True
    p18 = np.clip(np.exp(ll), 1e-8, 1.0)
    p_out = np.clip(p18[:, ~inside].sum(1), 1e-8, 1.0)
    prior = np.log(1.0 / float((~inside).sum()))
    res = np.zeros_like(ll)
    res[:, cols] = np.log(p18[:, cols]) - (np.log(p_out)[:, None] + prior)
    return res


def _v46_base_logits(n):
    base = np.full((n, 18), -np.log(18.0), dtype=float)
    if Path(FINAL_LOGITS).exists():
        with np.load(FINAL_LOGITS, allow_pickle=False) as z:
            if all(k in z for k in ("ids", "labels", "logits")):
                ids = [str(x) for x in z["ids"]]
                labels = [str(x) for x in z["labels"]]
                lg = np.asarray(z["logits"], dtype=float)
                if lg.shape == (n, 18) and sorted(labels) == sorted(_V46_CLASSES):
                    base = lg[:, [_V46_CLASSES.index(c) for c in labels]]
    return base


def _v46_apply():
    try:
        if not (V1_ENABLED and not FAST_COMMIT):
            _v46_save("skipped", reason="V1 disabled or FAST_COMMIT")
            return
        fp = Path(V1_OUT) / "flash_scores.npz"
        gp = Path(V1_OUT) / "glm53_scores.npz"
        if not (fp.exists() and gp.exists()):
            _v46_save("skipped", reason="V1 scores missing; v43 submission preserved")
            return
        head = json.loads(_V46_EMBEDDED)
        if head.get("format") != "lr-glm-deploy-head-v1" or head.get("n_features") != 115:
            _v46_save("skipped", reason="LR head envelope mismatch; v43 preserved")
            return
        sys.path.insert(0, str(V1_DIR))
        import features as v1_features
        import v1_token_features

        sub = pd.read_parquet(OUT)
        sub_ids = [str(x) for x in sub.id.astype(str)]
        test = pd.read_csv(V1_TEST_CSV, dtype={"id": str})
        test["text"] = test.text.fillna("").astype(str)
        text_by_id = dict(zip(test.id.astype(str), test.text))

        def _single(npz):
            with np.load(npz, allow_pickle=False) as z:
                ids = [str(x) for x in z["ids"]]
                off = np.asarray(z["offsets"])
                sc = np.asarray(z["scores"])
            vals = [sc[off[i]:off[i + 1]] for i in range(len(ids))]
            frame = v1_features.text_features(vals, [text_by_id.get(i, "") for i in ids])
            frame.index = ids
            return frame

        flash = _single(fp)
        glm = _single(gp)
        paired = v1_token_features.extract_paired_score_features(str(fp), str(gp))
        common = [i for i in paired.index if i in flash.index and i in glm.index]
        F = pd.concat([flash.loc[common].add_prefix("flash:"),
                       glm.loc[common].add_prefix("glm53:")], axis=1)
        for col in head["diff_features"]:
            F["d:" + col] = F["flash:" + col] - F["glm53:" + col]
        F = pd.concat([F, paired.loc[common]], axis=1)
        feats = list(head["features"])
        missing = [c for c in feats if c not in F.columns]
        if missing:
            _v46_save("skipped", reason=f"PB-115 features missing: {len(missing)}; v43 preserved")
            return
        X = F[feats].to_numpy(dtype=np.float64)
        mean = np.asarray(head["scaler_mean"], dtype=float)
        scale = np.asarray(head["scaler_scale"], dtype=float)
        coef = np.asarray(head["coef"], dtype=float)
        inter = np.asarray(head["intercept"], dtype=float)
        ll = log_softmax(((X - mean) / scale) @ coef.T + inter, axis=1)
        if ll.shape != (len(common), 18) or not np.isfinite(ll).all():
            _v46_save("skipped", reason="non-finite ll_18; v43 preserved")
            return

        marg = np.zeros_like(ll)
        for members in _V46_FAMS:
            marg += _v46_marginal(ll, members)
        zl = log_softmax(_v46_base_logits(len(sub)), axis=1)
        tp18 = _v46_match_temp(zl, 0.5692304418233374)
        tp3 = _v46_match_temp(zl, 0.90)
        delta = 0.70 * (1.5 / tp18) * ll + 0.30 * (1.2 / tp3) * marg
        delta = np.clip(delta - delta.mean(axis=1, keepdims=True), -3, 3)
        pos = {tid: i for i, tid in enumerate(sub_ids)}
        full = np.zeros((len(sub), 18), dtype=float)
        mapped = 0
        for k, tid in enumerate(common):
            if tid in pos:
                full[pos[tid]] = delta[k]
                mapped += 1
        if mapped < 50:
            _v46_save("skipped", reason=f"only {mapped} ids mapped; v43 preserved")
            return
        base = _v46_base_logits(len(sub))
        cur = np.array([_V46_CLASSES.index(str(x)) for x in sub.model.astype(str)])
        rows = np.arange(len(sub))
        base[rows, cur] = np.maximum(base[rows, cur], base.max(axis=1)) + 0.5
        adj = base + 0.20 * full
        new = np.asarray(_V46_CLASSES)[adj.argmax(axis=1)]
        changed = int((new != sub.model.to_numpy()).sum())
        if changed > int(0.25 * len(sub)):
            _v46_save("error_sanity", changed=changed, reason="bounded delta guard failed; v43 preserved")
            return
        sub["model"] = new
        sub.to_parquet(OUT, index=False)
        _v46_save("applied", changed=changed, n=len(sub), mapped=mapped, weight=0.20)
    except Exception as exc:
        _v46_save("skipped", reason=f"{type(exc).__name__}: {exc}", note="v43 submission preserved")


_v46_apply()
'''


def atomic(obj: Any, path: Path) -> None:
    """Write JSON atomically.

    Args:
        obj: serialisable object.
        path: destination.

    Returns:
        None.

    Examples::

        >>> atomic({'status': 'probe'}, Path('/tmp/probe.json'))  # doctest: +SKIP
    """
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    """Build v46 and validate AST/PII.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    head_src = LR_HEAD.read_text().strip()
    assert len(head_src) < 100_000
    cell = V46_CELL.replace("__EMBEDDED_LR_HEAD__", json.dumps(head_src))
    ast.parse(cell)
    nb = json.loads(SRC.read_text())
    assert len(nb["cells"]) == 39
    nb["cells"][36] = {"cell_type": "markdown", "metadata": {}, "source": V46_MD.splitlines(keepends=True)}
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {},
                        "outputs": [], "source": cell.splitlines(keepends=True)})
    for c in nb["cells"]:
        src = "".join(c.get("source", []))
        for bad in ("KPIX", "KpihX", "kapoivha", "/home/kpihx"):
            if bad in src:
                raise RuntimeError(f"PII {bad}")
        if c["cell_type"] == "code" and src.strip() and not src.lstrip().startswith("%%writefile"):
            ast.parse(src)
    DEST.write_text(json.dumps(nb, indent=1) + "\n")
    meta = json.loads(META.read_text())
    meta["code_file"] = DEST.name
    atomic(meta, META)
    print(f"v46 built: {DEST.stat().st_size} bytes")


if __name__ == "__main__":
    main()
