#!/usr/bin/env python3
"""Build nbs/Name_That_LLM_v44_lr_glm.ipynb from v43 + compact LR-GLM deployment.

Cells 0-35 of v43 (APEX v8 + V1 likelihood + v41 PB-115 feature writer) are kept
verbatim; cells 36-37 (famspec head) are replaced by the v44 LR + public GLM
marginal-logodds rule with a 64 KB embedded head. Cell 38 (v42 GLM mirror check)
is kept. The notebook carries zero PII and deploys only when V1 scores exist and
FAST_COMMIT is False (real hidden test).

Examples::

    >>> OMP_NUM_THREADS=1 .venv/bin/python tmp/428_build_v44.py  # doctest: +SKIP
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
NBS = ROOT / "nbs"
SRC = NBS / "Name_That_LLM_v43_famspec_center.ipynb"
DEST = NBS / "Name_That_LLM_v44_lr_glm.ipynb"
HEAD = NBS / "lr_glm_deploy_head.json"
META = NBS / "kernel-metadata.json"

HEAD_CODE = '''# ---- v44: compact LR PB-115 head + public GLM marginal-logodds rule ----
# APEX v8 / V1 / v42 pipeline left intact. Same PB-115 feature assembly as v40-v43,
# but the head is a tiny StandardScaler + LogisticRegression (C=0.025, balanced),
# and the decision rule is the published compute_hybrid_delta with alpha=0.60.
# The delta is label-free (temperature matching uses unlabeled logits only).
# A bounded, no-op-on-error guard protects the v8 submission.
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax

_V44_HEAD_FILE = "lr_glm_deploy_head.json"
_V44_EMBEDDED_HEAD = __EMBEDDED_HEAD__


def _v44_load_head():
    """Prefer the embedded envelope; fall back to an external file."""
    try:
        env = json.loads(_V44_EMBEDDED_HEAD)
        if env.get("format") == "lr-glm-deploy-head-v1":
            return env
    except (ValueError, TypeError):
        pass
    for p in [Path(_V44_HEAD_FILE), Path("/kaggle/working") / _V44_HEAD_FILE]:
        if p.exists():
            try:
                env = json.loads(p.read_text())
                if env.get("format") == "lr-glm-deploy-head-v1":
                    return env
            except Exception:
                pass
    for pattern in ("/kaggle/input/**/" + _V44_HEAD_FILE, "/kaggle/working/**/" + _V44_HEAD_FILE):
        for p in [Path(x) for x in glob.glob(pattern, recursive=True)]:
            try:
                env = json.loads(p.read_text())
                if env.get("format") == "lr-glm-deploy-head-v1":
                    return env
            except Exception:
                pass
    return None


_V44_REPORT = Path(V1_OUT) / "v44_report.json"


def _v44_save(status, **kw):
    rep = {"version": "v44", "status": status, **kw}
    _V44_REPORT.parent.mkdir(parents=True, exist_ok=True)
    _V44_REPORT.write_text(json.dumps(rep, indent=1))


def _v44_entropy(z):
    return float(-(np.exp(z) * z).sum(1).mean())


def _v44_match_temperature(z, h_ref):
    lo, hi = 1e-3, 1e3
    if _v44_entropy(log_softmax(z * hi, axis=1)) > h_ref or _v44_entropy(log_softmax(z * lo, axis=1)) < h_ref:
        raise ValueError("entropy_ref out of reach")
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if _v44_entropy(log_softmax(z * mid, axis=1)) > h_ref:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def _v44_marginal_logodds(ll_18, labels):
    """3-way GLM vs non-GLM log-odds update; zero perturbation on 16 other classes."""
    g53 = labels.index("glm-5.3")
    gf = labels.index("glm-5.3-flash")
    non_glm = np.ones(len(labels), dtype=bool)
    non_glm[[g53, gf]] = False
    p18 = np.clip(np.exp(ll_18), 1e-8, 1.0)
    p_other = np.clip(p18[:, non_glm].sum(1), 1e-8, 1.0)
    non_prior = np.log(1.0 / float(non_glm.sum()))
    out = np.zeros_like(ll_18)
    out[:, g53] = np.log(p18[:, g53]) - (np.log(p_other) + non_prior)
    out[:, gf] = np.log(p18[:, gf]) - (np.log(p_other) + non_prior)
    return out


def _v44_hybrid_delta(zl, ll_18, labels, W, h_ref, alpha, marg_w, marg_href):
    tp18 = _v44_match_temperature(zl, h_ref)
    w18 = W / tp18
    if alpha <= 0.0:
        return w18 * ll_18
    tp3 = _v44_match_temperature(zl, marg_href)
    w3 = marg_w / tp3
    ll_m3 = _v44_marginal_logodds(ll_18, labels)
    return (1.0 - alpha) * w18 * ll_18 + alpha * w3 * ll_m3


def _v44_apply():
    if not (V1_ENABLED and not FAST_COMMIT):
        _v44_save("skipped", reason="V1 disabled or FAST_COMMIT")
        return
    if not Path(OUT).exists():
        _v44_save("skipped", reason="submission missing")
        return
    fp = Path(V1_OUT) / "flash_scores.npz"
    gp = Path(V1_OUT) / "glm53_scores.npz"
    if not (fp.exists() and gp.exists()):
        _v44_save("skipped", reason="flash/glm53 scores npz missing; v8 submission preserved")
        return
    try:
        head = _v44_load_head()
        if head is None:
            _v44_save("skipped", reason="fitted head data file not found; v8 submission preserved")
            return
        classes = list(head["classes"])
        if len(classes) != 18 or head.get("n_features") != 115:
            _v44_save("skipped", reason="head envelope mismatch; v8 submission preserved")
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
        if len(common) < 50:
            _v44_save("skipped", reason=f"only {len(common)} paired rows; v8 submission preserved")
            return
        F = pd.concat([flash.loc[common].add_prefix("flash:"),
                       glm.loc[common].add_prefix("glm53:")], axis=1)
        paired_cols = list(paired.columns)
        for col in [c for c in paired_cols if c.startswith("d:")]:
            src = col[2:]
            if ("flash:" + src) in F.columns and ("glm53:" + src) in F.columns:
                F[col] = F["flash:" + src] - F["glm53:" + src]
        F = pd.concat([F, paired.loc[common][[c for c in paired_cols if c not in F.columns]]], axis=1)
        env_features = list(head["features"])
        for col in head["diff_features"]:
            fcol = "d:" + col
            if ("flash:" + col) in F.columns and ("glm53:" + col) in F.columns:
                F[fcol] = F["flash:" + col] - F["glm53:" + col]
            elif fcol not in F.columns:
                _v44_save("skipped", reason=f"missing PB-115 diff feature {col}")
                return
        missing = [c for c in env_features if c not in F.columns]
        if missing:
            _v44_save("skipped", reason=f"PB-115 feature order mismatch: {len(missing)} missing")
            return
        X = F[env_features].to_numpy(dtype=np.float64)
        if not np.isfinite(X).all() or X.shape[1] != head["n_features"]:
            _v44_save("skipped", reason="non-finite PB-115 features or shape mismatch; v8 submission preserved")
            return

        mean = np.asarray(head["scaler_mean"], dtype=np.float64)
        scale = np.asarray(head["scaler_scale"], dtype=np.float64)
        coef = np.asarray(head["coef"], dtype=np.float64)
        inter = np.asarray(head["intercept"], dtype=np.float64)
        z = ((X - mean) / scale) @ coef.T + inter
        ll_18 = log_softmax(z, axis=1)

        n = len(sub)
        base = np.full((n, 18), -np.log(18.0))
        if Path(FINAL_LOGITS).exists():
            with np.load(FINAL_LOGITS, allow_pickle=False) as zz:
                if all(k in zz for k in ("ids", "labels", "logits")):
                    lids = [str(x) for x in zz["ids"]]
                    labels = [str(x) for x in zz["labels"]]
                    lg = np.asarray(zz["logits"], dtype=np.float64)
                    if (lids == sub_ids and sorted(labels) == sorted(classes)
                            and lg.shape == (n, 18)):
                        e = np.exp(lg - lg.max(axis=1, keepdims=True))
                        base = np.log(np.clip(e / e.sum(axis=1, keepdims=True), 1e-12, 1.0))
                        base = base[:, [labels.index(c) for c in classes]]
        cur = [str(x) for x in sub.model.astype(str)]
        if any(c not in classes for c in cur):
            _v44_save("skipped", reason="submission labels outside head classes")
            return
        cur_idx = np.array([classes.index(c) for c in cur])
        rows = np.arange(n)
        base[rows, cur_idx] = np.maximum(base[rows, cur_idx], base.max(axis=1)) + 0.5

        const = head["constants"]
        zl = base - base.mean(axis=1, keepdims=True)
        delta = _v44_hybrid_delta(
            zl, ll_18, classes, float(const["W"]), float(const["entropy_ref"]),
            float(const["alpha"]), float(const["marg_w"]), float(const["marg_href"]),
        )
        cd = 3.0
        delta = np.clip(delta - delta.mean(axis=1, keepdims=True), -cd, cd)
        pos = {tid: i for i, tid in enumerate(sub_ids)}
        full_delta = np.zeros((n, 18), dtype=np.float64)
        mapped = 0
        for k, tid in enumerate(common):
            if tid in pos:
                full_delta[pos[tid]] = delta[k]
                mapped += 1
        if mapped < 50:
            _v44_save("skipped", reason=f"only {mapped} ids mapped to submission")
            return
        adj = base + 0.35 * full_delta
        new = np.asarray(classes)[adj.argmax(axis=1)]
        changed = int((new != sub.model.to_numpy()).sum())
        limit = int(0.25 * n)
        if changed > limit:
            _v44_save("error_sanity", mapped=mapped, changed=changed, limit=limit,
                      reason="bounded delta guard failed; v8 submission preserved")
            return
        sub["model"] = new
        sub.to_parquet(OUT, index=False)
        _v44_save("applied", mapped=mapped, changed=changed, n=n, alpha=float(const["alpha"]))
    except Exception as exc:
        _v44_save("skipped", reason=f"{type(exc).__name__}: {exc}",
                  note="v8 submission preserved")


_v44_apply()
'''

V44_MD = '''## 15. v44 — compact LR PB-115 head + public GLM marginal-logodds rule

APEX v8 cells 0-33 remain verbatim; V1 likelihood and the v41 PB-115 feature writer
(cells 34-35) are retained. The v43 famspec head is replaced by a **64 KB**
StandardScaler + LogisticRegression(C=0.025, balanced) head and the published
`compute_hybrid_delta` rule (W=1.5, entropy_ref=0.5692304418233374, alpha=0.60,
marg_w=1.2, marg_href=0.90). The marginal term touches only the two GLM classes;
temperatures are matched on unlabeled logits only. Bounded blend weight 0.35,
max_changed=0.25, no-op on any missing/non-finite input.

**Leak-free evidence:** `assets/outputs/lr_glm_060_oof.npy` (fold-held PB-115 LR
head + deterministic marginal rule) — canonical k=2 gate **0.755887** > BASELINE
CV 0.751648 (+0.004239); F1 outer0 0.248609 PASS, F2 corr 0.192140 PASS,
F3 gain +0.012232 PASS. The full-precision LR+LGB version of the same public rule
(`glm_marginal_0.60`) reaches 0.756853. Strict fresh-seed stability is `winners=[]`
(same caveat as the submitted v43) — **calibration candidate only, not a
deployment or generalisation claim**.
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
    """Build v44, validate zero-PII/AST, update metadata, run preflight.

    Returns:
        None.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    nb = json.loads(SRC.read_text())
    assert len(nb["cells"]) == 39, len(nb["cells"])
    head_src = HEAD.read_text().strip()
    assert len(head_src) < 100_000, len(head_src)
    code = HEAD_CODE.replace("__EMBEDDED_HEAD__", json.dumps(head_src))
    ast.parse(code)
    nb["cells"][36] = {"cell_type": "markdown", "metadata": {}, "source": V44_MD.splitlines(keepends=True)}
    nb["cells"][37] = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": code.splitlines(keepends=True)}
    for cell in nb["cells"]:
        src = "".join(cell.get("source", []))
        for bad in ("KPIX", "KpihX", "kapoivha", "/home/kpihx"):
            if bad in src:
                raise RuntimeError(f"PII {bad!r} in notebook cell")
        if cell["cell_type"] == "code" and src.strip():
            if not src.lstrip().startswith("%%writefile"):
                ast.parse(src)
    DEST.write_text(json.dumps(nb, indent=1) + "\n")
    meta = json.loads(META.read_text())
    meta["code_file"] = DEST.name
    atomic(meta, META)
    print(f"v44 built: {DEST.stat().st_size} bytes; code_file={DEST.name}")


if __name__ == "__main__":
    main()
