#!/usr/bin/env python3
"""Build nbs/Name_That_LLM_v43_famspec_center.ipynb from the v42 notebook.

APEX v8 cells 0-33 are copied verbatim. v41/v42 cells 34, 35, 37 are retained.
Cell 36 (the v40 PB-115 LR+LGB head application) is REPLACED by the centered
family-specialist deployment; one markdown cell documents the mechanism and its
stability caveat.  No Kaggle writes and no docs/ ledger edits.

Examples::

    .venv/bin/python tmp/385_build_v43_notebook.py
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from preflight_kaggle import PII_PATTERNS, notebook_code_hash  # noqa: E402

SRC = ROOT / "nbs" / "Name_That_LLM_v42_segfix.ipynb"
DST = ROOT / "nbs" / "Name_That_LLM_v43_famspec_center.ipynb"

DOC_CELL = """## 14. v43 — centered family-specialist (famspec) PB-115 head (calibration candidate)

APEX v8 cells 0-33 remain verbatim; the v41 feature writer and the v42 GLM mirror provenance check are retained. This version replaces the v40/v41 PB-115 LR+LGB head application with the **validated centered-family-specialist head**:

- **Features:** the same 115 PB-115 likelihood features assembled in the preceding code cell, in `spec.json` order.
- **Label-free centering:** k=100 groups are inferred from the test passage text alone with TF-IDF word(1,2) + char(3,5), L2 normalisation, cosine distance and `AgglomerativeClustering(linkage="average")`; each group's 115-feature mean is subtracted (groups of size >= 2). No label enters the centering statistic. Note: the task brief described this as `char_wb(4,5)`, but the validated OOF signal (`tmp/257_pb115_inferred_groups.py::infer_groups`, used by `tmp/383_famspec_centered.py`) uses `analyzer="char", ngram_range=(3,5)` — this notebook reproduces that validated recipe verbatim.
- **Head:** fitted `famspec` specialists (StandardScaler + one LogisticRegression C=0.05, balanced, max_iter=2000 per family claude/gemini/glm/gpt/other, equal 1/5 prior), full-train refit and exported as `famspec_center_deploy_head.json` (envelope `famspec-center-deploy-head-v1`, 18 classes, 115 features, k=100, round-trip max abs diff 0.0).
- **Delta:** centred log-probabilities, clip +/-3, bounded blend weight 0.35 with the `max_changed=0.25` sanity guard; missing assets / non-finite features / fewer rows than k cause a no-op that preserves the v8 submission.

**Evidence and caveat (honest):** `assets/outputs/famspec_center_k100_oof.npy` passes the blocking triple guard (outer0 0.124304 PASS, corr 0.098696 PASS, cross-fitted gain +0.010456 PASS, gate 0.754111 > BASELINE CV 0.751648) on the canonical leakage-free k=2 protocol. However `famspec_center_k100_stability_meta.json` has `winners=[]`: fresh-seed means 0.729986 / 0.731525 / 0.746195 / 0.734266 and prompt-disjoint outer means 0.723271 / 0.724971 are all below 0.765. This is a **calibration-tier candidate only, NOT a deployment or generalisation claim**. This build performs no Kaggle push and no submission.
"""

CODE_CELL = '''# ---- v43: centered famspec (family-specialist) PB-115 deployment ----
# APEX v8 / V1 / v42 pipeline left intact. Reuses the v40 115-feature assembly,
# then centres features by label-free text-inferred groups (k=100) and applies
# the full-train-fitted family LR head from famspec_center_deploy_head.json.
# Bounded delta (max_changed=0.25); any missing asset / non-finite feature is a
# no-op that leaves the v8 submission untouched.
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_V43_HEAD_FILE = "famspec_center_deploy_head.json"


def _v43_load_head():
    """Locate the separately shipped fitted famspec head data file."""
    paths = [Path(_V43_HEAD_FILE), Path("/kaggle/working") / _V43_HEAD_FILE]
    paths += [Path(p) for p in glob.glob("/kaggle/input/**/" + _V43_HEAD_FILE, recursive=True)]
    paths += [Path(p) for p in glob.glob("/kaggle/working/**/" + _V43_HEAD_FILE, recursive=True)]
    for p in paths:
        if not p.exists():
            continue
        try:
            env = json.loads(p.read_text())
            if env.get("format") == "famspec-center-deploy-head-v1":
                return env
        except Exception:
            continue
    return None


_V43_REPORT = Path(V1_OUT) / "v43_report.json"


def _v43_save(status, **kw):
    rep = dict(status=status, **kw)
    _V43_REPORT.write_text(json.dumps(rep, indent=1))
    print("v43 famspec", json.dumps(rep), flush=True)


def _v43_groups(texts, k):
    """Verbatim tmp/257::infer_groups: label-free TF-IDF word(1,2)+char(3,5)."""
    from scipy.sparse import hstack
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                         sublinear_tf=True, strip_accents="unicode")
    cv = TfidfVectorizer(analyzer="char", ngram_range=(3, 5),
                         min_df=2, sublinear_tf=True)
    M = hstack([wv.fit_transform(texts), cv.fit_transform(texts)]).tocsr()
    M = normalize(M, norm="l2", copy=False)
    sim = (M @ M.T).toarray()
    dist = np.clip(1.0 - sim, 0.0, None)
    np.fill_diagonal(dist, 0.0)
    labels = AgglomerativeClustering(n_clusters=k, metric="precomputed",
                                     linkage="average").fit_predict(dist)
    return [np.where(labels == i)[0] for i in range(k)]


def _v43_proba(head, Xc):
    """18-class probabilities from scaler + 5 family LR specialists."""
    mean = np.asarray(head["scaler"]["mean"], dtype=np.float64)
    scale = np.asarray(head["scaler"]["scale"], dtype=np.float64)
    Xs = (np.asarray(Xc, dtype=np.float64) - mean) / scale
    order = list(head["families_order"])
    n_fam = len(order)
    p = np.zeros((len(Xs), len(head["classes"])), dtype=np.float64)
    for fam in order:
        spec = head["families"][fam]
        cols = [int(c) for c in spec["cols"]]
        coef = np.asarray(spec["coef"], dtype=np.float64)
        inter = np.asarray(spec["intercept"], dtype=np.float64)
        if len(cols) == 1:
            p[:, cols[0]] = 1.0 / n_fam
            continue
        if coef.shape[0] == 1:  # sklearn binary LR: one coefficient row
            z = np.clip(Xs @ coef[0] + float(inter[0]), -60.0, 60.0)
            s = 1.0 / (1.0 + np.exp(-z))
            within = np.stack([1.0 - s, s], axis=1)
        else:
            z = Xs @ coef.T + inter
            z -= z.max(axis=1, keepdims=True)
            e = np.exp(z)
            within = e / e.sum(axis=1, keepdims=True)
        p[:, cols] = within / n_fam
    return p


def _v43_apply():
    if not (V1_ENABLED and not FAST_COMMIT):
        _v43_save("skipped", reason="V1 disabled or FAST_COMMIT")
        return
    if not Path(OUT).exists():
        _v43_save("skipped", reason="submission missing")
        return
    fp = Path(V1_OUT) / "flash_scores.npz"
    gp = Path(V1_OUT) / "glm53_scores.npz"
    if not (fp.exists() and gp.exists()):
        _v43_save("skipped", reason="flash/glm53 scores npz missing; v8 submission preserved")
        return
    try:
        head = _v43_load_head()
        if head is None:
            _v43_save("skipped", reason="fitted head data file not found; v8 submission preserved")
            return
        classes = list(head["classes"])
        if (len(classes) != 18 or head.get("n_features") != 115
                or head.get("k_groups") != 100):
            _v43_save("skipped", reason="head envelope mismatch; v8 submission preserved")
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
            _v43_save("skipped", reason=f"only {len(common)} paired rows; v8 submission preserved")
            return

        F = pd.concat([flash.loc[common].add_prefix("flash:"),
                       glm.loc[common].add_prefix("glm53:")], axis=1)
        for col in head["diff_features"]:
            F[f"d:{col}"] = F[f"flash:{col}"] - F[f"glm53:{col}"]
        F = pd.concat([F, paired.loc[common]], axis=1)
        X = F[head["features"]].to_numpy(dtype=np.float64)
        if not np.isfinite(X).all():
            _v43_save("skipped", reason="non-finite PB-115 features; v8 submission preserved")
            return

        texts = [str(text_by_id.get(tid, "")) for tid in common]
        if len(texts) < head["k_groups"]:
            _v43_save("skipped", reason="fewer rows than k=100; v8 submission preserved")
            return
        groups = _v43_groups(texts, int(head["k_groups"]))
        Xc = X.copy()
        for g in groups:
            if len(g) >= 2:
                Xc[g] -= Xc[g].mean(0, keepdims=True)
        if not np.isfinite(Xc).all():
            _v43_save("skipped", reason="non-finite centred features; v8 submission preserved")
            return
        p = _v43_proba(head, Xc)
        if not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1.0, atol=1e-4):
            _v43_save("skipped", reason="invalid family probabilities; v8 submission preserved")
            return
        lp = np.log(np.clip(p, 1e-12, 1.0))
        cd = float(head["deployment"]["clip_delta"])
        delta = np.clip(lp - lp.mean(axis=1, keepdims=True), -cd, cd)

        n = len(sub)
        base = np.full((n, 18), -np.log(18.0))
        if Path(FINAL_LOGITS).exists():
            with np.load(FINAL_LOGITS, allow_pickle=False) as z:
                if all(k in z for k in ("ids", "labels", "logits")):
                    lids = [str(x) for x in z["ids"]]
                    labels = [str(x) for x in z["labels"]]
                    zz = np.asarray(z["logits"], dtype=np.float64)
                    if (lids == sub_ids and sorted(labels) == sorted(classes)
                            and zz.shape == (n, 18)):
                        e = np.exp(zz - zz.max(axis=1, keepdims=True))
                        base = np.log(np.clip(e / e.sum(axis=1, keepdims=True), 1e-12, 1.0))
                        base = base[:, [labels.index(c) for c in classes]]
        cur = [str(x) for x in sub.model.astype(str)]
        if any(c not in classes for c in cur):
            _v43_save("skipped", reason="submission labels outside head classes")
            return
        cur_idx = np.array([classes.index(c) for c in cur])
        rows = np.arange(n)
        base[rows, cur_idx] = np.maximum(base[rows, cur_idx], base.max(axis=1)) + 0.5
        pos = {tid: i for i, tid in enumerate(sub_ids)}
        full_delta = np.zeros((n, 18), dtype=np.float64)
        mapped = 0
        for k, tid in enumerate(common):
            if tid in pos:
                full_delta[pos[tid]] = delta[k]
                mapped += 1
        if mapped < 50:
            _v43_save("skipped", reason=f"only {mapped} ids mapped to submission")
            return
        adj = base + float(head["deployment"]["blend_weight"]) * full_delta
        new = np.asarray(classes)[adj.argmax(axis=1)]
        changed = int((new != sub.model.to_numpy()).sum())
        limit = float(head["deployment"]["max_changed"]) * n
        if changed > limit:
            _v43_save("error_sanity", mapped=mapped, changed=changed, limit=limit,
                      reason="bounded delta guard failed; v8 submission preserved")
            return
        sub["model"] = new
        sub.to_parquet(OUT, index=False)
        _v43_save("applied", mapped=mapped, changed=changed, n=n,
                  n_groups=len(groups), weight=head["deployment"]["blend_weight"])
    except Exception as exc:
        _v43_save("skipped", reason=f"{type(exc).__name__}: {exc}",
                  note="v8 submission preserved")


_v43_apply()
'''


def main() -> int:
    """Write the new notebook and run structural/privacy/syntax verification."""
    src = json.loads(SRC.read_text(encoding="utf-8"))
    cells = copy.deepcopy(src["cells"])
    if len(cells) != 38 or cells[36]["cell_type"] != "code":
        raise RuntimeError("unexpected v42 notebook shape")
    apex_before = [json.dumps(c, sort_keys=True) for c in cells[:34]]

    cells[36] = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": CODE_CELL.splitlines(keepends=True),
    }
    doc = {
        "cell_type": "markdown",
        "metadata": {},
        "source": DOC_CELL.splitlines(keepends=True),
    }
    cells.insert(36, doc)  # doc before the new deployment code cell

    out = dict(src)
    out["cells"] = cells
    DST.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    # --- verification -------------------------------------------------------
    nb = json.loads(DST.read_text(encoding="utf-8"))
    assert [json.dumps(c, sort_keys=True) for c in nb["cells"][:34]] == apex_before
    assert nb["cells"][35] == src["cells"][35]
    assert nb["cells"][38] == src["cells"][37]
    assert len(nb["cells"]) == 39
    code_hash = notebook_code_hash(DST)
    known = {}
    for f in sorted((ROOT / "nbs").glob("*.ipynb")):
        if f.name != DST.name:
            known[f.name] = notebook_code_hash(f)
    assert code_hash not in known.values(), "code hash collides with existing notebook"

    pii_hits = []
    parsed_plain = 0
    skipped_magic = 0
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src_code = "".join(cell["source"])
        for pat, label in PII_PATTERNS:
            m = pat.search(src_code)
            if m:
                pii_hits.append((i, label, m.group()))
        # IPython %%writefile / !pip cells are not plain Python; the new v43
        # deployment cell (index 37) and all other plain code cells are parsed.
        if src_code.lstrip().startswith(("%", "!")):
            skipped_magic += 1
            continue
        ast.parse(src_code)
        parsed_plain += 1
    assert not pii_hits, f"PII in code cells: {pii_hits}"

    code_lines = [
        line
        for cell in nb["cells"] if cell["cell_type"] == "code"
        for line in "".join(cell["source"]).splitlines()
    ]
    size = DST.stat().st_size
    assert size < 300_000, f"notebook too large: {size} bytes"
    meta = json.loads((ROOT / "nbs" / "kernel-metadata.json").read_text())
    assert meta["title"] == "Name That LLM"

    report = {
        "notebook": str(DST),
        "bytes": size,
        "cells": len(nb["cells"]),
        "code_sha256": code_hash,
        "pexisting_hashes": {k: v[:12] for k, v in known.items()},
        "apex_v8_cells_0_33_verbatim": True,
        "pii_hits_in_code_cells": pii_hits,
        "plain_code_cells_ast_parsed": parsed_plain,
        "ipython_magic_cells_skipped": skipped_magic,
        "new_code_cell_index": 37,
        "new_code_cell_ast_parse": True,
        "max_source_line": max(len(x) for x in code_lines),
        "metadata_title": meta["title"],
        "head": str(ROOT / "nbs" / "famspec_center_deploy_head.json"),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
