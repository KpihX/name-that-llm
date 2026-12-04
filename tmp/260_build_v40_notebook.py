#!/usr/bin/env python3
"""Build nbs/Name_That_LLM_v40_pb115_deploy.ipynb = APEX v8 + genuine PB-115 deploy.

APEX v8 (234 KB, 34 cells, LB 0.696) is preserved byte-for-byte in cells 0-33.
Three appended cells: (1) write the public paired-token module verbatim, (2) a
markdown note, (3) the bounded PB-115 delta that recomputes all 115 features
from the scores npz written by run_pipeline.py and applies the fitted head
embedded as base64.  No Kaggle-only asset file, no edits to kernel-metadata.json.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V8 = ROOT / "nbs" / "Name_That_LLM.ipynb"
V39 = ROOT / "nbs" / "Name_That_LLM_v39_pb115.ipynb"
PUBLIC = ROOT / "tmp" / "pubnb_ozertuu_gate" / "0-730-residual-sibling-gating-pb115-hybrid.ipynb"
HEAD = ROOT / "assets" / "outputs" / "pb115_deploy_head.json"
OUT = ROOT / "nbs" / "Name_That_LLM_v40_pb115_deploy.ipynb"
META = ROOT / "assets" / "outputs" / "v40_build_meta.json"

PII = (
    (re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"), "email"),
    (re.compile(r"/(?:home|users)/[A-Za-z0-9._\-]+"), "home path"),
    (re.compile(r"KπX|KPIX|Kpix|kpihx"), "operator spelling"),
)


def code_hash(nb: dict) -> str:
    payload = "\n".join(
        "".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code_cell(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


DEPLOY = r"""# ---- v40: genuine PB-115 deployment (APEX v8 pipeline left intact) ----
# Recomputes all 115 likelihood features from the V1 scores npz files and applies
# the fitted head embedded below. Any missing asset / exception leaves the v8
# (or post-V1) submission untouched, exactly like v1_stage's fail-open behavior.
import base64
import json
import lzma
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_V40_HEAD_B64 = "__HEAD_B64__"
_V40_REPORT = Path(V1_OUT) / 'v40_report.json'


def _v40_save(status, **kw):
    rep = dict(status=status, **kw)
    _V40_REPORT.write_text(json.dumps(rep, indent=1))
    print('v40 PB-115', json.dumps(rep), flush=True)


def _v40_apply():
    if not (V1_ENABLED and not FAST_COMMIT):
        _v40_save('skipped', reason='V1 disabled or FAST_COMMIT')
        return
    if not Path(OUT).exists():
        _v40_save('skipped', reason='submission missing')
        return
    fp = Path(V1_OUT) / 'flash_scores.npz'
    gp = Path(V1_OUT) / 'glm53_scores.npz'
    if not (fp.exists() and gp.exists()):
        _v40_save('skipped', reason='flash/glm53 scores npz missing; v8 submission preserved')
        return
    try:
        head = json.loads(lzma.decompress(base64.b64decode(_V40_HEAD_B64)))
        sys.path.insert(0, str(V1_DIR))
        import features as v1_features
        import v1_token_features
        import lightgbm as lgb

        sub = pd.read_parquet(OUT)
        sub_ids = [str(x) for x in sub.id.astype(str)]
        test = pd.read_csv(V1_TEST_CSV, dtype={'id': str})
        test['text'] = test.text.fillna('').astype(str)
        text_by_id = dict(zip(test.id.astype(str), test.text))

        def _single(npz):
            with np.load(npz, allow_pickle=False) as z:
                ids = [str(x) for x in z['ids']]
                off = np.asarray(z['offsets'])
                sc = np.asarray(z['scores'])
            vals = [sc[off[i]:off[i + 1]] for i in range(len(ids))]
            frame = v1_features.text_features(vals, [text_by_id.get(i, '') for i in ids])
            frame.index = ids
            return frame

        flash = _single(fp)
        glm = _single(gp)
        paired = v1_token_features.extract_paired_score_features(str(fp), str(gp))
        common = [i for i in paired.index if i in flash.index and i in glm.index]
        if len(common) < 50:
            _v40_save('skipped', reason=f'only {len(common)} paired rows; v8 submission preserved')
            return

        F = pd.concat([flash.loc[common].add_prefix('flash:'),
                       glm.loc[common].add_prefix('glm53:')], axis=1)
        for col in head['diff_features']:
            F[f'd:{col}'] = F[f'flash:{col}'] - F[f'glm53:{col}']
        F = pd.concat([F, paired.loc[common]], axis=1)
        X = F[head['features']].to_numpy(dtype=np.float64)
        if not np.isfinite(X).all():
            _v40_save('skipped', reason='non-finite PB-115 features; v8 submission preserved')
            return

        classes = list(head['classes'])
        mean = np.asarray(head['scaler']['mean'], dtype=np.float64)
        scale = np.asarray(head['scaler']['scale'], dtype=np.float64)
        coef = np.asarray(head['lr']['coef'], dtype=np.float64)
        inter = np.asarray(head['lr']['intercept'], dtype=np.float64)
        z_lr = ((X - mean) / scale) @ coef.T + inter
        ez = np.exp(z_lr - z_lr.max(1, keepdims=True))
        p_lr = ez / ez.sum(1, keepdims=True)
        boosters = [lgb.Booster(model_str=lzma.decompress(base64.b64decode(s)).decode('utf-8'))
                    for s in head['lgb_b64_xz']]
        p_lgb = np.mean([b.predict(X) for b in boosters], axis=0)
        p = head['blend']['lr'] * p_lr + head['blend']['lgb'] * p_lgb
        lp = np.log(np.clip(p, 1e-12, 1.0))
        delta = np.clip(lp - lp.mean(1, keepdims=True),
                        -head['deployment']['clip_delta'], head['deployment']['clip_delta'])

        n = len(sub)
        base = np.full((n, 18), -np.log(18.0))
        if Path(FINAL_LOGITS).exists():
            with np.load(FINAL_LOGITS, allow_pickle=False) as z:
                if all(k in z for k in ('ids', 'labels', 'logits')):
                    lids = [str(x) for x in z['ids']]
                    labels = [str(x) for x in z['labels']]
                    zz = np.asarray(z['logits'], dtype=np.float64)
                    if lids == sub_ids and sorted(labels) == sorted(classes) and zz.shape == (n, 18):
                        e = np.exp(zz - zz.max(1, keepdims=True))
                        base = np.log(np.clip(e / e.sum(1, keepdims=True), 1e-12, 1.0))
                        base = base[:, [labels.index(c) for c in classes]]
        cur = [str(x) for x in sub.model.astype(str)]
        if any(c not in classes for c in cur):
            _v40_save('skipped', reason='submission labels outside head classes')
            return
        cur_idx = np.array([classes.index(c) for c in cur])
        rows = np.arange(n)
        base[rows, cur_idx] = np.maximum(base[rows, cur_idx], base.max(1)) + 0.5
        pos = {tid: i for i, tid in enumerate(sub_ids)}
        full_delta = np.zeros((n, 18), dtype=np.float64)
        mapped = 0
        for k, tid in enumerate(common):
            if tid in pos:
                full_delta[pos[tid]] = delta[k]
                mapped += 1
        if mapped < 50:
            _v40_save('skipped', reason=f'only {mapped} ids mapped to submission')
            return
        adj = base + head['deployment']['blend_weight'] * full_delta
        new = np.asarray(classes)[adj.argmax(1)]
        changed = int((new != sub.model.to_numpy()).sum())
        limit = head['deployment']['max_changed'] * n
        if changed > limit:
            _v40_save('error_sanity', mapped=mapped, changed=changed, limit=limit,
                      reason='bounded delta guard failed; v8 submission preserved')
            return
        sub['model'] = new
        sub.to_parquet(OUT, index=False)
        _v40_save('applied', mapped=mapped, changed=changed, n=len(sub),
                  n_boosters=len(boosters), weight=head['deployment']['blend_weight'])
    except Exception as exc:
        _v40_save('skipped', reason=f'{type(exc).__name__}: {exc}',
                  note='v8 submission preserved')


_v40_apply()
"""


def main() -> int:
    v8 = json.loads(V8.read_text(encoding="utf-8"))
    v39 = json.loads(V39.read_text(encoding="utf-8"))
    public = json.loads(PUBLIC.read_text(encoding="utf-8"))
    envelope = json.loads(HEAD.read_text(encoding="utf-8"))
    head_b64 = envelope["payload_b64_xz"]
    assert len(head_b64) <= 3 * 1024 * 1024, len(head_b64)

    token_module = "".join(public["cells"][30]["source"])
    assert token_module.startswith("%%writefile /kaggle/temp/v1/v1_token_features.py")
    assert "def extract_paired_score_features(flash_npz_path, glm53_npz_path)" in token_module

    nb = json.loads(json.dumps(v8))  # deep copy; cells 0-33 unchanged
    nb["cells"].append(
        md_cell(
            "## 13. v40 — genuine PB-115 deployment (bounded delta)\n\n"
            "APEX v8 is preserved verbatim. The V1 stage above still writes "
            "`/kaggle/working/v1/{flash,glm53}_scores.npz`; v40 recomputes the 24+24 "
            "single-model features with `features.text_features`, the 61 paired-token "
            "features with the public `v1_token_features.extract_paired_score_features`, "
            "assembles all 115 in `spec.json` order and applies the fitted head embedded "
            "as base64. The blend is bounded (`max_changed=0.25`); on any missing asset "
            "or exception the v8 submission is left untouched.\n"
        )
    )
    nb["cells"].append(code_cell(token_module))
    nb["cells"].append(code_cell(DEPLOY.replace("__HEAD_B64__", head_b64)))

    code = "\n".join(
        "".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"
    )
    pii_hits = []
    for i, c in enumerate(nb["cells"]):
        if c.get("cell_type") != "code":
            continue
        src = "".join(c.get("source", []))
        for pattern, label in PII:
            if pattern.search(src):
                pii_hits.append({"cell": i, "kind": label})
    assert not pii_hits, pii_hits
    h40, h8, h39 = code_hash(nb), code_hash(v8), code_hash(v39)
    assert h40 != h8 and h40 != h39

    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(OUT)

    meta = {
        "notebook": str(OUT.relative_to(ROOT)),
        "base": "nbs/Name_That_LLM.ipynb (APEX v8, 234 KB, 34 cells, LB 0.696)",
        "base_cells_preserved": 34,
        "appended_cells": 3,
        "n_cells": len(nb["cells"]),
        "code_sha256": h40,
        "v8_code_sha256": h8,
        "v39_code_sha256": h39,
        "unique_hash": h40 not in (h8, h39),
        "notebook_bytes": OUT.stat().st_size,
        "head_asset": "assets/outputs/pb115_deploy_head.json",
        "head_envelope_sha256": hashlib.sha256(
            json.dumps(envelope, separators=(",", ":")).encode()
        ).hexdigest(),
        "head_payload_b64_chars": len(head_b64),
        "paired_module_source": "tmp/pubnb_ozertuu_gate/0-730-residual-sibling-gating-pb115-hybrid.ipynb cell 30 (verbatim)",
        "paired_module_sha256": hashlib.sha256(token_module.encode()).hexdigest(),
        "pii_hits": pii_hits,
        "kernel_metadata": "UNCHANGED (belongs to in-flight v17); title 'Name That LLM' verified exact",
        "cv_score": 0.766704,
        "tier": "calibration",
        "status": "candidate NOT submitted; v17 submit must finish first",
        "v1_flag_gap": {
            "v8_v1_stage_flags": "--test-csv, --final-logits, --out, --report, --bin, --pipeline, "
            "--flash-segs, --glm53-segs, --model, --work, --outdir, "
            "--deadline-mono, --seq-batch, --ubatch-div + V1_COST fixed 100/100",
            "public_0_730_flags": "--pb115-dir, --hybrid-alpha 0.50, --max-cover 0.40 with "
            "V1_COST fixed 638.4/1325.7",
            "consequence": "v8's v1_stage.py never computes the PB-115 115-feature head; v8 LB 0.696. "
            "v40 does NOT rely on it: it recomputes features from the scores npz "
            "written by run_pipeline.py and applies the embedded fitted head.",
            "deployment": "option (a) — independent bounded delta; failure leaves v8 untouched",
        },
        "no_push_no_submit": True,
    }
    tmp_meta = META.with_name(META.name + ".tmp")
    tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    tmp_meta.replace(META)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("v1_flag_gap",)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
