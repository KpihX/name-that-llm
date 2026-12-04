#!/usr/bin/env python3
"""Build v41 = APEX v8 + v40 appended cells, head moved OUT of the notebook.

Root cause fixed: `kaggle kernels push -p nbs -t 5000` returned 400 Bad Request
kernels.SaveKernel for v40 (2.9 MB notebook, one 2.688M-char base64 cell). v41
keeps the 234 KB APEX v8 base and the three appended cells, but the fitted
PB-115 head is shipped as `nbs/pb115_deploy_head.json` (2.6 MB data file) and
located at runtime via glob('/kaggle/input/**/...') plus the kernel working dir.

Light JSON/Python only. No push, no submit, no ledger changes.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V8 = ROOT / "nbs" / "Name_That_LLM.ipynb"
V40 = ROOT / "nbs" / "Name_That_LLM_v40_pb115_deploy.ipynb"
PUBLIC = ROOT / "tmp" / "pubnb_ozertuu_gate" / "0-730-residual-sibling-gating-pb115-hybrid.ipynb"
HEAD_SRC = ROOT / "assets" / "outputs" / "pb115_deploy_head.json"
HEAD_DST = ROOT / "nbs" / "pb115_deploy_head.json"
OUT = ROOT / "nbs" / "Name_That_LLM_v41_pb115_deploy.ipynb"
META = ROOT / "assets" / "outputs" / "v41_build_meta.json"
META_FILE = ROOT / "nbs" / "kernel-metadata.json"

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


LOADER = '''_V40_HEAD_FILE = 'pb115_deploy_head.json'


def _v40_load_head():
    """Locate the separately shipped fitted head (Kaggle input mounts or working dir)."""
    paths = [Path(_V40_HEAD_FILE), Path('/kaggle/working') / _V40_HEAD_FILE]
    paths += [Path(p) for p in glob.glob('/kaggle/input/**/' + _V40_HEAD_FILE, recursive=True)]
    paths += [Path(p) for p in glob.glob('/kaggle/working/**/' + _V40_HEAD_FILE, recursive=True)]
    for p in paths:
        if not p.exists():
            continue
        try:
            env = json.loads(p.read_text())
            if env.get('format') == 'pb115-deploy-head-envelope-v1':
                return json.loads(lzma.decompress(base64.b64decode(env['payload_b64_xz'])))
        except Exception:
            continue
    return None'''


def main() -> int:
    v8 = json.loads(V8.read_text(encoding="utf-8"))
    v40 = json.loads(V40.read_text(encoding="utf-8"))
    public = json.loads(PUBLIC.read_text(encoding="utf-8"))
    assert len(v8["cells"]) == 34 and len(v40["cells"]) == 37

    token_module = "".join(public["cells"][30]["source"])
    assert token_module.startswith("%%writefile /kaggle/temp/v1/v1_token_features.py")
    assert "def extract_paired_score_features(flash_npz_path, glm53_npz_path)" in token_module
    assert "".join(v40["cells"][35]["source"]) == token_module

    md = "".join(v40["cells"][34]["source"])
    md = md.replace(
        "## 13. v40 — genuine PB-115 deployment (bounded delta)",
        "## 13. v41 — genuine PB-115 deployment (bounded delta, external head)",
    )
    md = md.replace(
        "the fitted head embedded as base64",
        "the fitted head from the separately shipped `pb115_deploy_head.json` data file",
    )
    assert "external head" in md and "embedded as base64" not in md

    deploy = "".join(v40["cells"][36]["source"])
    assert '_V40_HEAD_B64 = "' in deploy and len(deploy) > 2_000_000
    deploy = deploy.replace(
        "import base64\nimport json\n", "import base64\nimport glob\nimport json\n", 1
    )
    deploy, n = re.subn(r'^_V40_HEAD_B64 = ".*"$', LOADER, deploy, count=1, flags=re.M)
    assert n == 1, n
    old = "        head = json.loads(lzma.decompress(base64.b64decode(_V40_HEAD_B64)))"
    new = (
        "        head = _v40_load_head()\n"
        "        if head is None:\n"
        "            _v40_save('skipped', reason='fitted PB-115 head data file not found; "
        "v8 submission preserved')\n"
        "            return"
    )
    assert old in deploy
    deploy = deploy.replace(old, new, 1)
    assert "_V40_HEAD_B64" not in deploy and len(deploy) < 20_000
    import ast

    ast.parse(deploy)

    nb = json.loads(json.dumps(v8))
    nb["cells"].append(
        {"cell_type": "markdown", "metadata": {}, "source": md.splitlines(keepends=True)}
    )
    nb["cells"].append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": token_module.splitlines(keepends=True),
        }
    )
    nb["cells"].append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": deploy.splitlines(keepends=True),
        }
    )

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
    h41 = code_hash(nb)
    old_hashes = {
        "v8": code_hash(v8),
        "v39": code_hash(json.loads((ROOT / "nbs" / "Name_That_LLM_v39_pb115.ipynb").read_text())),
        "v40": code_hash(v40),
    }
    assert h41 not in old_hashes.values()

    # Separate head data file (copy, no in-notebook payload).
    HEAD_DST.write_bytes(HEAD_SRC.read_bytes())
    assert HEAD_DST.stat().st_size == HEAD_SRC.stat().st_size

    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(OUT)
    assert OUT.stat().st_size < 300 * 1024, OUT.stat().st_size

    # kernel-metadata.json: only code_file changes (explicit operator request).
    meta_raw = META_FILE.read_text(encoding="utf-8")
    assert '"code_file": "Name_That_LLM_v40_pb115_deploy.ipynb"' in meta_raw
    meta_json = json.loads(meta_raw)
    meta_json["code_file"] = OUT.name
    tmp_meta = META_FILE.with_name(META_FILE.name + ".tmp")
    tmp_meta.write_text(json.dumps(meta_json, indent=2) + "\n", encoding="utf-8")
    tmp_meta.replace(META_FILE)

    build_meta = {
        "notebook": str(OUT.relative_to(ROOT)),
        "base": "nbs/Name_That_LLM.ipynb (APEX v8, 234 KB, 34 cells, LB 0.696)",
        "base_cells_preserved": 34,
        "appended_cells": 3,
        "n_cells": len(nb["cells"]),
        "code_sha256": h41,
        "prior_hashes": old_hashes,
        "unique_hash": h41 not in old_hashes.values(),
        "notebook_bytes": OUT.stat().st_size,
        "notebook_under_300KB": OUT.stat().st_size < 300 * 1024,
        "head_data_file": str(HEAD_DST.relative_to(ROOT)),
        "head_data_bytes": HEAD_DST.stat().st_size,
        "head_sha256": hashlib.sha256(HEAD_DST.read_bytes()).hexdigest(),
        "head_payload_b64_chars": len(json.loads(HEAD_SRC.read_text())["payload_b64_xz"]),
        "paired_module_sha256": hashlib.sha256(token_module.encode()).hexdigest(),
        "pii_hits": pii_hits,
        "kernel_metadata": {
            "code_file": OUT.name,
            "title": meta_json["title"],
            "modified_field": "code_file only (v40 -> v41); explicit operator request",
        },
        "push_400_root_cause": {
            "command": "kaggle kernels push -p nbs -t 5000",
            "result": "400 Bad Request kernels.SaveKernel",
            "cause": "v40 notebook 2,944,223 B with a single 2,688,248-char base64 head cell; "
            "Kaggle kernel-source save rejected the oversized notebook/cell",
            "fix": "v41 keeps the notebook ~245 KB and ships the 2.6 MB head as a separate "
            "nbs/pb115_deploy_head.json data file, located at runtime by glob over "
            "/kaggle/input/** and /kaggle/working/** plus cwd",
            "operator_context": "operator pointed code_file at v40, re-read live Top-3 0.810 "
            "at 17:54Z; no scored v40 submission exists",
        },
        "deployment": "option (a) unchanged: bounded delta, max_changed=0.25, no-op on any failure",
        "cv_score": 0.766704,
        "tier": "calibration",
        "status": "candidate NOT pushed / NOT submitted",
        "no_push_no_submit": True,
    }
    tmp_meta2 = META.with_name(META.name + ".tmp")
    tmp_meta2.write_text(json.dumps(build_meta, indent=2) + "\n", encoding="utf-8")
    tmp_meta2.replace(META)
    print(
        json.dumps(
            {
                k: v
                for k, v in build_meta.items()
                if k not in ("push_400_root_cause", "prior_hashes")
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
