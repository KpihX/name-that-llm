#!/usr/bin/env python3
"""Embed the fitted centered-famspec head into v43 so it deploys on Kaggle.

The peer-built v43 loads the head via ``/kaggle/input/**`` glob, but the JSON is
not attached as a Kaggle dataset source, so the rule would silently no-op. This
script embeds the 59 KB envelope directly in the deployment cell (well under
Kaggle's per-cell limit; the earlier 2.7 MB base64 cell that failed was ~45x
larger) and keeps the external-file path as a fallback. It then recomputes the
code hash and re-runs preflight.

Examples::

    >>> import importlib.util  # doctest: +SKIP
    >>> spec = importlib.util.spec_from_file_location('e', 'tmp/385_embed_v43_head.py')  # doctest: +SKIP
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "nbs" / "Name_That_LLM_v43_famspec_center.ipynb"
HEAD = ROOT / "nbs" / "famspec_center_deploy_head.json"


def main() -> None:
    """Embed the head, persist the notebook atomically, and re-run preflight.

    Examples::

        >>> main()  # doctest: +SKIP
    """
    nb = json.loads(NB.read_text(encoding="utf-8"))
    head_text = HEAD.read_text(encoding="utf-8")
    env = json.loads(head_text)
    if env.get("format") != "famspec-center-deploy-head-v1":
        raise RuntimeError("unexpected head envelope")
    idx = next(
        i
        for i, c in enumerate(nb["cells"])
        if c["cell_type"] == "code" and "_V43_HEAD_FILE" in "".join(c.get("source", []))
    )
    src = "".join(nb["cells"][idx]["source"])
    marker = '_V43_HEAD_FILE = "famspec_center_deploy_head.json"'
    if marker not in src:
        raise RuntimeError("head-file marker missing")
    embedded = f'_V43_EMBEDDED_HEAD = {head_text!r}\n'
    src = src.replace(marker, marker + "\n" + embedded, 1)
    load_marker = "def _v43_load_head():"
    if load_marker in src:
        insert = (
            "def _v43_load_head():\n"
            '    """Prefer the embedded envelope; fall back to an external file."""\n'
            "    try:\n"
            "        env = json.loads(_V43_EMBEDDED_HEAD)\n"
            '        if env.get("format") == "famspec-center-deploy-head-v1":\n'
            "            return env\n"
            "    except (ValueError, TypeError):\n"
            "        pass\n"
        )
        src = src.replace(load_marker, insert, 1)
    nb["cells"][idx]["source"] = src.splitlines(keepends=True)
    t = NB.with_suffix(".ipynb.tmp")
    t.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    t.replace(NB)
    print(f"EMBEDDED {len(head_text)} chars into cell {idx}", flush=True)

    sys.path.insert(0, str(ROOT / "scripts"))
    import preflight_kaggle as pf  # noqa: E402

    h = pf.notebook_code_hash(NB)
    print(f"CODE_HASH {h}", flush=True)
    cmd = [
        str(ROOT / ".venv" / "bin" / "python"),
        "scripts/preflight_kaggle.py",
        "--notebook",
        str(NB.relative_to(ROOT)),
        "--cv-score",
        "0.754111",
        "--tier",
        "calibration",
        "--action",
        "submit",
    ]
    env2 = {
        k: v
        for k, v in os.environ.items()
        if k not in {
            "SSL_CERT_FILE",
            "REQUESTS_CA_BUNDLE",
            "CURL_CA_BUNDLE",
            "HTTPS_PROXY",
            "HTTP_PROXY",
            "https_proxy",
            "http_proxy",
            "ALL_PROXY",
        }
    }
    env2["OMP_NUM_THREADS"] = "1"
    r = subprocess.run(cmd, cwd=ROOT, env=env2, capture_output=True, text=True, timeout=180)
    print("PREFLIGHT_RC", r.returncode, flush=True)
    print((r.stdout + r.stderr)[-2500:], flush=True)


if __name__ == "__main__":
    main()
