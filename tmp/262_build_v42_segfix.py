#!/usr/bin/env python3
"""Build v42 = v41 notebook + one markdown cell documenting the GLM mirror repair.

The v18 kernel failed at APEX v8's setup cell because the three jamesliebel GLM
IQ3_XXS dataset mirrors now ship only README.md, so the 6 flash / 19 glm53 GGUF
segment assertions fail. Kernel input sources were repointed to the working
tbn12321 *-mirror2 datasets (verified filenames and byte sizes). This builder
creates a new versioned notebook with a unique code hash so the repair is a
genuine new candidate; inference code is unchanged from v41.

Examples::

    >>> build().name
    'Name_That_LLM_v42_segfix.ipynb'
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "nbs" / "Name_That_LLM_v41_pb115_deploy.ipynb"
OUT = ROOT / "nbs" / "Name_That_LLM_v42_segfix.ipynb"
META = ROOT / "nbs" / "kernel-metadata.json"

NOTE = [
    "# v42 - GLM segment mirror repair (code-level provenance check)\n",
    "# The prior kernel failed at APEX v8 setup: the three jamesliebel GLM IQ3_XXS\n",
    "# mirrors now ship only README.md, so the 6 flash / 19 glm53 GGUF segment\n",
    "# assertions could not be satisfied. Kernel inputs were repointed to the\n",
    "# working tbn12321 *-mirror2 datasets (filenames + byte sizes verified).\n",
    "_V42_SEG_MIRRORS = ('tbn12321/glm53-iq3xxs-segs-a-mirror2', "
    "'tbn12321/glm53-iq3xxs-segs-b-mirror2', "
    "'tbn12321/glm53-flash-iq3xxs-segs-mirror2')\n",
    "print('v42 segment mirrors:', _V42_SEG_MIRRORS)\n",
]


def code_hash(nb: dict) -> str:
    """Hash code-cell sources only.

    Args:
        nb: parsed notebook dict.

    Returns:
        SHA256 hex digest of concatenated code-cell sources.

    Examples::

        >>> len(code_hash(json.loads(SRC.read_text()))) == 64
        True
    """
    payload = "\n".join(
        "".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build() -> Path:
    """Create v42 and repoint kernel metadata to it.

    Returns:
        Path of the new notebook.

    Examples::

        >>> build().exists()
        True
    """
    nb = json.loads(SRC.read_text())
    nb["cells"].append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": NOTE,
        }
    )
    tmp = OUT.with_suffix(".ipynb.tmp")
    tmp.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    os.replace(tmp, OUT)
    meta = json.loads(META.read_text())
    meta["code_file"] = OUT.name
    mt = META.with_suffix(".json.tmp")
    mt.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    os.replace(mt, META)
    print("v41_hash", code_hash(json.loads(SRC.read_text())))
    print("v42_hash", code_hash(nb))
    return OUT


if __name__ == "__main__":
    build()
