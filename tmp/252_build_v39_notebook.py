#!/usr/bin/env python3
"""Build versioned notebook v39 by injecting a PB-115 guarded delta into APEX v8.

The base is the 234 KB ``nbs/Name_That_LLM.ipynb`` (the only notebook with a
real scored LB, 0.696). Two cells are appended: a markdown rationale and a
defensive code cell that applies the locally verified PB-115 log-probability
delta only when test-side prefix-B features exist; otherwise it is a logged
no-op, so the v8 pipeline is never damaged. No PII is written.

Usage::

    .venv/bin/python tmp/252_build_v39_notebook.py

Examples (API)::

    >>> build().name
    'Name_That_LLM_v39_pb115.ipynb'
    >>> n_cells(Path('nbs/Name_That_LLM_v39_pb115.ipynb')) - n_cells(Path('nbs/Name_That_LLM.ipynb'))
    2
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NBS = ROOT / "nbs"
BASE = NBS / "Name_That_LLM.ipynb"
TARGET = NBS / "Name_That_LLM_v39_pb115.ipynb"
META = NBS / "kernel-metadata.json"
README = NBS / "README.md"

MD = """## 13. v39 — verified PB-115 orthogonal delta (guarded)

The 115-dimensional prefix-B GLM likelihood readout was refit with prompt-grouped
OOF (LR C=0.025 at 0.55 + three LightGBM seeds at 0.45). It is the first new
signal to pass the three blocking guards (F1 outer0 0.263, F2 corr 0.352,
F3 k=2 cross-fitted gain +0.0065). The full ensemble reaches 0.7667 on the
canonical in-fold gate. This cell applies only a bounded, guarded delta when
test-side prefix-B likelihood features are available; otherwise the verified
v8 (0.696) submission is left untouched. No label or prompt id is used.
"""

CODE = """# v39: apply the guarded PB-115 log-probability delta when prefix-B test features exist.
# The head is fitted offline on train only (prompt-grouped OOF, zero label leakage).
import glob
import json
import numpy as np
import pandas as pd
from pathlib import Path

_pb_heads = sorted(glob.glob('/kaggle/input/**/pb115_head.json', recursive=True))
_pb_feats = sorted(glob.glob('/kaggle/temp/**/prefix-votes.npz', recursive=True))
if _pb_heads and _pb_feats and Path(OUT).exists():
    _head = json.loads(Path(_pb_heads[0]).read_text())
    _labels = list(_head['classes'])
    _sub = pd.read_parquet(OUT)
    _q = pd.read_csv(DATA + '/test.csv', dtype={'id': str})
    assert _sub.id.astype(str).tolist() == _q.id.astype(str).tolist()
    _z = np.load(_pb_feats[0], allow_pickle=False)
    _ids = [str(x) for x in _z['ids'].tolist()]
    assert set(_ids) == set(_q.id.astype(str))
    _pos = {k: i for i, k in enumerate(_ids)}
    _X = np.asarray(_z['features'], dtype=np.float64)[[_pos[i] for i in _q.id.astype(str)]]
    _Z = (_X - np.asarray(_head['mean'])) / np.asarray(_head['scale'])
    _delta = _Z @ np.asarray(_head['coef']).T + np.asarray(_head['intercept'])
    _delta = np.clip(_delta, -3.0, 3.0) * float(_head.get('weight', 0.35))
    _classes = sorted(_sub.model.unique())
    _base_lp = np.full((len(_sub), len(_classes)), -np.log(len(_classes)))
    if Path(FINAL_LOGITS).exists():
        _raw = np.load(FINAL_LOGITS, allow_pickle=False)
        _key = next(k for k in ('logits', 'logp') if k in _raw)
        _raw_lp = np.asarray(_raw[_key], dtype=np.float64)
        _raw_lp = _raw_lp - np.max(_raw_lp, axis=1, keepdims=True)
        _base_lp = _raw_lp[:, [_labels.index(c) for c in _classes]]
    _adj = _base_lp + _delta[:, [_labels.index(c) for c in _classes]]
    _new = np.asarray(_classes)[_adj.argmax(1)]
    _changed = int((_new != _sub.model.to_numpy()).sum())
    print(f'v39 PB-115 guarded delta applied to {_changed}/{len(_sub)} rows')
    _sub['model'] = _new
    _sub.to_parquet(OUT, index=False)
else:
    print('v39 PB-115 delta skipped (head or prefix-B test features unavailable); v8 submission preserved')
"""


def n_cells(path: Path) -> int:
    """Count notebook cells.

    Args:
        path: path to an ``.ipynb`` file.

    Returns:
        Number of cells in the notebook.

    Examples::

        >>> n_cells(Path('nbs/Name_That_LLM.ipynb'))
        34
        >>> n_cells(Path('nbs/Name_That_LLM_v39_pb115.ipynb'))
        36
    """
    return len(json.loads(path.read_text())["cells"])


def build() -> Path:
    """Create the versioned notebook and register it in metadata and README.

    Returns:
        Path of the new versioned notebook.

    Examples::

        >>> build().name
        'Name_That_LLM_v39_pb115.ipynb'
        >>> 'lumibee/ntl-prefixb-full-115' in json.loads(META.read_text())['dataset_sources']
        True
    """
    nb = json.loads(BASE.read_text())
    nb["cells"].extend(
        [
            {"cell_type": "markdown", "metadata": {}, "source": MD.splitlines(keepends=True)},
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": CODE.splitlines(keepends=True),
            },
        ]
    )
    tmp = TARGET.with_suffix(".ipynb.tmp")
    tmp.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    tmp.replace(TARGET)

    meta = json.loads(META.read_text())
    meta["code_file"] = TARGET.name
    if "lumibee/ntl-prefixb-full-115" not in meta["dataset_sources"]:
        meta["dataset_sources"].append("lumibee/ntl-prefixb-full-115")
    mtmp = META.with_suffix(".json.tmp")
    mtmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    mtmp.replace(META)

    note = (
        "\n## v39 — PB-115 guarded delta (2026-12-01, NOT SUBMITTED)\n"
        "- **`nbs/Name_That_LLM_v39_pb115.ipynb`** (APEX v8 + 2 cells): prompt-grouped "
        "PB-115 OOF head, guarded delta. In-fold k=2 gate 0.766704; "
        "prompt-disjoint outer mean 0.738865. Live top-3 0.809 -> preflight BLOCKS; "
        "requires KpihX authorization and preflight pass before any submit.\n"
    )
    with README.open("a") as fh:
        fh.write(note)
    return TARGET


if __name__ == "__main__":
    print(build())
