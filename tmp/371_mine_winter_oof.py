#!/usr/bin/env python3
"""Mine every fold-held OOF matrix from a HuggingFace checkpoint repo.

The target repo publishes per-experiment ``oof_*_5fold.npy`` and
``oof_standalone18.npy`` artifacts. This script lists the repo, downloads the
candidate matrices into a versioned input directory, validates their shape and
finiteness, runs the canonical k=2 guard on each, and writes a single summary.

Examples:
    >>> candidates(["a/oof_probs_5fold.npy", "b/head.pt"])  # doctest: +SKIP
    ["a/oof_probs_5fold.npy"]
    >>> main()  # doctest: +SKIP
    writes assets/outputs/winter_oof_mine_meta.json
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "outputs"
DEST = ROOT / "assets" / "inputs" / "winter_checkpoints"
REPO = "winterandchaiyun/ntl-colab-checkpoints"
API = f"https://huggingface.co/api/models/{REPO}"
RESOLVE = f"https://huggingface.co/{REPO}/resolve/main/"
SESSION = requests.Session()
SESSION.trust_env = False  # the ambient local proxy is dead; go direct


def candidates(files: list[str]) -> list[str]:
    """Select repo files that plausibly hold a (2699, 18) OOF matrix.

    Args:
        files: Repository-relative file names from the HF API.

    Returns:
        Sorted list of candidate ``.npy`` paths.

    Examples:
        >>> candidates(["exp/oof_probs_5fold.npy", "exp/head.pt"])
        ['exp/oof_probs_5fold.npy']
        >>> candidates([])
        []
    """
    out = []
    for name in files:
        low = name.lower()
        if not low.endswith(".npy"):
            continue
        if "5fold" in low or "standalone18" in low or "oof_gate" in low:
            out.append(name)
    return sorted(out)


def download(name: str) -> Path:
    """Download one repo file atomically into the versioned input directory.

    Args:
        name: Repository-relative file name.

    Returns:
        Local path of the downloaded file.

    Examples:
        >>> download("exp/oof_probs_5fold.npy").name  # doctest: +SKIP
        'oof_probs_5fold.npy'
    """
    dest = DEST / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = SESSION.get(RESOLVE + name, timeout=120)
    r.raise_for_status()
    tmp = Path(str(dest) + ".tmp")
    tmp.write_bytes(r.content)
    tmp.replace(dest)
    return dest


def gate(path: Path, name: str) -> dict:
    """Run the canonical gate on one candidate matrix.

    Args:
        path: Local ``.npy`` path holding a (2699, 18) matrix.
        name: Short guard label.

    Returns:
        Parsed guard dict, or an ``{"error": ...}`` dict on failure.

    Examples:
        >>> gate(Path("/nonexistent.npy"), "x")["error"][:20]  # doctest: +SKIP
        'expected finite'
    """
    a = np.load(path)
    if a.shape != (2699, 18) or not np.isfinite(a).all():
        return {"file": str(path), "error": f"bad shape/finite: {a.shape}"}
    env = dict(os.environ)
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
              "ALL_PROXY", "REQUESTS_CA_BUNDLE", "SSL_CERT_FILE", "CURL_CA_BUNDLE"):
        env.pop(k, None)
    env["OMP_NUM_THREADS"] = "1"
    outp = OUT / f"gate_winter_{name}.json"
    cp = subprocess.run(
        [str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/canonical_gate.py"),
         "--signal", str(path), "--name", name, "--out", str(outp)],
        capture_output=True, text=True, env=env, timeout=300,
    )
    if cp.returncode != 0:
        return {"file": str(path), "error": cp.stderr[-500:]}
    return json.loads(outp.read_text()).get("guard", {"file": str(path), "error": "no guard"})


def main() -> None:
    """List, download, validate and gate all candidate matrices, then summarise.

    Args:
        None.

    Returns:
        None; writes ``assets/outputs/winter_oof_mine_meta.json`` atomically.
    """
    listing = SESSION.get(API, timeout=60).json()
    names = candidates([x["rfilename"] for x in listing.get("siblings", [])])
    print(f"candidates={len(names)}", flush=True)
    results = []
    for name in names:
        short = Path(name).stem.replace("oof_", "").replace("_5fold", "")
        exp = name.split("/")[0]
        label = f"{exp[:22]}_{short}"[:48]
        try:
            p = download(name)
            g = gate(p, label)
            g["source"] = name
            print(f"{label}: {g.get('outer0')} / {g.get('corr')} / {g.get('gain')} / pass={g.get('all_guards_pass')}", flush=True)
        except Exception as exc:  # noqa: BLE001 - audit every candidate, never abort the sweep
            g = {"source": name, "error": repr(exc)}
            print(f"{label}: ERROR {exc}", flush=True)
        results.append(g)
    meta = {"repo": REPO, "count": len(results), "results": results}
    tmp = Path(str(OUT / "winter_oof_mine_meta.json") + ".tmp")
    tmp.write_text(json.dumps(meta, indent=2))
    tmp.replace(OUT / "winter_oof_mine_meta.json")
    passes = [r for r in results if r.get("all_guards_pass")]
    print(f"DONE count={len(results)} passes={len(passes)}", flush=True)


if __name__ == "__main__":
    main()
