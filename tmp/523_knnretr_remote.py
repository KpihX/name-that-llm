#!/usr/bin/env python3
"""exp523 — embedding-retrieval soft-label signal over the noisy novel pool.

REMOTE ONLY (campus GPU, scratch /tmp/ntl/knnretr/).  The local workstation is
orchestration-only.  No fine-tuning, no official labels in the lookup: every
official row is assigned a soft 18-way label distribution from the top-k nearest
NOVEL rows (cosine of mean-pooled Qwen3-Embedding-0.6B last hidden state).

Frozen pre-declaration: tmp/523_knnretr_predeclare.json (written before any
result).  Arms: raw = weighted one-hot of neighbour model labels; fam = weighted
family-uniform (6 families) distribution.  top-k in {5,20}, softmax neighbour
weights with T=0.05 over the selected top-k, float32 accumulation.

Atomic checkpoints: per-4096-row embedding fragments, per-fold OOF fragments,
and a DONE sentinel.  Re-dispatch resumes instead of recomputing.

Usage (remote, after staging)::

    HF_HOME=/tmp/ntl/hf /tmp/ntl/insttrip/venv/bin/python 523_knnretr_remote.py \
      --in /tmp/ntl/knnretr/in --out /tmp/ntl/knnretr/out \
      --model /tmp/ntl/insttrip/model --batch 16 --max-len 256 --temperature 0.05

Probe::

    ... 523_knnretr_remote.py --in ... --out .../probe --probe
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

CLASSES = [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
]
FAMILIES = {
    "claude": [c for c in CLASSES if c.startswith("claude-")],
    "gemini": [c for c in CLASSES if c.startswith("gemini-")],
    "glm": [c for c in CLASSES if c.startswith("glm-")],
    "gpt": [c for c in CLASSES if c.startswith("gpt-")],
    "kimi": [c for c in CLASSES if c.startswith("kimi-")],
    "qwen": [c for c in CLASSES if c.startswith("qwen")],
}
FAMILY_OF = {c: fam for fam, members in FAMILIES.items() for c in members}
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}
K = len(CLASSES)
VRAM_FRACTION = 0.80
FRAGMENT = 4096
QUERY_CHUNK = 256


def atomic_npy(path: Path, arr: np.ndarray) -> None:
    """Atomically persist a numpy array (temp file + os.replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.npy")
    with tmp.open("wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)


def atomic_json(path: Path, obj: dict[str, Any]) -> None:
    """Atomically persist a JSON object (temp file + os.replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.json")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def check_cuda() -> bool:
    if not torch.cuda.is_available():
        print("ERROR: CUDA unavailable; this job is remote-GPU-only", file=sys.stderr)
        return False
    torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
    return True


def tokenize_all(tok: Any, texts: list[str], max_length: int) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-length tokenisation, identical to tmp/517_multitask_family.py."""
    ids = np.zeros((len(texts), max_length), dtype=np.int32)
    mask = np.zeros((len(texts), max_length), dtype=np.int32)
    bs = 512
    for start in range(0, len(texts), bs):
        enc = tok(
            texts[start : start + bs],
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors="pt",
        )
        n = len(texts[start : start + bs])
        ids[start : start + n] = enc["input_ids"].numpy()
        mask[start : start + n] = enc["attention_mask"].numpy()
    return ids, mask


def pooled(model: Any, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool last_hidden_state over non-pad tokens (tmp/517 recipe)."""
    last = model(input_ids=ids, attention_mask=mask).last_hidden_state
    w = mask.unsqueeze(-1).to(last.dtype)
    return (last * w).sum(1) / w.sum(1).clamp(min=1.0)


def make_backbone(model_dir: Path, bf16: bool) -> Any:
    """Instantiate the encoder across transformers dtype/torch_dtype versions."""
    kw = {"dtype": torch.bfloat16 if bf16 else torch.float32}
    try:
        return AutoModel.from_pretrained(str(model_dir), **kw)
    except TypeError:
        kw = {"torch_dtype": torch.bfloat16 if bf16 else torch.float32}
        return AutoModel.from_pretrained(str(model_dir), **kw)


def embed_all(
    model: Any,
    ids: np.ndarray,
    mask: np.ndarray,
    out_dir: Path,
    tag: str,
    batch: int,
    bf16: bool,
    resume: bool,
) -> np.ndarray:
    """Embed all rows in atomic 4096-row fragments; resume skips existing fragments."""
    n = len(ids)
    hidden = int(model.config.hidden_size)
    parts: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, n, FRAGMENT):
            end = min(start + FRAGMENT, n)
            path = out_dir / f"emb_{tag}_{start:08d}.npy"
            if resume and path.exists():
                frag = np.load(path)
                if frag.shape != (end - start, hidden) or not np.isfinite(frag).all():
                    raise RuntimeError(f"corrupt embedding fragment {path}")
            else:
                X = np.zeros((end - start, hidden), dtype=np.float32)
                for s in range(0, end - start, batch):
                    sl = slice(s, min(s + batch, end - start))
                    ids_t = torch.as_tensor(ids[start + s : start + sl.stop], dtype=torch.long, device="cuda")
                    mask_t = torch.as_tensor(mask[start + s : start + sl.stop], dtype=torch.long, device="cuda")
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                        f = pooled(model, ids_t, mask_t)
                    X[sl] = f.float().cpu().numpy()
                    ids_t, mask_t = None, None
                torch.cuda.empty_cache()
                if not np.isfinite(X).all():
                    raise RuntimeError(f"non-finite embeddings in fragment {path}")
                atomic_npy(path, X)
                frag = X
            parts.append(frag)
            if (start // FRAGMENT) % 4 == 0:
                print(f"  embed {tag}: {end}/{n}", flush=True)
    X = np.concatenate(parts, axis=0)
    if X.shape != (n, hidden):
        raise RuntimeError(f"embedding shape {X.shape} != {(n, hidden)}")
    return X


def retrieve(
    off: np.ndarray,
    novel: np.ndarray,
    novel_y: np.ndarray,
    temperature: float,
) -> dict[str, np.ndarray]:
    """Top-k cosine retrieval -> four (2699,18) log-prob matrices.

    Computes top-20 once per query chunk; k=5 uses the first five columns.
    Neighbour weights = softmax(cos / T) over the selected neighbours.
    """
    off_t = torch.as_tensor(off, dtype=torch.float32, device="cuda")
    novel_t = torch.as_tensor(novel, dtype=torch.float32, device="cuda")
    off_t = torch.nn.functional.normalize(off_t, dim=1)
    novel_t = torch.nn.functional.normalize(novel_t, dim=1)
    n = off_t.shape[0]
    matrices = {
        f"{arm}_k{k}": np.zeros((n, K), dtype=np.float64) for arm in ("raw", "fam") for k in (5, 20)
    }
    fam_members = {
        fam: np.array([CLASS_INDEX[c] for c in members], dtype=np.int64)
        for fam, members in FAMILIES.items()
    }
    fam_of_idx = np.array([FAMILY_OF[c] for c in CLASSES], dtype=object)
    for start in range(0, n, QUERY_CHUNK):
        end = min(start + QUERY_CHUNK, n)
        sim = off_t[start:end] @ novel_t.T  # (q, 103369) float32
        vals, idx = torch.topk(sim, 20, dim=1)  # descending
        idx_np = idx.cpu().numpy()
        val_np = vals.cpu().numpy().astype(np.float64)
        lab = novel_y[idx_np]  # (q,20)
        fam_lab = np.array([[FAMILY_OF[CLASSES[j]] for j in row] for row in lab], dtype=object)
        for m in (5, 20):
            v = val_np[:, :m]
            v = np.exp((v - v.max(axis=1, keepdims=True)) / temperature)
            w = v / v.sum(axis=1, keepdims=True)
            p_raw = np.zeros((end - start, K), dtype=np.float64)
            p_fam = np.zeros((end - start, K), dtype=np.float64)
            for r in range(end - start):
                for j in range(m):
                    wr = w[r, j]
                    p_raw[r, lab[r, j]] += wr
                    members = fam_members[fam_lab[r, j]]
                    p_fam[r, members] += wr / len(members)
            matrices[f"raw_k{m}"][start:end] = np.log(np.clip(p_raw, 1e-6, 1.0))
            matrices[f"fam_k{m}"][start:end] = np.log(np.clip(p_fam, 1e-6, 1.0))
        if (start // QUERY_CHUNK) % 4 == 0:
            print(f"  retrieve: {end}/{n}", flush=True)
    off_t, novel_t = None, None
    torch.cuda.empty_cache()
    return matrices


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="indir", type=Path, default=Path("/tmp/ntl/knnretr/in"))
    ap.add_argument("--out", type=Path, default=Path("/tmp/ntl/knnretr/out"))
    ap.add_argument("--model", type=Path, default=Path("/tmp/ntl/insttrip/model"))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.05)
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args(argv)

    if set(FAMILY_OF) != set(CLASSES):
        raise RuntimeError("family mapping incomplete")
    if not check_cuda():
        return 2
    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    bf16 = torch.cuda.is_bf16_supported()
    print(
        f"exp523 {'PROBE' if args.probe else 'FULL'} start {time.strftime('%FT%TZ', time.gmtime())} "
        f"batch={args.batch} max_len={args.max_len} T={args.temperature} bf16={bf16} "
        f"gpu={torch.cuda.get_device_name(0)}",
        flush=True,
    )

    pool = pd.read_parquet(args.indir / "novel_pool.parquet")
    train = pd.read_csv(args.indir / "train.csv")
    folds = np.load(args.indir / "folds.npy")
    if len(train) != 2699 or len(folds) != 2699:
        raise RuntimeError("official train/fold size drift")
    if not set(pool["model"]).issubset(set(CLASSES)):
        raise RuntimeError("novel pool has labels outside CLASSES")
    novel_y = np.array([CLASS_INDEX[m] for m in pool["model"]], dtype=np.int32)
    if args.probe:
        pool = pool.iloc[:2048].reset_index(drop=True)
        novel_y = novel_y[:2048]
        train = train.iloc[:256].reset_index(drop=True)
        folds = folds[:256]

    tok = AutoTokenizer.from_pretrained(str(args.model))
    model = make_backbone(args.model, bf16).to("cuda")
    novel_ids, novel_mask = tokenize_all(tok, [str(t) for t in pool["text"]], args.max_len)
    off_ids, off_mask = tokenize_all(tok, [str(t) for t in train["text"]], args.max_len)
    print(f"tokenised novel={novel_ids.shape} official={off_ids.shape}", flush=True)
    novel_emb = embed_all(model, novel_ids, novel_mask, args.out, "novel", args.batch, bf16, args.probe)
    off_emb = embed_all(model, off_ids, off_mask, args.out, "official", args.batch, bf16, args.probe)
    del model, novel_ids, novel_mask, off_ids, off_mask
    torch.cuda.empty_cache()
    print(f"embedded novel={novel_emb.shape} official={off_emb.shape}", flush=True)

    mats = retrieve(off_emb, novel_emb, novel_y, args.temperature)
    y = np.array([CLASS_INDEX[m] for m in train["model"]], dtype=np.int64)
    diag: dict[str, Any] = {}
    for name, arr in mats.items():
        if arr.shape != (len(train), K) or not np.isfinite(arr).all():
            raise RuntimeError(f"bad matrix {name}: {arr.shape}")
        diag[name] = {
            "argmax_ba": float((arr.argmax(1) == y).mean()),
            "fold_argmax_ba": {
                int(f): float((arr[folds == f].argmax(1) == y[folds == f]).mean()) for f in range(5)
            },
        }
    peak = torch.cuda.max_memory_allocated() / 2**30
    meta = {
        "config": {
            "top_k": [5, 20],
            "temperature": args.temperature,
            "batch": args.batch,
            "max_len": args.max_len,
            "bf16": bool(bf16),
            "n_novel": int(len(pool)),
            "n_official": int(len(train)),
        },
        "diagnostics": diag,
        "peak_vram_gib": float(peak),
        "elapsed_s": round(time.time() - t0, 1),
        "probe": bool(args.probe),
    }
    atomic_json(args.out / ("probe_meta.json" if args.probe else "remote_meta.json"), meta)

    if args.probe:
        print("PROBE_META " + json.dumps(meta, sort_keys=True), flush=True)
        return 0

    for name, arr in mats.items():
        atomic_npy(args.out / f"knnretr_{name}_oof.npy", arr)
        for f in range(5):
            atomic_npy(args.out / f"knnretr_{name}_f{f}.npy", arr[folds == f])
    (args.out / "DONE").write_text(f"DONE {time.strftime('%FT%TZ', time.gmtime())}\n", encoding="utf-8")
    print(f"FULL DONE {time.time() - t0:.1f}s peak={peak:.2f}GiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
