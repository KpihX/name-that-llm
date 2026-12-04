#!/usr/bin/env python3
"""exp449 remote GPU job: ModernBERT-large trained with prompt-hard triplets.

PRE-DECLARED CONFIGURATION (no eval tuning):
  backbone answerdotai/ModernBERT-large, 18-way head in canonical CLASSES order,
  triplet margin 0.5 (L2-normalized pooled features), CE weight 1.0,
  1 epoch over ~80k novel-pool anchors, max_length 256, batch 8, AdamW lr 2e-5,
  seed 449.  Anchor + same-model positive (different prompt) + different-model
  negative from the SAME prompt.  A literal same-model/same-prompt positive is
  impossible: every real prompt group contains each model at most once
  (verified locally, 0 duplicate rows across 16,637 real groups).

Outputs (atomic): official (2699,18) logits for the plain head and for the
label-free k=100 inferred-group centred head, plus official pooled features,
triplet provenance and a JSON meta.  Heavy compute runs ONLY on the assigned
GPU host under /tmp/ntl/449; <=80% VRAM, atomic checkpoints every 1000 steps.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

VRAM_FRACTION = 0.80
MODEL = "answerdotai/ModernBERT-large"


def atomic_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.npy")
    with tmp.open("wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.atomic.json")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def check_cuda() -> bool:
    if not torch.cuda.is_available():
        print("ERROR: CUDA unavailable; heavy compute is remote-only", file=sys.stderr)
        return False
    torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
    return True


def tokenize_all(tok, texts: list[str], max_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Fixed-length tokenization of every passage once (no per-step tokenizer cost)."""
    ids = np.zeros((len(texts), max_length), dtype=np.int32)
    mask = np.zeros((len(texts), max_length), dtype=np.int32)
    bs = 512
    for start in range(0, len(texts), bs):
        enc = tok(texts[start:start + bs], truncation=True, max_length=max_length,
                  padding="max_length", return_tensors="pt")
        ids[start:start + bs] = enc["input_ids"].numpy()
        mask[start:start + bs] = enc["attention_mask"].numpy()
    return torch.from_numpy(ids), torch.from_numpy(mask)


def pool_feature(model, ids: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean-pooled post-head feature and 18-way logits in canonical column order."""
    last = model.model(input_ids=ids, attention_mask=mask)[0]
    w = mask.unsqueeze(-1).to(last.dtype)
    pooled = (last * w).sum(1) / w.sum(1).clamp(min=1.0)
    feat = model.head(pooled)
    return feat, model.classifier(feat)


def build_triplets(labels: np.ndarray, keys: np.ndarray, seed: int) -> np.ndarray:
    """Anchor row, same-model positive (other prompt), same-prompt hard negative."""
    rng = np.random.default_rng(seed)
    by_model: dict[int, list[int]] = {}
    by_key: dict[str, list[int]] = {}
    for i in range(len(labels)):
        by_model.setdefault(int(labels[i]), []).append(i)
        by_key.setdefault(str(keys[i]), []).append(i)
    triples = []
    for i in range(len(labels)):
        grp = by_key[str(keys[i])]
        if len(grp) < 2:
            continue
        negs = [j for j in grp if labels[j] != labels[i]]
        if not negs:
            continue
        same = by_model[int(labels[i])]
        if len(same) < 2:
            continue
        pos = int(same[rng.integers(len(same))])
        while pos == i:
            pos = int(same[rng.integers(len(same))])
        neg = int(negs[rng.integers(len(negs))])
        triples.append((i, pos, neg))
    out = np.asarray(triples, dtype=np.int32)
    if out.shape[0] == 0 or out.shape[1] != 3:
        raise RuntimeError("empty triplet set")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("/tmp/ntl/449/data"))
    ap.add_argument("--out", type=Path, default=Path("/tmp/ntl/449/out"))
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--ce-weight", type=float, default=1.0)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--model", type=str, default=MODEL)
    ap.add_argument("--seed", type=int, default=449)
    ap.add_argument("--bench-steps", type=int, default=0)
    args = ap.parse_args(argv)

    if not check_cuda():
        return 2
    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    bf16 = bool(torch.cuda.is_bf16_supported())

    classes = json.loads((args.data / "canonical_classes.json").read_text())
    assert len(classes) == 18
    train = pd.read_csv(args.data / "train.csv")
    pool = pd.read_parquet(args.data / "novel_pool.parquet", columns=["text", "model"])
    keys = np.load(args.data / "pool_keys.npy", allow_pickle=True)
    row_gid = np.load(args.data / "row_group_id_k100.npy")
    y_off = np.array([classes.index(m) for m in train["model"]], dtype=np.int64)
    labels = np.array([classes.index(m) for m in pool["model"]], dtype=np.int64)
    assert len(labels) == len(keys) == 103369

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(classes),
        id2label={i: c for i, c in enumerate(classes)},
        label2id={c: i for i, c in enumerate(classes)},
        dtype=torch.float32,
    ).cuda()
    model.config.classifier_pooling = "mean"
    model.train()

    all_ids, all_mask = tokenize_all(tok, [str(t) for t in pool["text"]], args.max_length)
    triples = build_triplets(labels, keys, args.seed)
    atomic_npy(args.out / "449_triplets.npy", triples)
    print(f"triples={len(triples)} tokenized={len(labels)} t={time.time()-t0:.0f}s", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    order = np.random.default_rng(args.seed + 1).permutation(len(triples))
    total_steps = int(np.ceil(len(order) / args.batch)) * args.epochs
    sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.1,
                                              total_iters=max(total_steps, 1))
    ckpt = args.out / "449_ckpt.pt"
    start_step = 0
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start_step = int(state["step"])
        print(f"resumed from step {start_step}/{total_steps}", flush=True)

    if args.bench_steps:
        torch.cuda.reset_peak_memory_stats()
        for s in range(args.bench_steps):
            idx = order[s * args.batch:(s + 1) * args.batch]
            ta, tp, tn = (triples[idx, j] for j in range(3))
            def fb(rows):
                return all_ids[rows].cuda(non_blocking=True), all_mask[rows].cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                ia, ma = fb(ta)
                ip, mp = fb(tp)
                inn, mn = fb(tn)
                fa, la = pool_feature(model, ia, ma)
                fp, _ = pool_feature(model, ip, mp)
                fn, _ = pool_feature(model, inn, mn)
                loss = F.triplet_margin_loss(F.normalize(fa), F.normalize(fp), F.normalize(fn),
                                            margin=args.margin)
                loss = loss + args.ce_weight * F.cross_entropy(la, torch.as_tensor(labels[ta]).cuda())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if s >= 2:
                print(f"bench step {s+1}: {time.time()-t0:.1f}s loss={float(loss):.4f}", flush=True)
        peak = torch.cuda.max_memory_allocated() / 1024**3
        print(f"BENCH peak={peak:.2f}GiB ({100*peak/24:.1f}%) bf16={bf16} "
              f"eta_full={(time.time()-t0)/(max(args.bench_steps-2,1))*total_steps:.0f}s", flush=True)
        return 0

    torch.cuda.reset_peak_memory_stats()
    running, nb = 0.0, 0
    for step in range(start_step, total_steps):
        idx = order[step * args.batch:(step + 1) * args.batch]
        ta, tp, tn = (triples[idx, j] for j in range(3))
        def fb(rows):
            return all_ids[rows].cuda(non_blocking=True), all_mask[rows].cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            ia, ma = fb(ta)
            ip, mp = fb(tp)
            inn, mn = fb(tn)
            fa, la = pool_feature(model, ia, ma)
            fp, _ = pool_feature(model, ip, mp)
            fn, _ = pool_feature(model, inn, mn)
            tri = F.triplet_margin_loss(F.normalize(fa), F.normalize(fp), F.normalize(fn),
                                       margin=args.margin)
            ce = F.cross_entropy(la, torch.as_tensor(labels[ta]).cuda())
            loss = tri + args.ce_weight * ce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        running += float(loss.detach())
        nb += 1
        if (step + 1) % 500 == 0 or step == start_step:
            peak = torch.cuda.max_memory_allocated() / 1024**3
            print(f"step {step+1}/{total_steps} loss={running/max(nb,1):.4f} "
                  f"elapsed={time.time()-t0:.0f}s peak={peak:.2f}GiB", flush=True)
            running, nb = 0.0, 0
        if (step + 1) % 1000 == 0 and (step + 1) < total_steps:
            tmp = ckpt.with_suffix(".pt.tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step + 1}, tmp)
            os.replace(tmp, ckpt)
    if start_step < total_steps:
        tmp = ckpt.with_suffix(".pt.tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "step": total_steps}, tmp)
        os.replace(tmp, ckpt)

    # Official extraction: plain head and label-free inferred-group centred head.
    model.eval()
    o_ids, o_mask = tokenize_all(tok, [str(t) for t in train["text"]], args.max_length)
    feats = np.zeros((len(train), int(model.config.hidden_size)), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(train), 32):
            sl = slice(s, s + 32)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                f, _ = pool_feature(model, o_ids[sl].cuda(), o_mask[sl].cuda())
            feats[sl] = f.float().cpu().numpy()
    if not np.isfinite(feats).all():
        raise RuntimeError("non-finite official features")
    atomic_npy(args.out / "449_official_features.npy", feats)

    with torch.no_grad():
        W = model.classifier.weight.detach().float().cpu().numpy()
        b = model.classifier.bias.detach().float().cpu().numpy()
    plain = feats @ W.T + b
    centred = feats.copy()
    for g in np.unique(row_gid):
        ix = np.where(row_gid == g)[0]
        centred[ix] -= feats[ix].mean(0)
    center_logits = centred @ W.T + b
    if not (np.isfinite(plain).all() and np.isfinite(center_logits).all()):
        raise RuntimeError("non-finite logits")
    atomic_npy(args.out / "449_plain_logits.npy", plain)
    atomic_npy(args.out / "449_center_logits.npy", center_logits)

    meta = {
        "script": "449_triplet_modernbert.py", "model": args.model,
        "config": {"epochs": args.epochs, "batch": args.batch, "lr": args.lr,
                   "margin": args.margin, "ce_weight": args.ce_weight,
                   "max_length": args.max_length, "seed": args.seed,
                   "bf16": bf16, "vram_cap_fraction": VRAM_FRACTION},
        "triplet_rule": "same-model positive (different prompt) + different-model negative from same prompt",
        "n_triplets": int(len(triples)), "steps": total_steps,
        "classes": classes, "head_weight_shape": list(W.shape),
        "official_plain_argmax_ba": float((plain.argmax(1) == y_off).mean()),
        "official_center_argmax_ba": float((center_logits.argmax(1) == y_off).mean()),
        "inferred_groups_k": 100,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        "elapsed_s": round(time.time() - t0, 1),
    }
    atomic_json(args.out / "449_triplet_meta.json", meta)
    print(json.dumps(meta, indent=2), flush=True)
    (args.out / "449_DONE.flag").write_text(f"{time.time()}\n")
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
