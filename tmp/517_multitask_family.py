#!/usr/bin/env python3
"""exp517 remote GPU job: multi-task auxiliary-family training on Qwen3-Emb-0.6B.

PRE-DECLARED CONFIGURATION (no eval tuning, no held-fold labels used):
  Backbone Qwen3-Embedding-0.6B, mean-pooled last hidden state, max_length 288,
  batch 8, bf16, gradient checkpointing, AdamW lr 2e-5, 2 epochs, seed 517.
  Two cooperative supervised heads on a LayerNorm'd pooled vector:
    (a) main 18-way model classifier, cross-entropy;
    (b) aux 6-way family classifier, cross-entropy, family from model-name prefix
        {claude, gemini, glm, gpt, kimi, qwen}.
  Loss = CE_main + lambda * CE_aux with lambda PRE-DECLARED in {0.3, 1.0}.
  This is cooperative multi-task (aux gradient is NOT reversed): it regularises
  the shared representation toward coarse family structure, without the
  adversarial prompt-removal objective of exp516 GRL.

  Five prompt-disjoint utkarsh folds: for fold f the encoder AND the centred
  18-way ridge readout are fit ONLY on rows with folds != f.  Features for ALL
  2699 rows are extracted with that fold's encoder, centred with the label-free
  k=100 inferred prompt groups (tmp/257, staged as row_gid.npy), and the held
  fold gets finite log-probabilities.  Assembles a (2699,18) OOF in canonical
  CLASSES order.  No Kaggle push/submit, no test data.

  Heavy compute runs ONLY on the assigned xssh host under /tmp/ntl/multitask/.
  Atomic per-epoch checkpoints, per-fold OOF fragments and final meta permit a
  clean resume.  Peak VRAM is probed before the full launch.

Examples::

    VENV/bin/python 517_multitask_family.py --probe-steps 5
    VENV/bin/python 517_multitask_family.py --lamb 0.3
    VENV/bin/python 517_multitask_family.py --lamb 1.0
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
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

VRAM_FRACTION = 0.70
FAMILIES = ("claude", "gemini", "glm", "gpt", "kimi", "qwen")
FAM_IDX = {f: i for i, f in enumerate(FAMILIES)}


def family_of(model: str) -> str:
    """Map a canonical 18-way model name to its coarse family."""
    for fam in FAMILIES:
        if str(model).startswith(fam):
            return fam
    raise RuntimeError(f"unknown family for model {model}")


def tag_of(lamb: float) -> str:
    """Stable file tag for a lambda value."""
    return f"lam{str(lamb).replace('.', 'p')}"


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


def tokenize_all(tok, texts: list[str], max_length: int) -> tuple[np.ndarray, np.ndarray]:
    ids = np.zeros((len(texts), max_length), dtype=np.int32)
    mask = np.zeros((len(texts), max_length), dtype=np.int32)
    bs = 512
    for start in range(0, len(texts), bs):
        enc = tok(texts[start:start + bs], truncation=True, max_length=max_length,
                  padding="max_length", return_tensors="pt")
        ids[start:start + bs] = enc["input_ids"].numpy()
        mask[start:start + bs] = enc["attention_mask"].numpy()
    return ids, mask


def pooled(model, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    last = model(input_ids=ids, attention_mask=mask).last_hidden_state
    w = mask.unsqueeze(-1).to(last.dtype)
    return (last * w).sum(1) / w.sum(1).clamp(min=1.0)


def log_softmax(scores: np.ndarray) -> np.ndarray:
    m = scores.max(axis=1, keepdims=True)
    z = scores - m
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def ridge_readout(
    Xtr: np.ndarray, ytr: np.ndarray, Xev: np.ndarray, lam: float, k: int
) -> np.ndarray:
    """Balanced centred linear readout; finite log-probabilities (n_ev, k)."""
    Y = np.eye(k, dtype=np.float64)[ytr]
    counts = np.bincount(ytr, minlength=k).astype(np.float64)
    class_w = len(ytr) / (k * np.maximum(counts, 1.0))
    w = class_w[ytr]
    A = Xtr.T @ (w[:, None] * Xtr) + lam * np.eye(Xtr.shape[1])
    B = Xtr.T @ (w[:, None] * Y)
    W = np.linalg.solve(A, B)
    return log_softmax(Xev @ W)


def extract_features(model, ids: torch.Tensor, mask: torch.Tensor, n: int,
                     batch: int, bf16: bool) -> np.ndarray:
    hidden = int(model.config.hidden_size)
    X = np.zeros((n, hidden), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for s in range(0, n, batch):
            sl = slice(s, min(s + batch, n))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                f = pooled(model, ids[sl], mask[sl])
            X[sl] = f.float().cpu().numpy()
    if not np.isfinite(X).all():
        raise RuntimeError("non-finite pooled features")
    return X


def make_backbone(model_dir: Path, bf16: bool):
    """Instantiate the encoder across transformers versions (dtype/torch_dtype)."""
    kw = {"dtype": torch.bfloat16 if bf16 else torch.float32}
    try:
        return AutoModel.from_pretrained(str(model_dir), **kw)
    except TypeError:
        kw = {"torch_dtype": torch.bfloat16 if bf16 else torch.float32}
        return AutoModel.from_pretrained(str(model_dir), **kw)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="indir", type=Path, default=Path("/tmp/ntl/multitask/in"))
    ap.add_argument("--out", type=Path, default=Path("/tmp/ntl/multitask/out"))
    ap.add_argument("--model", type=Path, default=Path("/tmp/ntl/multitask/model"))
    ap.add_argument("--lamb", type=float, default=0.3, help="auxiliary family CE weight")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=288)
    ap.add_argument("--ridge-lam", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=517)
    ap.add_argument("--probe-steps", type=int, default=0,
                    help="if >0, run only N steps, report peak VRAM and exit")
    args = ap.parse_args(argv)

    if not check_cuda():
        return 2
    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    tag = tag_of(args.lamb)
    classes = json.loads((args.indir / "canonical_classes.json").read_text())
    K = len(classes)
    assert K == 18
    train = pd.read_csv(args.indir / "train.csv")
    folds = np.load(args.indir / "folds.npy")
    row_gid = np.load(args.indir / "row_gid.npy")
    n = len(train)
    assert len(folds) == n and len(row_gid) == n
    y = np.array([classes.index(m) for m in train["model"]], dtype=np.int64)
    fam = np.array([FAM_IDX[family_of(m)] for m in train["model"]], dtype=np.int64)
    assert sorted(np.unique(fam).tolist()) == list(range(len(FAMILIES)))
    tok = AutoTokenizer.from_pretrained(str(args.model))
    ids, mask = tokenize_all(tok, [str(t) for t in train["text"]], args.max_len)
    ids_t = torch.from_numpy(ids).cuda(non_blocking=True)
    mask_t = torch.from_numpy(mask).cuda(non_blocking=True)
    bf16 = bool(torch.cuda.is_bf16_supported())
    print(f"staged n={n} K={K} folds={np.bincount(folds).tolist()} lamb={args.lamb} "
          f"max_len={args.max_len} batch={args.batch} bf16={bf16} "
          f"family_counts={np.bincount(fam).tolist()}", flush=True)

    oof = np.full((n, K), np.nan, dtype=np.float32)
    fold_meta: dict[str, dict] = {}
    for f in range(5):
        frag = args.out / f"oof_{tag}_f{f}.npy"
        if frag.exists():
            arr = np.load(frag)
            ev = np.where(folds == f)[0]
            if arr.shape != (len(ev), K) or not np.isfinite(arr).all():
                raise RuntimeError(f"corrupt fragment {frag}")
            oof[ev] = arr
            fold_meta[str(f)] = {"resumed": True}
            print(f"fold {f}: resumed from fragment", flush=True)
            continue

        fit = np.where(folds != f)[0]
        ev = np.where(folds == f)[0]
        torch.manual_seed(args.seed + f)
        np.random.seed(args.seed + f)
        model = make_backbone(args.model, bf16).cuda()
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        hidden = int(model.config.hidden_size)
        norm = nn.LayerNorm(hidden).cuda()
        head_m = nn.Linear(hidden, K).cuda()
        head_f = nn.Linear(hidden, len(FAMILIES)).cuda()
        params = list(model.parameters()) + list(norm.parameters()) \
            + list(head_m.parameters()) + list(head_f.parameters())
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
        total_steps = int(np.ceil(len(fit) / args.batch)) * args.epochs
        sched = torch.optim.lr_scheduler.LinearLR(
            opt, start_factor=1.0, end_factor=0.1, total_iters=max(total_steps, 1)
        )
        ckpt = args.out / f"ckpt_{tag}_fold{f}.pt"
        start_epoch = 0
        if ckpt.exists():
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"])
            norm.load_state_dict(state["norm"])
            head_m.load_state_dict(state["head_m"])
            head_f.load_state_dict(state["head_f"])
            opt.load_state_dict(state["opt"])
            sched.load_state_dict(state["sched"])
            start_epoch = int(state["epoch"])
            print(f"fold {f}: resumed epoch {start_epoch}/{args.epochs}", flush=True)
        torch.cuda.reset_peak_memory_stats()
        for ep in range(start_epoch, args.epochs):
            model.train()
            norm.train()
            head_m.train()
            head_f.train()
            order = np.random.default_rng(args.seed + 100 * f + ep).permutation(len(fit))
            run_m, run_f, run_facc, nb = 0.0, 0.0, 0.0, 0
            for s in range(0, len(order), args.batch):
                rows = fit[order[s:s + args.batch]]
                batch_fam = fam[rows]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                    feat = pooled(model, ids_t[rows], mask_t[rows])
                    h = norm(feat.float())
                    logit_m = head_m(h)
                    logit_f = head_f(h)  # cooperative: NO gradient reversal
                loss_m = torch.nn.functional.cross_entropy(
                    logit_m.float(), torch.from_numpy(y[rows]).cuda()
                )
                loss_f = torch.nn.functional.cross_entropy(
                    logit_f.float(), torch.from_numpy(batch_fam).cuda()
                )
                loss = loss_m + args.lamb * loss_f
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                run_m += float(loss_m.detach())
                run_f += float(loss_f.detach())
                run_facc += float((logit_f.detach().argmax(1).cpu().numpy() == batch_fam).mean())
                nb += 1
                if args.probe_steps and nb >= args.probe_steps:
                    print(f"PROBE fold {f} steps={nb} loss_m={run_m/nb:.4f} "
                          f"loss_f={run_f/nb:.4f} fam_acc={run_facc/nb:.4f} "
                          f"peak={torch.cuda.max_memory_allocated()/1024**3:.2f}GiB", flush=True)
                    return 0
            tmp = ckpt.with_suffix(".pt.tmp")
            torch.save({"model": model.state_dict(), "norm": norm.state_dict(),
                        "head_m": head_m.state_dict(), "head_f": head_f.state_dict(),
                        "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "epoch": ep + 1}, tmp)
            os.replace(tmp, ckpt)
            print(f"fold {f} epoch {ep+1}/{args.epochs} loss_m={run_m/max(nb,1):.4f} "
                  f"loss_f={run_f/max(nb,1):.4f} fam_acc={run_facc/max(nb,1):.4f} "
                  f"elapsed={time.time()-t0:.0f}s "
                  f"peak={torch.cuda.max_memory_allocated()/1024**3:.2f}GiB", flush=True)

        X = extract_features(model, ids_t, mask_t, n, 32, bf16)
        del model, norm, head_m, head_f, opt, sched
        torch.cuda.empty_cache()
        Xc = X.copy()
        for g in np.unique(row_gid):
            ix = np.where(row_gid == g)[0]
            Xc[ix] -= X[ix].mean(0)  # label-free k=100 group centering
        logp = ridge_readout(Xc[fit].astype(np.float64), y[fit],
                             Xc[ev].astype(np.float64), args.ridge_lam, K).astype(np.float32)
        if not np.isfinite(logp).all():
            raise RuntimeError(f"non-finite fold {f} log-probs")
        oof[ev] = logp
        atomic_npy(frag, logp)
        fold_meta[str(f)] = {
            "n_fit": int(len(fit)), "n_eval": int(len(ev)),
            "held_argmax_ba": float((logp.argmax(1) == y[ev]).mean()),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
            "epochs": args.epochs,
        }
        print(f"fold {f}: held argmax BA={fold_meta[str(f)]['held_argmax_ba']:.6f}", flush=True)

    if not np.isfinite(oof).all():
        raise RuntimeError("incomplete OOF: NaN rows remain")
    atomic_npy(args.out / f"oof_{tag}.npy", oof)
    meta = {
        "script": "517_multitask_family.py",
        "model": str(args.model),
        "host": "baudroie",
        "lamb": args.lamb,
        "config": {"epochs": args.epochs, "batch": args.batch, "lr": args.lr,
                   "max_len": args.max_len, "ridge_lam": args.ridge_lam,
                   "seed": args.seed, "bf16": bf16, "vram_cap_fraction": VRAM_FRACTION},
        "objective": "loss = CE_main(18-way) + lambda * CE_aux(6-way family); "
                     "cooperative multi-task, NO gradient reversal",
        "families": list(FAMILIES),
        "readout": "label-free k=100 inferred-group centering + balanced ridge, "
                   "fit on folds != f only",
        "classes": classes,
        "folds": fold_meta,
        "full_argmax_ba": float((oof.argmax(1) == y).mean()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    atomic_json(args.out / f"final_meta_{tag}.json", meta)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("classes", "folds")}, indent=2),
          flush=True)
    (args.out / f"DONE_{tag}.flag").write_text(f"{time.time()}\n")
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
