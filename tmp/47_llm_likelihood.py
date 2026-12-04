#!/usr/bin/env python3
"""47_llm_likelihood.py — zero-shot model-conditioned token-likelihood contrastive scoring.

Genuinely different signal family (vs lexical/embedding exps 00-40): use a cached
strong CAUSAL LLM as a likelihood oracle. For each of the 18 canonical author
labels we build one fixed prefix that names the model, e.g.

    "Text written by gpt-5.5:\n"

and score the mean per-token log-likelihood of a holdout passage conditioned on
that prefix. Prediction = argmax over the 18 model-conditioned log-likelihoods.

This is ZERO-SHOT: no parameters are fit on any evaluation row, so there is no
leakage at all — a true upper-bound-free test of whether a causal LM's token
likelihood carries author identity. (Caveat: GLM-5.3 likelihood rerank in the
apex pipeline uses model-identity tokens the model was trained with; these 18
labels are unseen to Qwen3, so this is a_proxy_ not an identical signal.)

Leak-free protocol: HOLDOUT = the 30 prompt ids below (539 official rows).
Never fit/tune anything on them.

Usage:
    uv run python tmp/47_llm_likelihood.py --n 120     # quick feasibility (separate artifacts)
    uv run python tmp/47_llm_likelihood.py --n 0       # full 539 (canonical artifacts)
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---- Leak-free holdout definition (NEVER fit/tune on these) ----
HOLDOUT_PROMPTS = [
    "p000",
    "p002",
    "p003",
    "p004",
    "p020",
    "p024",
    "p025",
    "p027",
    "p033",
    "p037",
    "p070",
    "p078",
    "p079",
    "p081",
    "p082",
    "p085",
    "p087",
    "p090",
    "p091",
    "p105",
    "p111",
    "p120",
    "p123",
    "p124",
    "p125",
    "p126",
    "p129",
    "p130",
    "p134",
    "p143",
]
CANONICAL_LABELS = [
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

# Complete shard set lives in the hf-export mirror; the standard hub dir holds
# config-only stubs / incomplete downloads. Do NOT re-download.
HF_EXPORT = Path.home() / ".cache" / "hf-export" / "hub"
MODEL_DIRS = {
    "qwen3-8b": HF_EXPORT
    / "models--Qwen--Qwen3-8B"
    / "snapshots"
    / "b968826d9c46dd6066d109eabc6255188de91218",
    "qwen3-4b": HF_EXPORT
    / "models--Qwen--Qwen3-4B"
    / "snapshots"
    / "1cfa9a7208912126459214e8b04321603b3df60c",
}
TRAIN_CSV = Path("assets/inputs/name-that-llm/train.csv")
OUT_DIR = Path("assets/outputs")

PREFIX_TEMPLATE = "Text written by {model}:\n"
MAX_LENGTH = 512
DTYPE = torch.bfloat16


def pick_device():
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_prefix_ids(tokenizer):
    """One fixed token id list per canonical model label."""
    out = []
    for lab in CANONICAL_LABELS:
        ids = tokenizer(PREFIX_TEMPLATE.format(model=lab), add_special_tokens=False)["input_ids"]
        out.append(ids)
    return out


@torch.no_grad()
def score_matrix(model, tokenizer, texts, prefix_ids, device, batch_size, pad_id):
    """Return [N, K] mean per-token log-likelihood of each text under each prefix.

    For prefix p and text tokens t, score = (1/|t|) sum_j log p(t_j | p, t_<j).
    The first text token is predicted from the prefix itself — that is exactly
    where the model-conditioning contrastive signal lives.
    """
    n, k = len(texts), len(prefix_ids)
    scores = np.full((n, k), -np.inf, dtype=np.float32)
    text_ids = [tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]

    for ki, pids in enumerate(prefix_ids):
        P = len(pids)
        max_text = MAX_LENGTH - P
        t0 = time.time()
        done = 0
        for i in range(0, n, batch_size):
            chunk = text_ids[i : i + batch_size]
            seqs = [pids + tid[:max_text] for tid in chunk]
            B = len(seqs)
            L = max(len(s) for s in seqs)
            input_ids = torch.full((B, L), pad_id, dtype=torch.long)
            attn = torch.zeros((B, L), dtype=torch.long)
            targets = torch.full(
                (B, L), -100, dtype=torch.long
            )  # token predicted AT position (prev position predicts it)
            for j, s in enumerate(seqs):
                ls = len(s)
                input_ids[j, :ls] = torch.tensor(s, dtype=torch.long)
                attn[j, :ls] = 1
                # logits[:, pos] predicts token at pos+1. Text tokens are s[P..ls-1],
                # so target positions are P..ls-1 (first one predicted from prefix).
                targets[j, P:ls] = torch.tensor(s[P:ls], dtype=torch.long)

            logits = model(
                input_ids=input_ids.to(device), attention_mask=attn.to(device)
            ).logits  # [B, L, V], predicts next token
            pred_logits = logits[:, :-1, :]  # positions 0..L-2 predict targets 1..L-1
            tgt = targets[:, 1:].to(device)  # [B, L-1]
            mask = tgt != -100  # [B, L-1] on device
            sel = pred_logits[
                mask
            ].float()  # [n_targets, V]  (only needed positions -> memory safe)
            lbl = tgt[mask]
            lp = torch.log_softmax(sel, dim=-1).gather(1, lbl[:, None]).squeeze(1)  # [n_targets]
            rows = mask.nonzero(as_tuple=True)[0]
            sums = torch.zeros(B, device=device, dtype=torch.float32).index_add_(0, rows, lp)
            cnts = mask.sum(1).clamp(min=1)
            scores[i : i + B, ki] = (sums / cnts).cpu().numpy()
            done += B
        print(
            f"  prefix {ki + 1:2d}/{k} [{CANONICAL_LABELS[ki]:>22s}] "
            f"scored {done}/{n} rows in {time.time() - t0:6.1f}s",
            flush=True,
        )
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--n", type=int, default=0, help="rows to use (0 = full 539). ~120 for quick check"
    )
    ap.add_argument("--model", default="qwen3-8b", choices=list(MODEL_DIRS))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    quick = 0 < args.n < 539  # 539 = full holdout size; 0 or 539 -> full run
    suffix = "_quick" if quick else ""
    tag = f"{args.n}{suffix}" if quick else "full"

    t_start = time.time()
    print(
        f"[47] likelihood contrastive | tag={tag} | model={args.model} | "
        f"batch={args.batch} | seed={args.seed}",
        flush=True,
    )

    device = pick_device()
    print(f"[47] device={device}", flush=True)

    df = pd.read_csv(TRAIN_CSV)
    hold = df[df["prompt_id"].isin(HOLDOUT_PROMPTS)].copy().reset_index(drop=True)
    assert len(hold) == 539 and hold["prompt_id"].nunique() == 30, "holdout mismatch"
    assert set(hold["model"].unique()) == set(CANONICAL_LABELS), "label mismatch"

    if quick:
        # Stratified deterministic subsample so all 18 classes remain represented.
        per = max(1, round(args.n / len(CANONICAL_LABELS)))
        rng = np.random.RandomState(args.seed)
        idxs = []
        for lab in CANONICAL_LABELS:
            cand = np.where(hold["model"].values == lab)[0]
            if len(cand) == 0:
                continue
            idxs.extend(rng.choice(cand, size=min(per, len(cand)), replace=False).tolist())
        hold = hold.iloc[idxs].reset_index(drop=True)
    hold = hold.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    texts = hold["text"].tolist()
    y_true = np.array([CANONICAL_LABELS.index(m) for m in hold["model"]], dtype=int)
    print(f"[47] rows={len(texts)} | classes present={len(np.unique(y_true))}", flush=True)

    model_dir = MODEL_DIRS[args.model]
    assert model_dir.exists(), f"missing model dir {model_dir}"
    print(f"[47] loading tokenizer + model from {model_dir}", flush=True)
    t_load = time.time()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(str(model_dir), local_files_only=True, dtype=DTYPE)
        .to(device)
        .eval()
    )
    print(
        f"[47] model loaded in {time.time() - t_load:.1f}s "
        f"({sum(p.numel() for p in model.parameters()) / 1e9:.2f}B params, dtype={DTYPE})",
        flush=True,
    )

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    prefix_ids = build_prefix_ids(tokenizer)
    print(f"[47] prefix token lengths: {[len(p) for p in prefix_ids]}", flush=True)

    t_score = time.time()
    S = score_matrix(model, tokenizer, texts, prefix_ids, device, args.batch, pad_id)
    t_score = time.time() - t_score

    y_pred = np.argmax(S, axis=1)
    ba = balanced_accuracy_score(y_true, y_pred)
    acc = float((y_pred == y_true).mean())
    print(
        f"[47] === balanced_accuracy={ba:.6f} | accuracy={acc:.6f} | "
        f"score_time={t_score:.1f}s | total={time.time() - t_start:.1f}s ===",
        flush=True,
    )

    # Per-class recall for diagnosis
    per_class = {}
    for ci, lab in enumerate(CANONICAL_LABELS):
        mask = y_true == ci
        if mask.any():
            per_class[lab] = {
                "support": int(mask.sum()),
                "recall": float((y_pred[mask] == ci).mean()),
                "pred_count": int((y_pred == ci).sum()),
            }

    OUT_DIR.mkdir(exist_ok=True)
    probs_path = OUT_DIR / f"probs_llm_likelihood_holdout{suffix}.npy"
    meta_path = OUT_DIR / f"llm_likelihood_holdout_meta{suffix}.json"
    np.save(probs_path, S)

    meta = {
        "experiment": "47_llm_likelihood_contrastive",
        "tag": tag,
        "signal_family": "zero-shot causal-LM token likelihood (model-name-conditioned contrastive)",
        "model": args.model,
        "model_path": str(model_dir),
        "device": device,
        "dtype": str(DTYPE).replace("torch.", ""),
        "batch_size": args.batch,
        "max_length": MAX_LENGTH,
        "prefix_template": PREFIX_TEMPLATE,
        "n_rows": int(len(texts)),
        "n_prompts": int(hold["prompt_id"].nunique()),
        "canonical_labels": CANONICAL_LABELS,
        "holdout_prompt_ids": HOLDOUT_PROMPTS,
        "balanced_accuracy": float(ba),
        "accuracy": acc,
        "reaches_target_0_765": bool(ba >= 0.765),
        "score_seconds": float(t_score),
        "total_seconds": float(time.time() - t_start),
        "per_class": per_class,
        "y_true": y_true.tolist(),
        "y_pred": y_pred.tolist(),
        "probs_file": str(probs_path),
        "caveats": [
            "Zero-shot: no parameters fit on any holdout row -> no leakage, no upper-bound inflation.",
            "PROXY for apex GLM-5.3 likelihood rerank, NOT identical: GLM uses trained model-identity tokens;",
            "these 18 future/fictional labels were never seen by Qwen3, so prefix semantics carry little/no author signal.",
            "Mean over prefix-conditional token log-likelihood with max_length 512; longest texts may be truncated.",
            "Balanced accuracy on this 539-row prompt-disjoint official holdout only; no Kaggle submission made.",
        ],
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[47] saved {probs_path} ({S.shape}) and {meta_path}", flush=True)


if __name__ == "__main__":
    main()
