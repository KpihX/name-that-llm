#!/usr/bin/env python3
"""105_recover_prompts_from_pools.py - NEW: recover prompt groups by EXACT TEXT MATCH against
public pools that carry prompt_id (open_pool, matched_clean, prvsiyan). Transductive, no labels.
If train passages appear in a labelled-prompt pool, we can infer their prompt group without
TF-IDF clustering -> potentially closes the deployment-faithful group gate exactly.

Checks:
  - normalized exact match rate of 2699 train texts in each pool
  - for matched rows, do passages sharing the recovered prompt also share the official prompt_id?
"""

import warnings

warnings.filterwarnings("ignore")
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/outputs"
train = pd.read_csv(ROOT / "assets/inputs/name-that-llm/train.csv")


def norm(t):
    return re.sub(r"\W+", " ", str(t).lower()).strip()


train["norm"] = train["text"].map(norm)
train_norm = {t: set(g.index[g["norm"] == t]) for t, g in []}  # placeholder

pools = {
    "open_pool": ROOT / "assets/inputs/open_pool/ntl_open_pool.parquet",
    "matched_clean": ROOT / "assets/inputs/matched_clean/nlm_matched_clean.parquet",
    "prvsiyan": ROOT / "assets/inputs/external/ntl_extra_passages_claude.csv",
}
res = {}
for name, p in pools.items():
    if not p.exists():
        print(f"{name}: absent ({p})")
        continue
    try:
        df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    except Exception as e:
        print(f"{name}: ERR {e}")
        continue
    print(f"\n=== {name} {df.shape} cols={list(df.columns)[:8]} ===")
    tcol = "text" if "text" in df.columns else None
    pcol = "prompt_id" if "prompt_id" in df.columns else None
    if tcol is None or pcol is None:
        print(" missing text/prompt_id")
        continue
    df["norm"] = df[tcol].map(norm)
    # map: normalized text -> set of prompt_ids in pool
    mp = {}
    for t, pp in zip(df["norm"], df[pcol]):
        mp.setdefault(t, set()).add(str(pp))
    matched = train["norm"].isin(mp)
    n = int(matched.sum())
    # check purity: for each train prompt, do its matched rows map to one pool prompt?
    agree = 0
    tot = 0
    amb = 0
    for pid, grp in train[matched].groupby("prompt_id"):
        psets = [mp[t] for t in grp["norm"]]
        allp = set().union(*psets)
        if len(allp) == 1:
            agree += 1
        else:
            amb += 1
        tot += 1
    res[name] = {
        "n_matched": n,
        "rate": float(n / len(train)),
        "prompts_pure": agree,
        "prompts_ambiguous": amb,
        "n_train_prompts": tot,
    }
    print(f"  matched train rows: {n}/{len(train)} ({n / len(train):.1%})")
    print(f"  train prompts recovered purely: {agree}/{tot}, ambiguous {amb}")
OUT.joinpath("recover_prompts_meta.json").write_text(json.dumps(res, indent=2))
print("\nsaved assets/outputs/recover_prompts_meta.json")
print("Experiment 105 complete.")
