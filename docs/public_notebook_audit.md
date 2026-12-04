# Public Notebook Audit — >=0.73 kernels (2026-12-01)

> Research-only pass: Kaggle CLI + Exa + notebook/metadata reading. No GPU work,
> no submission, no kernel push. Machine-readable report:
> `assets/outputs/public_notebook_mining_meta.json`. Pulled sources: `tmp/pubnb_*/`.

## 1. Exact slugs found

| Target | Kaggle slug | Claimed LB | Last run (UTC) | Votes |
| :--- | :--- | :--- | :--- | ---: |
| (a) Residual Sibling Gating + PB115 Hybrid | `ozertuu/0-730-residual-sibling-gating-pb115-hybrid` | 0.730+ (body calls v99 "0.731+") | 2026-12-01 10:55 | 173 |
| (b) Qwen3.8-27B + PB115 + 54-Feature GLM Vote | `lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote` | 0.730 (V22); V25 0.723 / V26 0.725 | 2026-12-01 18:08 | 155 |
| (c) The Model Lineup | `areebbb/0-729-the-model-lineup` | 0.729 | 2026-11-30 21:54 | 151 |
| Extra >=0.73 | `goodpjw2008/name-that-llm-paired-lb-ablations-lb-0-730` | 0.730 in title / 0.727 in body | 2026-11-29 22:38 | 63 |
| Extra >=0.73 | `alexchilton/name-that-llm-0-730-what-moved-the-board` | 0.730 | 2026-11-27 14:00 | 44 |

Sources: `kaggle kernels list -s 'name that llm' --page-size 50` (+`--page 2`),
`exa search -n 8 -s 4 "..."`, the independent board tracker
<https://autoresearch-arena.github.io/contests/name-that-llm/> (board 2026-11-30:
leader 0.820, top-10 line 0.728), and `assets/outputs/lb_target.json` (live Kaggle
Top-3 **0.820 / 0.809 / 0.809**, captured 2026-12-01 21:49 UTC). The 0.730 kernels
are near top-10%, far below the live Top-3.

## 2. What they actually are

**One pipeline, five forks.** All five attach the same **24-dataset core**, the same
10 kernel sources (`lucasboesen/*`, `estopadilla/ntl-glm-likelihood-train`,
`estopadilla/ntl-glm-prefix-ab`, `vnton37nguyn/...`) and the same 9 Kaggle model
attachments (Qwen3 4B/8B/14B, Qwen3-Embedding-8B, Qwen2.5 7B/14B,
Llama-3.1-8B). Only 6 datasets differ — the GLM-5.3/Flash IQ3_XXS GGUF segments
(`jamesliebel/*` mirrors vs `jinghengwu/*` originals). Module-level SHA-256 checks
show `alexchilton` and `goodpjw2008` are byte-identical on every shared module;
`ozertuu` rewrote the same modules with docstrings; `lightningv08` differs in four files.

**Shared pipeline:** six readers (Qwen3-14B ×2, Qwen3-8B, Llama-3.1-8B, Qwen2.5-14B,
DeBERTa) → prompt-group centred Gaussian heads → Sinkhorn balance (0.30, target mix
0.35) → native Q8 expert (0.40) + 3-bit Qwen3.8-27B GSQ reader (3.25–3.5%) →
PB-115 GLM likelihood head → Sibling Odds + mass-preserving residual + typographic
vetoes. Dual T4, ~8.8 h, internet off, Kaggle-only assets.

## 3. The four named mechanisms decoded

- **PB115 hybrid** (`lumibee/ntl-prefixb-full-115`): 54 per-model likelihood
  features + 61 paired token-aligned GLM/Flash differences = 115 columns. The
  stage fits **55% LogisticRegression(C=0.025) + 45% mean of 3 LightGBM seeds**
  on train, blends with the reader logits at `hybrid-alpha` 0.45–0.60, with a
  3-way marginal GLM log-odds override and 40% coverage cap.
- **Residual sibling gating**: `pngy_residual.py` (mass-preserving log-ratio
  adjustment inside a model family), Sibling Odds (weight 0.55, margin 0.8,
  ranjeet258), All-GLM-Out / guarded-Fable returns, em-dash/apostrophe vetoes.
- **54-feature GLM vote** (`lightningv08`): when PB115 changes the GLM sibling,
  the older 54-feature classifier arbitrates; GPT correction only when the
  Qwen3.8-27B reader prefers the alternative. Dev/held-out panels (1770/390)
  claim +6/+3 net correct — but the same kernel's V25/V26 **scored 0.723/0.725**,
  i.e. the correction lost on the real board.
- **The Model Lineup** (`areebbb`): just the weighted reader ensemble, with
  `hybrid-alpha 0.45→0.50`, centred-twin weight `0.35→0.70`, and GSQ-27B switched
  **off** (0.0). Its controlled ablations find coverage alone worth 0, alpha
  0.25→0.35 worth +0.004, Qwen 3.5%→4% worth −0.005, run noise ±0.001–0.002.

## 4. Addability verdict

| Item | Size | Local? | Verdict |
| :--- | :--- | :--- | :--- |
| GLM IQ3_XXS GGUF segments (25 files) | ~145 GB for part A alone | no | **Not addable locally**; Kaggle-only, needs dual T4 |
| Kaggle model attachments (Qwen/Llama) | multi-GB | partly (HF cache) | Kaggle-hosted mirrors; adapters/heads are the real blockers |
| L24 / Q14 / two-stage adapters | 180 MB–>1.3 GB | mostly yes (`dhruv_fold`, `utkarsh`, `lora_heads`) | Already covered by our OOF work |
| `kirilltym/ntl-spectral-style-heads-paired-4404` | 34 MB | yes (`new_oof3/night24_readout_banks/`) | `full_fit=true`, no OOF — previously rejected |
| `josephadamski91/ntl-atlas-qwen3-8b-v1` | 441 MB | no | Adapter only, needs Qwen3-8B base; no train OOF |
| `lumibee/ntl-prefixb-full-115` | **2.75 MB** | **no → downloaded** | **Only genuinely new portable artifact** |

## 5. New download

`kaggle datasets download -d lumibee/ntl-prefixb-full-115 -p
assets/inputs/new_oof5/lumibee_prefixb115 --unzip` (CC0-1.0) produced
`flash_features.csv` (2699×25), `glm53_features.csv` (2699×25),
`paired_token_features.parquet` (2699×61) and `spec.json` — keyed by the 2699
official train `id`s. No labels, no OOF probabilities. It enables a faithful,
prompt-grouped OOF refit of the PB-115 head **on train only** (no GPU), which can
then be guard-checked on our canonical k=2 gate. It must not be scored in-sample.

`kirilltym/...` was attempted too but hit a `storage.googleapis.com` SSL error
and is redundant (already local, no OOF). Pre-existing files in
`assets/inputs/new_oof5/` (honest L24 OOF dumps dated 2026-11-29, `olmo2_native24/`)
belong to other work and were left untouched.

## 6. Bottom line

**No new portable OOF matrix or readout that we lack.** The 0.730-class public
kernels gain their score from a shared Kaggle-only dual-T4 pipeline plus
leaderboard-tuned blend weights, not from a downloadable artifact. The decision
rules themselves are pure Python and are already represented in our experiment
history — and at least one (GPT agreement correction) measurably lost on the LB.
Areeb's notebook independently corroborates our central protocol finding: four
changes with positive prompt-grouped OOF gains all lost on the board.

**Recommended next step (not taken here):** fit the PB-115 head under
prompt-grouped folds using the 2.75 MB train feature matrix, produce an honest
OOF signal and run it through `guarded_accept` (outer0 F1<0.75, corr<0.88,
cross-fitted gain>+0.005) on a campus GPU — never submit without KπX's green light.

Extraction commands and full dependency arrays:
`assets/outputs/public_notebook_mining_meta.json` → `extraction_commands`,
`notebooks[].dependencies`.
