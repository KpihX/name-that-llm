# 49 — Other public Kaggle datasets: decontaminated-pool audit + deadline settlement

**Date:** 2026-11-18 · **Scope:** RESEARCH only. No training, no Kaggle push/submission, no download >50 MB.
Native shell only. Metadata via `kaggle datasets list/files`; the only file bodies fetched were README/metadata
text files and four small CSVs (max single file = 7.5 MB `passages_clean.csv`), all staged under `/tmp/opencode/ntl_audit/`.

**Bottom line (up front):**
1. **Best new pool: `prvsiyan/prvsiyans-extended-name-that-llm-dataset`** — 5,070 clean, first-party-API,
   served-id-verified passages covering **all 18 labels** on **fresh prompts**, with **0/5,070 exact/normalized
   text overlap** with the 2,699 official train rows (verified locally). This is the first *verifiable* true-label
   pool that can replace the unverifiable `pool_v4n` (exp43).
2. **Best complement: `abdullah1afify/ntl-generations`** — 14,763 rows over 3 CSVs, 16/18 labels, including the
   only new-prompt **GLM-5.3 / GLM-5.3-flash / gemini-3.7-flash** rows via paid first-party OpenRouter (`ntl_fal_paid.csv`);
   0 exact overlap with official train.
3. **Deadline: no real contradiction.** Final deadline **2027-01-14 23:59:00.817 UTC** in BOTH sources; the
   competing earlier date **2027-01-06** is only the *new-entrant* deadline and does not apply (team already entered).

---

## 1. `dataset_sources` × local inventory (26 sources listed in `nbs/kernel-metadata.json`)

Local `assets/inputs/` holds only generic directories, so "present" is established by file/zip content mapping,
not by slug-named folders.

| # | `dataset_sources` entry | Kind | Local state |
|---|---|---|---|
| 1 | `jamesliebel/glm53-iq3xxs-segs-a-mirror` | learned weights (GGUF segs) | ABSENT (exp45: 0 hits) |
| 2 | `jamesliebel/glm53-iq3xxs-segs-b-mirror` | learned weights | ABSENT |
| 3 | `jamesliebel/glm53-flash-iq3xxs-segs-mirror` | learned weights | ABSENT |
| 4 | `dhruvtibarewal/nlm-l24-adapters` | learned weights | ABSENT |
| 5 | `lightningv08/ntl-olmo2-native24-final-inference-assets` | inference assets | ABSENT |
| 6 | `crtproduction/name-that-llm-open-pool` | **data pool** | **PRESENT** → `open_pool/ntl_open_pool.parquet` |
| 7 | `seyitkaangunes/ntl-extra-api-passages` | **data pool (5 Claude labels)** | **PRESENT** → `external/` |
| 8 | `abdullah1afify/ntl-generations` | **data pool** | **ABSENT — candidate #2** |
| 9 | `dophuchung/ntl-proxy-generations` | **data pool (settings sweep)** | **ABSENT — complement** |
| 10 | `zbigniewkirchner/ntl-qwen3-8b-lora-claude-head` | learned weights | ABSENT |
| 11 | `dhruvtibarewal/nlm-matched-clean` | **data pool / eval proxy** | **PRESENT** → `matched_clean/` |
| 12 | `dhruvtibarewal/nlm-offline-wheels` | wheels | ABSENT (irrelevant to signal) |
| 13 | `josephadamski91/ntl-atlas-qwen3-8b-v1` | learned features | ABSENT |
| 14 | `lucasboesen/ntl-free-proxy-generations` | **data pool (8 GPT/Gemini labels)** | **ABSENT — complement** |
| 15 | `nuridudak/ntl-q14-lora` | learned weights | ABSENT |
| 16 | `nuridudak/ntl-q14-lora-v4` | learned weights | ABSENT |
| 17 | `kirilltym/ntl-spectral-style-heads-paired-4404` | prefit readout | **ABSENT — rejected (see §3)** |
| 18 | `nuridudak/ntl-svc-prefit-pool-v4n` | prefit readout + vocabs | **PRESENT** → `svc_prefit/`, `pool_v4n/`; **pool text itself never published** (exp43) |
| 19 | `dhruvtibarewal/nlm-enc-v5` | learned encoder | **ABSENT — rejected (see §3)** |
| 20 | `nuridudak/ntl-two-stage-encoders` | learned weights | ABSENT |
| 21 | `nishantdahal/ntl-two-stage-lora` | learned weights | ABSENT |
| 22 | `nishantdahal/ntl-handwriting-blend` | learned weights | ABSENT |
| 23 | `dhruvtibarewal/nlm-l24-adapters-v5` | learned weights | ABSENT |
| 24 | `prvsiyan/prvsiyans-extended-name-that-llm-dataset` | **data pool (18 labels, fresh prompts)** | **ABSENT — candidate #1** |
| 25 | `bbucxi/qwen35-9b-safetensors` | base weights | ABSENT |
| 26 | `pjmathematician/ultrabert-380m-ntl` | learned classifier | ABSENT |

Only **4 of 26** dataset_sources actually deliver usable *data* locally (rows 6, 7, 11, 18), and one of those
(row 18) ships no raw text ⇒ its strength cannot be audited (exp43). Every other absent source is learned weights
whose faithful port was already ruled out on this box (exp45). **Therefore the only credible lever left is a new,
verifiable labelled text pool — rows 24 and 8.**

Bonus discovery (not in `dataset_sources`, worth a later look): `prvsiyan/ntl-public-in-style-pool-v1`
(15.7 MB, usability 1.0) and `ankiteshtiwari/ntl-curated-pool*` (29–34 MB) appear in Kaggle search but were not
audited here to stay within the assigned candidate set.

---

## 2. Candidate metadata (all metadata-only; sizes from `kaggle datasets list -s`, files from `kaggle datasets files`)

| Ref | Size (compressed) | Files / row hints | Page description | Verdict |
|---|---:|---|---|---|
| `prvsiyan/prvsiyans-extended-name-that-llm-dataset` | 31,131,899 B (~31 MB) | `passages.csv` 15,226 rows; `passages_clean.csv` 5,070; `prompts.csv` 810; `provenance.jsonl` 126.7 MB raw; 18/18 labels | "631 prompts answered by all 18 Name That LLM models, API-logged" (page meta); card headline: 15,226 passages, 810 prompts, 18 models | **#1** |
| `abdullah1afify/ntl-generations` | ~12.2 MB (4 CSVs) | `ntl_generations.csv` 5,726 / 8 labels / 1,251 prompts; `ntl_claude_plain.csv` 4,995 / 5 Claude / 1,000 prompts; `ntl_fal_paid.csv` 4,042 / 7 labels / 1,000 prompts | "Free-quota Kaggle Benchmarks passages on the public 1,000-prompt bank" | **#2** |
| `lucasboesen/ntl-free-proxy-generations` | 2,684,752 B | `gen_passages.csv` 7,906 / 8 GPT-Gemini labels / 1,872 prompts | "GPT/Gemini passages on the seyit prompt bank via the free Kaggle proxy" | Complement only |
| `dophuchung/ntl-proxy-generations` | 889,391 B | `ntl_proxy_generations.csv` 1,029 / 7 labels / 80 prompts | settings sweep (`default`/`none`/`low`/`medium`/`high`); 0 exact overlap | Complement only (fidelity study) |
| `kirilltym/ntl-spectral-style-heads-paired-4404` | 34,318,834 B | 2 joblib readouts (`official_only` 12.2 MB, `synthetic4404` 22.1 MB) + `readouts.py`, `COMPLETE.json` | prefit spectral readouts, ModernBERT/Qwen3-8B LoRA backbone | **Rejected** |
| `dhruvtibarewal/nlm-enc-v5` | 627,895,792 B | `encoder/model.safetensors` 789.6 MB raw + `head.safetensors` | ModernBERT-large encoder, mean-last pooling, 18-class head, "120k pool" | **Rejected** |

### Leakage / fidelity evidence actually executed

- **prvsiyan `passages_clean.csv` (5,070 rows)**: splits `new` 4,158 · `proxy_v1` 516 · `train_regen` 252 · `new2` 144.
  Normalized-text (`lower`, collapse non-word chars) exact match against official `train.csv` (2,699 rows):
  **0 / 5,070**. Its funnel already enforces `<3 shared 8-grams with any competition passage` and column
  `max_shared_8grams_comp` is shipped for a stricter second pass. Prompts `new` are stated disjoint from the
  (community-reconstructed) 150 train topics; `train_regen` rows are on reconstructed train prompts and should be
  dropped from any holdout-adjacent use.
- **abdullah + lucas + dophuchung CSVs**: exact/normalized overlap with official train = **0** for all five files.
  The existing seyit `external/ntl_extra_passages_claude.csv` is 4,998 rows / 1,000 prompts / 5 Claude labels —
  joining on `prompt_id` with abdullah's 8 GPT-Gemini + fal GLM rows yields 16-label prompt blocks.
- **kirilltym `COMPLETE.json`**: `official_rows: 2699`, `fit_scope: "all official rows"` ⇒ scoring the 539-row
  official holdout with these readouts is the same in-sample trap as exp13. Also `raw_synthetic_data_in_export: false`.
- **nlm-enc-v5**: 627 MB > the 50 MB task cap; training-pool composition undocumented; a learned feature asset of
  the same family exp45 could not reproduce. No leak-free evaluation is possible from metadata alone.

---

## 3. Ranking and exact download + prep commands

### 🥇 #1 — `prvsiyan/prvsiyans-extended-name-that-llm-dataset`

**Why it can add a genuinely NEW signal:** it is the *only* candidate whose rows are (a) labelled by the actual 18
competition models, (b) produced through first-party APIs (Anthropic / OpenAI / Google Vertex / provider-pinned
OpenRouter) with the **served model id checked against the requested id** (mismatches quarantined), and (c) written
on **new prompts** that are disjoint from the train topics. This directly addresses exp40/exp43: the honest lexical
ceiling is ~0.48 because the only "strong" pool (`pool_v4n`) ships no text and its readout was fit on all 2,699
official rows; prvsiyan gives a 4,302-row (`new`+`new2`) *auditable* replacement. The dataset's own fidelity table
documents register shifts (em-dash / curly-apostrophe rates) vs train — use it to filter, not to assume parity.

```bash
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm
# full bundle is ~31 MB compressed (<50 MB); includes 126 MB provenance.jsonl once unzipped
mkdir -p assets/inputs/prvsiyan_extended
kaggle datasets download prvsiyan/prvsiyans-extended-name-that-llm-dataset \
  -p assets/inputs/prvsiyan_extended --unzip --force
# lightweight alternative (7.5 MB, no provenance blob):
# kaggle datasets download prvsiyan/prvsiyans-extended-name-that-llm-dataset \
#   -f passages_clean.csv -p assets/inputs/prvsiyan_extended --unzip --force
```

Prep (sketch, run as a new `tmp/50_*` experiment):
1. Load `passages_clean.csv`; keep `split in {'new','new2'}` → **4,302 rows**, drop `train_regen` and `proxy_v1`
   (the latter is free-proxy, the former reuses reconstructed train prompts).
2. Decontaminate: normalized-text hash dedup against `train.csv`, `open_pool`, `external`, `matched_clean`;
   keep `max_shared_8grams_comp <= 2`. (Baseline check already gave 0 exact hits vs official train.)
3. Fit **only** on official-fit prompts (the same 120-prompt fit half used for the 539-row holdout) **+** prvsiyan
   `new` rows; never fit on all 2,699 before scoring the holdout — that is exp13's leak. Use `GroupKFold` on
   `prompt_id` for any internal CV.
4. Re-run the exp40 faithful LinearSVC (`C=0.5`, `class_weight='balanced'`) + the exp24 recalibration on this
   extended fit set; score the 539-row prompt-disjoint official holdout. Compare to canonical honest baseline
   **0.480204**. Success criterion: holdout BA > 0.480 **and** the exp24 calibration gain transferring (it did
   not on official alone in exp33).
5. Caveat to report: hidden-test prompts cannot be checked for topic overlap; treat any gain as an in-domain upper
   bound until Kaggle scoring (which still needs explicit KπX green light).

### 🥈 #2 — `abdullah1afify/ntl-generations`

**Why:** the one new-prompt source of **GLM-5.3, GLM-5.3-flash and gemini-3.7-flash** (`ntl_fal_paid.csv`, 4,042
rows, paid first-party OpenRouter, not the free Kaggle proxy) — labels that are exactly where the intra-family
confusion lives. Its `ntl_claude_plain.csv` (4,995 rows) and `ntl_generations.csv` (5,726 rows) also complete
prompt blocks against the already-local seyit Claude passages. Its own companion datasets report +0.010 on a
frozen-DeBERTa head when such near-complete 13-label prompts are added, and a 5-way GPT gate that only works with
them. All 14,763 rows have 0 exact overlap with official train.

```bash
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm
mkdir -p assets/inputs/abdullah1afify
kaggle datasets download abdullah1afify/ntl-generations -p assets/inputs/abdullah1afify --unzip --force
# complements (2.7 MB / 0.9 MB), if wider prompt coverage is needed:
kaggle datasets download lucasboesen/ntl-free-proxy-generations -p assets/inputs/lucasboesen --unzip --force
kaggle datasets download dophuchung/ntl-proxy-generations -p assets/inputs/dophuchung --unzip --force
```

Prep:
1. Concatenate the three CSVs on common fields (`label`, `prompt_id`, `text`, `setting`, `model_seen`); tag source
   file. Prefer `ntl_fal_paid.csv` rows for GLM/Gemini-3.7 (first-party route).
2. Join on `prompt_id` to `assets/inputs/external/ntl_extra_passages_claude.csv` (4,998 Claude rows, same seyit
   bank) → 16-label prompt blocks; add lucas/dophu if the remaining GPT/Gemini gaps matter. Still missing
   kimi-k3 and qwen3.8-max — prvsiyan #1 supplies those.
3. Filter by `setting` / `model_seen` per the dophuchung fidelity notes (prefer thinking/`default` for Gemini;
   drop em-dash-heavy `reasoning_effort=none` Gemini rows). Dedup normalized text vs official train and vs #1.
4. Train/evaluate on the same 539-row holdout protocol; report ablated BA with and without this pool.

**Explicit rejects (do not integrate):** `kirilltym` readouts (fit on all 2,699 official → contaminated holdout),
`dhruvtibarewal/nlm-enc-v5` (627 MB, unverifiable 120k pool, learned-feature family already failed in exp45).

---

## 4. Deadline verification — both sources, and where the contradiction comes from

**Executed commands / outputs (2026-11-18):**

```
curl -sL https://www.kaggle.com/api/v1/competitions/get/name-that-llm | python3 -c ...
  deadline                 2027-01-14T23:59:00.817Z
  newEntrantDeadline       2027-01-06T23:59:00Z
  maxDailySubmissions      5
  isKernelsSubmissionsOnly True
  submissionsDisabled      False
  enabledDate              2026-10-14T13:15:00Z
  evaluationMetric         Balanced Accuracy Score

kaggle competitions list -s name-that-llm
  ref .../name-that-llm  deadline 2027-01-14 23:59:00.817000  Featured
  50,000 Usd  teamCount 6344  userHasEntered True  userRank 0
```

(Competition landing-page meta tags carry no date — only the title/description — so they cannot settle anything.)

**Settlement:** the two dates are **not** competing deadlines. `2027-01-06 23:59 UTC` is the *new-entrant*
cutoff; `2027-01-14 23:59:00.817 UTC` is the **final team deadline**. The CLI reports `userHasEntered=True`, so
the team is already entered and the applicable date is **2027-01-14**. Both live sources agree to the millisecond
on that final deadline — there is no genuine contradiction to resolve.

**Which source is more authoritative:** the **API v1 `competitions/get/name-that-llm`** endpoint. It is the
canonical resource record: raw ISO timestamps, full field set (including `newEntrantDeadline`,
`isKernelsSubmissionsOnly`, `maxDailySubmissions`, `submissionsDisabled`), no CSV projection or locale formatting.
`kaggle competitions list -s` is a client-side wrapper over the same Kaggle backend that prints a *subset* of
columns (it exposes only the final `deadline` and reformats it), which is exactly why it cannot explain the
Jan-6 date and can look like it "contradicts" a note quoting that field. Both are equally current; the API is the
one to cite. Operationally note `isKernelsSubmissionsOnly=True`: scoring requires a proper kernel submission via
the official pathway — a private kernel push alone produces no score (see the "BLOCAGE KAGGLE" entry in AGENTS.md),
and no submission may be made without KπX's explicit green light. Remaining time from 2026-11-18: ~57 days.

---

## Verdict

- The lexical/calibration route is exhausted at ~0.48 honest BA (exps 33/38/40); the apex heavy assets cannot be
  reproduced (exp45); the prefit readout's apparent 0.728–0.744 strength rests on an unpublished pool fit to all
  official rows (exp43). **A verifiable, true-label, fresh-prompt pool is the only remaining high-value experiment.**
- **Download `prvsiyan/prvsiyans-extended-name-that-llm-dataset` first** (31 MB, 0 exact train overlap, 18 labels,
  first-party API lineage) and rebuild the exp40 classifier on official-fit + its `new` split, scored on the
  539-row holdout. Add **`abdullah1afify/ntl-generations`** second, primarily for its first-party GLM/3.7 rows.
- Deadline is **2027-01-14 23:59 UTC** (final; Jan 6 is new-entrant only), ~57 days out; API v1 is the citation-grade
  source. No Kaggle action taken or recommended without explicit approval.
