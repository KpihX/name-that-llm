# Deployability design — HGB clean stack as a v52-derived notebook (phase 2)

**Date:** 2026-12-10 ~00:30 CET. **Status: design only — READ ONLY.**
No notebook built, no Kaggle push, no submission. Sources read by plain file
viewing (no execution): `repo-nimda/nbs/Name_That_LLM.ipynb` (APEX v8, 34 cells),
`repo-nimda/nbs/Name_That_LLM_v52_v1port.ipynb` (46 cells, current
`kernel-metadata.json` `code_file`), `repo-nimda/nbs/README.md`,
`repo-nimda/nbs/kernel-metadata.json`, `code/lora_heads_report.md`,
`code/night_hgb_report.md`, `code/night_phase2_f1.json`.
The stack to deploy is the phase-2 clean stack (see `code/night_phase2_report.md`
for its scores): HGB on 7 clean-provenance signals only —
`lora_fivefold_center`, `lora_s7_center`, `lora_utkarsh`, `lora_dariush`,
`lora_tokattn_debl23`, `lora_fivefold_plain`, plus a fresh TF-IDF word+char
LogReg OOF. All 6 LoRA signals are F1-PASS (per-outer-fold argmax accuracy
< 0.75; worst fold 0.6048, fivefold outer0).

## 1. What the base notebook is (the thing a v53 would derive from)

- **APEX v8** (`nbs/Name_That_LLM.ipynb`, 34 cells) is the mandatory base
  (README: "All future candidate submissions must build upon or branch from
  this notebook"). Public LB 0.696 (ref 58520656, 2026-11-18). v43–v52 all
  keep cells 0–33 verbatim and append new cells.
- **Hardware/limits:** dual Kaggle NVIDIA T4, internet OFF, 9 h hard limit.
  Cell 3 sets `RUN_LIMIT_S = 7.5 h` and `FINAL_LOGITS = /kaggle/temp/final-logits.npz`.
  Comment in cell 3: "S10 measured at ~2.25 h for 1,200 rows (~6.2 h at 4,000);
  V1 owns the last ~1.3 h". `FAST_COMMIT = len(test.csv) < 50` (sample test)
  writes a dummy all-`gpt-5.5` submission and only smoke-tests the prefit core.
- **Structure:** cell 3 (init) resolves every model/adapter path under
  `/kaggle/input` by glob and asserts byte sizes; it unpacks the
  `ntl666-prefit` core, stages the Llama-3.1-8B base to `/tmp`, and prints the
  resolved paths (`B8` Qwen3-8B base, `B14` Qwen3-14B base, `B25_14`, `BL`,
  adapter lists `AQ8V5`/`AQ14V5`/`ALL8V5` = 5 fold adapters + final each,
  `NATIVE` Qwen-3-Embedding-8B 5-fold heads, `PREFIT`, `GSQ_ASSETS`,
  `DEB` DeBERTa-v3-large). Later cells `%%writefile` helper modules
  (`pipe.py`, `gauss.py`, `atlas_infer.py`, `native_q8.py`, `ntl660_readout.py`,
  `gsq_*.py`, `qwen_groups.py`, `infer.py`, `comp_stack.py`), run
  `comp_stack.py` then `infer.py` as subprocesses (dual-GPU pipelining,
  `NTL_PIPE_WORKERS=1`), and verify the submission (`id`/`model` schema,
  row-count parity, class distribution).
- **Fusion (cell 29, `MODELS` + `infer.py` args):** `q14v5` (Qwen3-14B LoRA,
  w 3.0, bs 8, max_len 384), `q8v5` (Qwen3-8B LoRA, w 2.0, bs 16), `q25_14`,
  `deb`, plus native Qwen-3-Embedding heads (`--native_share 0.40`,
  `--native_cent 1`), GSQ-27B (`--gsq_share 0.03`), Sinkhorn 0.30 / target
  mix 0.35, `--adapt_w 1.0 --adapt_thr 0.15`. `infer.py` writes
  `submission.parquet` and `--save_final_logits FINAL_LOGITS`. Later
  versions (v43–v49) append cells that read `FINAL_LOGITS`, apply a bounded
  delta, and rewrite the submission.
- **Attached inputs (v52 `kernel-metadata.json`):** 29 dataset sources +
  9 kernel sources + the competition. Relevant here: the metadata ALREADY
  attaches `zbigniewkirchner/ntl-qwen3-8b-lora-claude-head` (fold0 + final
  only), `lucasboesen/name-that-llm-train-lora24-s7` and
  `lucasboesen/name-that-llm-train-tokattn` (kernel sources),
  `nishantdahal/ntl-two-stage-lora` (two-stage adapters), and
  `josephadamski91/ntl-atlas-qwen3-8b-v1` (Qwen3-8B base). It does NOT attach
  `swaroopmeher/ntl-public-heads` (the 2.15 GB bundle the clean OOFs came from).

## 2. What the HGB stack needs at test time, signal by signal

The stacker itself is trivial (see §4). Everything hard is reproducing the
7 test-time signals. Train OOFs are (2699, 18); test is ~4,000 passages
(local `test.csv` is a 3-row sample with columns `id`, `text` only).

| # | signal (train OOF BA) | test-time recipe | assets needed (not in v52) |
|---|---|---|---|
| 1 | `lora_fivefold_center` (0.5964) | Qwen3-8B + 5 fold adapters → 32768-d features (8 layer pools × 4096) → per-fold `center_coef` readout → average the 5 fold readouts | 5 fivefold adapters + 5 `readouts.npz` |
| 2 | `lora_fivefold_plain` (0.4816) | same features as #1, `plain_coef` readout | same as #1 (no extra pass) |
| 3 | `lora_s7_center` (0.5960) | Qwen3-8B + 5 s7 adapters → features → `center_coef` | 5 s7 adapters + 5 `readouts.npz` |
| 4 | `lora_dariush` (0.4804) | same features as #3, `plain_coef` readout | same as #3 (no extra pass) |
| 5 | `lora_utkarsh` (0.5594) | two-stage Qwen3-8B: stage-1 LoRA forward, stage-2 head | stage-1/2 adapters + stage-2 inference code (new module) |
| 6 | `lora_tokattn_debl23` (0.4108) | tokattn model forward on test | tokattn model + inference code (new module) |
| 7 | TF-IDF LogReg (0.2971) | fit word+char TF-IDF + LogReg on train.csv inside the notebook, transform test | none (train.csv is competition input) |

Notes per signal:

- **#1–#4 — adapters are the open question (U1).** The public-heads bundle
  contains features + readouts, NOT adapters. The fivefold adapters' location
  is unverified: candidates are `dhruvtibarewal/nlm-l24-adapters` /
  `nlm-l24-adapters-v5` (attached; but those hold the `q8v5`/`q14v5`/`ll8v5`
  fold adapters used by the v8 pipeline, a different run) and the
  `train-lora24-s7` kernel's outputs (s7 only, if it saved adapters).
  Each adapter is ~116 MB (claude-head scale); 10 adapters ≈ 1.2 GB if a slim
  dataset must be published. If the fivefold adapters cannot be located, #1/#2
  cannot be reproduced at test time at all — the stack would have to be
  re-validated without them.
- **#1–#4 — readouts.** `center_coef`/`plain_coef` are (18, 32768) float32
  ≈ 2.36 MB each; 10 `readouts.npz` ≈ 44 MB total. Do NOT embed in the
  notebook: v40's push failed (400 Bad Request) at 2.9 MB notebook /
  2.688M-char base64 cell. Follow the v41 pattern instead: publish a slim
  Kaggle dataset (readouts only) and locate it at runtime with
  `glob('/kaggle/input/**/readouts.npz')`, or attach the whole
  `swaroopmeher/ntl-public-heads` (2.15 GB — wasteful, and it also carries
  330 MB of train features the notebook never needs).
- **#1–#4 — fold averaging vs final adapter.** The OOF recipe applies each
  fold's readout to its own held-out rows. At test time there are no held-out
  rows: the faithful analogue is to run all 5 fold adapters and average the 5
  readouts (5× the extraction cost of one adapter set). The cheaper analogue
  is the `final` adapter + final readout (1 pass; the claude-head dataset
  ships one, trained on all 2699 rows — legitimate at test time, no test
  labels involved). Whether a final adapter exists for the lora24 runs, and
  how close final-readout scores are to fold-averaged readouts on train, is
  unmeasured (U4) — measurable locally on train features if the final
  adapters/readouts are located.
- **#5 — utkarsh two-stage.** Config recovered from the downloaded artifacts
  (`cfg.json`): r=16, alpha=32, s1 1 epoch lr 1e-4, s2 2 epochs lr 5e-5,
  max_len 447, eval_bs 8, seed 42, labels in CLASSES order. Adapters are
  already attached (`nishantdahal/ntl-two-stage-lora`); what is missing is the
  stage-2 inference code — it is not in the v8 notebook and would be a new
  `%%writefile` module, plus a check that the stage-2 head's expected feature
  layout matches what the notebook extracts. The precomputed stage-2 valid
  logits are train-only and cannot be reused on test.
- **#6 — tokattn.** Least documented of the seven: the OOF is precomputed
  probabilities from the public-heads bundle; the model/training kernel is
  `lucasboesen/name-that-llm-train-tokattn` (attached as a kernel source).
  Its test-time recipe, input features and runtime are all unmeasured (U5);
  reading that kernel is a prerequisite.
- **#7 — TF-IDF.** Free. v45 already trains TF-IDF word(1,2)+char_wb(3,5) +
  LinearSVC at runtime inside the notebook; the same pattern with LogReg
  C=1.0 costs ~1–2 min on CPU for the fit (measured locally: 14–20 s per
  fold on this VM) plus seconds to transform 4,000 test rows. Fit on
  train.csv only (competition input, always present).

## 3. The hard problem: group centering without `prompt_id`

The center signals (#1, #3) are the stack's best inputs, and their entire
edge over the plain readouts comes from centering (0.596 vs 0.482). The OOF
centering used the TRUE prompt groups (150 prompts × ~18 rows). The hidden
test has no `prompt_id` column — only `id` and `text` — so test-time
centering must infer the groups from the text alone. Two in-repo precedents:

- **v43 famspec (cell 37):** label-free k=100 groups from test passage text —
  TF-IDF word(1,2)+char_wb(3,5), cosine similarity,
  `AgglomerativeClustering(linkage="average")`, groups of size ≥ 2, subtract
  group means, then apply the head. CPU-cheap, no GPU, no new dataset.
- **v8 `qwen_groups.py` (§8, "Dense Semantic Prompt Geometry"):** embeds test
  passages with Qwen-3-Embedding-8B (last-hidden-state at EOS, L2-normalised)
  and clusters with `--group_sim 0.70`; `infer.py` already calls this for
  intra-group alignment. Reuses an embedding pass the pipeline already does,
  but those groups were tuned for a different purpose and their fidelity to
  true prompts is unmeasured.

**Fidelity gap (the decisive unknown, U3).** The OOF numbers 0.5964/0.5960
were measured with TRUE groups. With inferred groups the center gain will be
smaller, and wrong groupings can hurt (centering subtracts the wrong mean).
This is measurable on CPU before any notebook work: take train, hide
`prompt_id`, infer groups from text (v43 TF-IDF clustering), recompute the
centered signals from the stored per-fold features + readouts, and rescore.
If inferred-group centering keeps most of the +0.11 over plain, the design
is viable; if it collapses toward plain, the stack must be re-validated with
plain-only signals (a weaker, different stack) or dropped. The hidden test
presumably has the same structure as train (each prompt answered by all 18
models → ~222 prompts × 18 ≈ 4,000 rows), so inferred groups of ~18 are
plausible — but prompts are unseen and passages differ, so clustering quality
cannot be assumed.

## 4. The stacker at runtime (the easy part)

- **Fit:** HGB on 2699 × 126 z-scored features — seconds on CPU. Two options:
  (a) fit inside the notebook from the 7 attached train OOFs (2.7 MB total,
  slim dataset); (b) ship a fitted model as an external file (v41 pattern;
  a 100-tree × 31-leaf HGB serialises to tens–low-hundreds of KB with joblib).
  Option (a) is more transparent and self-verifying; option (b) is faster.
- **Predict:** `predict_proba` on ~4,000 × 126 — milliseconds.
- **Scaling fidelity (v48 lesson):** the stacker was fitted on row-wise
  z-scored (`normz`) signals; test signals MUST be z-scored identically
  before `predict` — v48 exists precisely because z-space weights were once
  applied to raw deltas. The transform is label-free (per-row mean/std), so
  it is safe at test time.
- **How the stack output is applied — decision point.** Two patterns exist:
  (a) **bounded delta on `FINAL_LOGITS`** (v43–v49 convention): blend the
  stack log-probs into the v8 base logits with a pre-declared weight, a
  `max_changed` guard (0.25–0.30 of argmax flips vs the v8 base), and a
  no-op fallback on any missing/non-finite input. This is the safe default
  while test-time signals are reconstructions of the OOF recipe, not
  identical to it. (b) **full replacement:** the stack's argmax becomes the
  submission. Only justified if the stack's validated score beats the v8
  base by a margin that survives the reconstruction gap — see §6.
- **Preflight gates that would apply** (repo convention, README):
  canonical k=2 gate > BASELINE CV 0.751648; F1 outer accuracy < 0.75
  (now verified for all 6 LoRA signals — worst fold 0.6048); F2 correlation
  < 0.88; F3 gain; REF 0.7436545527933395 reproduced exactly; zero PII;
  all code cells `ast.parse` OK; notebook < 300 KB (v41 pattern, not v40's
  2.9 MB); distinct code hash.

## 5. Runtime budget — the binding constraint

The v8 pipeline already uses ~6.2 h of the 7.5 h `RUN_LIMIT_S` at 4,000 rows
(S10 measurement in cell 3), leaving ~1.3 h for the V1 stage. The HGB
addition, costed honestly:

| added work | estimate | basis |
|---|---|---|
| Qwen3-8B feature extraction, fivefold adapters (5) | ~1 × q8v5 pass | same base, same max_len 384, 5 adapters vs q8v5's 5+final |
| Qwen3-8B feature extraction, s7 adapters (5) | ~1 × q8v5 pass | same as above |
| utkarsh two-stage forward | ~1 × q8v5 pass | bs 8, max_len 447 |
| tokattn forward | unknown (U5) | — |
| TF-IDF fit + transform + HGB fit/predict | minutes | measured locally |
| TF-IDF group inference for centering (v43 recipe) | minutes, CPU | v43 precedent |
| embedding group inference (qwen_groups.py) | one more embedding pass | already in pipeline |

The per-pass cost of a Qwen3-8B LoRA feature extraction on 4,000 rows on a
T4 is **unmeasured in isolation (U2)** — the 6.2 h figure is for the whole
v8 pipeline, not per stage. If one q8v5-scale pass is ~40 min, three more
passes are ~2 h and the notebook exceeds 9 h. Mitigations, in order of
preference:

1. **One extractor, adapter swapping.** Don't add three `MODELS` entries to
   `infer.py`. Write one lightweight module that loads Qwen3-8B once and
   swaps the 10 adapters sequentially (plus utkarsh stage-1), reusing the
   tokenisation and the 8-layer pooling from `atlas_infer.py`. This is the
   single biggest saving; it needs `atlas_infer.py` read closely first.
2. **Drop one of the two near-duplicate runs.** fivefold-center and
   s7-center are 0.5964 vs 0.5960 and almost certainly highly correlated;
   re-validate a 5-signal stack (one run only) locally — if the loss is
   < 0.005 grouped BA, ship one set and halve the extraction cost.
3. **Final adapters instead of 5 fold adapters** (see §2, U4) — 1 pass per
   run instead of 5, if the fidelity check passes.
4. **Cut something from the base.** The GSQ-27B stage (`--gsq_share 0.03`)
   is the most expensive and least valuable stage in the v8 pipeline; if
   budget surgery is needed, it is the first candidate — but that changes
   the v8 base itself and its scored 0.696, so it needs its own A/B reasoning.
5. **Standalone notebook (rejected for now).** A second kernel that only
   computes the HGB signals and submits the stack alone would fit in 9 h,
   but it would lose the v8 base logits as blend anchor and fallback, and
   the stack alone (local grouped BA — see phase-2 report) is not expected
   to beat the v8 base on its own. Only worth revisiting if the stack's
   local score turns out far above the base.

## 6. Verdict — deployable? Not yet

**Deployability verdict: NO-GO as a build today; GO for the three cheap
measurements that decide it.** The stacker is trivially deployable; the
signals are not yet proven deployable. Blocking items, in order:

1. **U3 — inferred-group centering fidelity.** CPU simulation on train
   (hide `prompt_id`, v43 clustering, recompute center signals, rescore).
   Decisive: if the center gain survives, the design works; if not, the
   stack needs re-validation as plain-only.
2. **U1 — adapter locations.** Fivefold adapters (and s7, if not in the
   training kernel's outputs) must be found or the corresponding signals
   dropped and the stack re-validated.
3. **U2 — per-pass extraction time.** Time one Qwen3-8B LoRA pass on 4,000
   rows (Kaggle log from a v8 run, or an X-machine GPU timing) to cost §5.
4. **U5 — tokattn + utkarsh stage-2 recipes.** Read the two training
   kernels; if either needs a new GPU stage of unknown cost, consider
   dropping that signal and re-validating (both are individually weak:
   0.4108 and 0.5594; the stack's value is concentrated in the two center
   signals + utkarsh).
5. **U7 — the score gate. MEASURED 2026-12-10 ~00:25 CET: the clean stack
   scores grouped BA 0.6024 / k=2 0.6048 [0.5878, 0.6237] — it FAILS the
   gate (BASELINE CV 0.751648, v8 REF 0.7437) by −0.15. The stack passes F1
   but is not a preflight-plausible candidate, so the runtime surgery in §5
   is not worth doing for this stack. The notebook build is NO-GO on score
   grounds as well as on U1–U5. See `code/night_phase2_report.md` §3 for
   what is still missing (leakage-free orthogonal signal, GLM fix).

**Recommended sequence:** (1) finish phase-2 scoring; (2) U3 simulation
(CPU, hours at most, decisive); (3) U1 adapter hunt; (4) U2 timing;
(5) only then write the v53 cell layout (v52 cells 0–33 verbatim + appended
HGB cells in the v43–v49 style: external head files, bounded delta,
`max_changed` guard, no-op fallbacks, `FAST_COMMIT` smoke path).

## 7. Datasets to attach (delta vs v52's 29)

- **Slim readouts dataset (~44 MB):** the 10 `readouts.npz`
  (fivefold outer0–4 + s7 job_0–4, `center_coef` + `plain_coef` each).
  Preferred over attaching all of `swaroopmeher/ntl-public-heads` (2.15 GB).
- **Slim stack dataset (~3 MB):** the 7 train OOFs + the fitted HGB (or
  refit in-notebook) + `night_clean_hgb_meta.json` for the in-notebook
  self-check (reproduce the grouped BA before predicting).
- **Adapter dataset (TBD, ~1.2 GB if 10 adapters):** only if U1 fails to
  find the adapters in an already-attached dataset.
- **No change to the 29 existing v52 sources** — the HGB stack is an
  addition to the v8 base, not a replacement; dropping a base source would
  change the scored 0.696 pipeline.
- **U8 (unverified):** total Kaggle input size / attach limits with 2–3
  added datasets on top of v52's 29 (which already include multi-GB models).
