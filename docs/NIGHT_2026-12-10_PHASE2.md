# Night phase 2 — clean-signals stack + deployability design — report (2026-12-10 ~00:30 CET)

Own implementation, CPU only, local VM. Scripts: `code/night_phase2_f1.py`,
`code/night_clean_hgb.py`. No repo script imported or executed, no Kaggle call,
no submission, no leaderboard tuning.

## Protocol

- **Labels**: `resources/name-that-llm/train.csv`, 2699 rows, 150 prompts × 18 models.
  Classes in the order given in the task (claude-fable-5 … qwen3.8-max).
- **Folds**: honest prompt-grouped 5-fold — 150 prompts shuffled with seed 0,
  30 prompts/fold (540/539/540/540/540 rows), the same folds as phase 1.
- **Features**: each OOF signal row-wise z-scored (`normz`, as in phase 1).
  Logits used as-is, probabilities → log, TF-IDF OOF probs → log.
- **Models**: `HistGradientBoostingClassifier(early_stopping=False,
  random_state=0)`, configs `(max_iter, max_leaf_nodes, l2, lr)` =
  (100,31,1.0,0.1) and (200,31,1.0,0.1) — the phase-1 configs.
- **Scores**: (a) grouped argmax balanced accuracy, per fold + overall;
  (b) k=2 protocol exactly as phase 1 / `canonical_gate.score_from_w`
  (non-distinct): per fold, 16 seeds, 2 rows sampled per prompt group, BA on
  sampled rows; 95% CI by bootstrap over the 5 per-fold means (20000 draws,
  seed 7).
- **Runtime**: F1 check ~10 s; clean stack 446 s (TF-IDF OOF ~82 s, HGB fits
  114 s + 249 s), 4 CPUs, sklearn 1.10.

## 1. F1 check on the clean-provenance public-head OOFs

F1 (repo guard): a base signal fails iff its argmax accuracy on a
prompt-disjoint held-out outer fold is ≥ 0.75 (the cTS precedent: outer0
0.8386 → fail). Fold ids come from the downloaded datasets, not from the
inventory JSON (which holds scores only):

- fivefold center: `lora24-fivefold/outer{k}/validation_features.npz` `ids`
  (unicode arrays, `allow_pickle=False`); outers disjoint, 539/540/540/540/540,
  coverage 2699/2699.
- s7 center: `lora24-s7/job_{k}/valid_features.npz` `ids` — object-dtype arrays
  whose payload is a pickle stream. The payload was **never unpickled**: the
  ids were recovered by pure opcode parsing (`pickletools.genops`), after
  disassembly showed the stream contains only `numpy._core.multiarray`
  `_reconstruct` / `numpy.ndarray` / `numpy.dtype` globals plus 540 plain
  12-char hex id strings. Jobs disjoint, 540/539/540/540/540, coverage 2699/2699.
- dariush: `dariush-oof/fold_runB_lucasboesen_lora24_s7.npy` (2699,) int8.
  Cross-check: s7-plain BA by dariush-fold, sorted, is
  [0.4613, 0.4667, 0.4759, 0.4981, 0.5000] — exactly the report's per-job BAs
  [0.4613, 0.4667, 0.4759, 0.4981, 0.5000] — so the dariush fold array is the
  s7 job assignment up to relabelling.
- utkarsh: `utkarsh-two-stage/folds.npy` (2699,) int64, bincount
  [540, 540, 540, 539, 540].

Per-fold BAs reproduce the lora-heads report §4 numbers exactly (fivefold
center 0.6045/0.5926/0.5963/0.5963/0.5926; s7 center
0.5926/0.5988/0.5907/0.5944/0.6037), which validates the fold-id recovery.

| signal | per-outer-fold argmax accuracy | per-fold BA | overall acc / BA | F1 |
|---|---|---|---|---|
| lora_fivefold_center | 0.6048, 0.5926, 0.5963, 0.5963, 0.5926 | 0.6045, 0.5926, 0.5963, 0.5963, 0.5926 | 0.5965 / 0.5964 | **PASS** |
| lora_s7_center | 0.5926, 0.5993, 0.5907, 0.5944, 0.6037 | 0.5926, 0.5988, 0.5907, 0.5944, 0.6037 | 0.5961 / 0.5960 | **PASS** |
| lora_dariush | 0.4759, 0.4620, 0.4667, 0.5000, 0.4981 | 0.4759, 0.4613, 0.4667, 0.5000, 0.4981 | 0.4805 / 0.4804 | **PASS** |
| lora_utkarsh | 0.5407, 0.5704, 0.5537, 0.5751, 0.5574 | 0.5407, 0.5704, 0.5537, 0.5749, 0.5574 | 0.5595 / 0.5594 | **PASS** |

**All four signals pass F1 with wide margins** (worst fold 0.6048 vs the 0.75
threshold; the failing cTS was at 0.8386). No signal was "unknown": fold ids
were known for all four. Machine-readable: `code/night_phase2_f1.json`.

## 2. Clean stack — 7 signals, HGB

Signals (all F1-PASS or freshly fitted in-fold, no outer provenance to check):
`lora_fivefold_center`, `lora_s7_center`, `lora_utkarsh`, `lora_dariush`,
`lora_tokattn_debl23`, `lora_fivefold_plain` + fresh TF-IDF word+char LogReg
OOF regenerated here from train.csv (word 1–2g + char_wb 3–5g, 30k feats each,
LogReg C=1.0; prototype model D recipe; fitted inside each seed-0 grouped fold).
126 features.

Single-signal grouped argmax BA (all rows):

| signal | BA | signal | BA |
|---|---|---|---|
| lora_fivefold_center | 0.5964 | lora_dariush | 0.4804 |
| lora_s7_center | 0.5960 | lora_tokattn_debl23 | 0.4108 |
| lora_utkarsh | 0.5594 | tfidf_word_char_logreg | **0.2971** |
| lora_fivefold_plain | 0.4816 | | |

TF-IDF OOF per-fold: 0.3000, 0.2797, 0.3167, 0.3037, 0.2852 (overall 0.2971,
vs the prototype's 0.2993 on different GroupKFold folds — consistent).

Flat HGB stack:

| config (iter, leaves, l2, lr) | grouped BA overall | per-fold grouped BA | k=2 mean | k=2 95% CI |
|---|---|---|---|---|
| (100, 31, 1.0, 0.1) | 0.5997 | 0.6167, 0.6099, 0.5796, 0.5796, 0.6130 | 0.6006 | [0.5793, 0.6183] |
| **(200, 31, 1.0, 0.1)** | **0.6024** | **0.6222, 0.5988, 0.5889, 0.5815, 0.6204** | **0.6048** | **[0.5878, 0.6237]** |

Best config (200, 31, 1.0, 0.1); its OOF probs are saved as
`code/night_clean_hgb_oof.npy` (also `code/night_clean_hgb_i200_l31_oof.npy`;
i100 saved as `code/night_clean_hgb_i100_l31_oof.npy`).

Guards on the best config:

- **Per-fold spread**: grouped 0.581–0.622, k=2 0.575–0.634. No fold collapses.
- **Per-family recall**: Claude 0.668, Gemini 0.653, **GLM 0.317**, GPT 0.585,
  Kimi 0.587, Qwen 0.747. Worst classes: glm-5.3-flash 0.313, glm-5.3 0.320,
  claude-fable-5 0.356, gpt-5.6-sol 0.400, gpt-5.6-terra 0.480. The GLM
  weakness phase 1 found on 17 signals (0.630) is *worse* here (0.317) —
  the clean stack has no signal that separates the two GLM classes, and no
  +3 delta signals to fix it.
- **F2-style redundancy** (Pearson corr of each signal's flattened z-scores
  vs the stack OOF log-probs): max 0.665 (s7 center), fivefold center 0.664,
  utkarsh 0.615, dariush 0.605, plain 0.601, tokattn 0.570, TF-IDF 0.467.
  **No signal exceeds the 0.88 redundancy flag** — but the flip side is that
  all six LoRA signals are the same Qwen3-8B family and correlate 0.57–0.67
  with the stack: there is no orthogonal signal in the set.

## 3. Verdict — NOT a preflight-plausible candidate

The task's two conditions were: pass F1 **and** beat the baseline CV 0.751648.

| check | result |
|---|---|
| F1 (all 6 LoRA signals, outer-fold acc < 0.75) | **PASS** (worst fold 0.6048) |
| Clean stack grouped BA vs baseline CV 0.751648 | **FAIL — 0.6024, gap −0.1492** |
| Clean stack k=2 vs baseline CV 0.751648 | **FAIL — 0.6048, 95% CI [0.5878, 0.6237], entirely below 0.751648** |
| vs phase-1 20-signal stack (0.8540 / 0.8563) | −0.252 grouped / −0.252 k=2 |
| vs TF-IDF baseline (0.2993 prototype / 0.2971 here) | +0.303 — beaten by a wide margin |
| vs best single clean signal (fivefold center 0.5964) | +0.006 — the stack adds almost nothing |
| vs v8 base REF k=2 0.7437 / scored LB 0.696 | below both; the stack alone would not beat the v8 base |

**So: the clean stack passes F1 but fails the score gate by a wide margin.
It is NOT the first preflight-plausible candidate.** The phase-1 stack's power
came almost entirely from the F1-flagged cTS signal (0.8162 alone) and the
+3 orthogonal delta signals — none of which are in the clean set. The clean
signals top out at ~0.60 individually and the HGB adds only +0.006 over the
best one: stacking near-duplicate Qwen3-8B readouts cannot manufacture the
missing 0.15.

**What is still missing (in order):**

1. **A leakage-free orthogonal signal.** The clean set has no equivalent of
   the phase-1 +3 (s421/s434/pb115), which were worth +0.028 there and fixed
   GLM. Those three have documented OOF provenance (pb115 built strictly
   inside prompt-disjoint utkarsh folds; 421/434 fit on folds≠f + novel pool)
   — the immediate next experiment is an F1-style check on them, and if they
   pass, a clean+3 stack. But even +0.028 would only reach ~0.63, still far
   from 0.7516: the gap needs a genuinely new signal, not a small addition.
2. **A GLM fix.** GLM recall 0.317 (both GLM classes ~0.31–0.32) is the
   stack's open wound — the attack plan's Phase 2 (family head as a
   class-weighted feature, not a hard gate) was designed for exactly this,
   but on the 17-signal stack it only moved GLM 0.630 → 0.657; here the
   starting point is far worse and the family head has less to work with.
3. **A second likelihood scorer from another family** (attack plan Phase 3)
   or another backbone family entirely (no public LoRA-head dataset was found
   for the GLM-4-9B halley features or a Qwen/Kimi-specific head).
4. **Everything in the deployability design still stands** (see
   `code/night_phase2_notebook_design.md`): even if the score gate were met,
   test-time group centering without `prompt_id` (U3), the unlocated lora24
   adapters (U1), the unmeasured per-pass extraction time (U2), and the
   tokattn/utkarsh stage-2 recipes (U5) would still block a build. With the
   score gate failed, the notebook build is doubly NO-GO — do not spend the
   runtime-surgery effort on a 0.60 stack.

## 4. Deployability design (summary)

Full design: `code/night_phase2_notebook_design.md` (read-only inspection of
`nbs/Name_That_LLM.ipynb` / `Name_That_LLM_v52_v1port.ipynb`,
`kernel-metadata.json`, `nbs/README.md`). Headlines:

- Base: APEX v8, 34 cells, dual T4, 9 h limit, `RUN_LIMIT_S` 7.5 h; the v8
  pipeline already uses ~6.2 h at 4,000 rows, leaving ~1.3 h for additions.
- Test-time signals: 5-fold adapters × 2 runs + readouts (slim ~44 MB
  readouts dataset proposed; v40's 2.9 MB notebook / base64 embedding failed,
  use the v41 external-file pattern), utkarsh two-stage (adapters already
  attached, inference code missing), tokattn (recipe unknown), TF-IDF (free,
  ~1–2 min in-notebook).
- Hard problem: group centering without `prompt_id`. Precedents: v43 TF-IDF
  clustering (k=100, Agglomerative average linkage, groups ≥ 2) and v8
  `qwen_groups.py` embedding clustering (`--group_sim 0.70`). Fidelity vs
  true groups is unmeasured — a CPU simulation on train (hide `prompt_id`,
  infer groups, recompute center signals, rescore) is the decisive next step.
- Runtime: 3 extra Qwen3-8B LoRA passes would plausibly add ~2 h and exceed
  9 h; mitigations are one extractor with adapter swapping, dropping one of
  the two near-duplicate runs, final adapters instead of 5 folds, or cutting
  the GSQ-27B stage (0.03 share).
- **Verdict: NO-GO as a build today** — now confirmed on score grounds as
  well (0.6024 / 0.6048 vs BASELINE CV 0.751648 and REF 0.7437), not just on
  the open U1–U5 items.

## Files written

- `code/night_phase2_f1.py` — F1 check script (own implementation)
- `code/night_phase2_f1.json`, `code/night_phase2_f1.log` — F1 numbers
- `code/night_clean_hgb.py` — clean-stack script (own implementation)
- `code/night_clean_hgb_oof.npy` — best-config (i200_l31) OOF probs (2699,18)
- `code/night_clean_hgb_i100_l31_oof.npy`, `code/night_clean_hgb_i200_l31_oof.npy`
- `code/night_clean_tfidf_oof.npy` — fresh TF-IDF word+char LogReg OOF (2699,18)
- `code/night_clean_hgb_meta.json`, `code/night_clean_hgb.log` — all numbers
- `code/night_phase2_notebook_design.md` — deployability design (read-only)
- `code/night_phase2_report.md` — this report

## Caveats

- The k=2 scorer emits `UserWarning: y_pred contains classes not in y_true`
  on the 60-row sampled subsets (some classes absent from a sample). Same
  scorer as phase 1, so the numbers are comparable; the warning is benign.
- `LogisticRegression(C=...)` triggers a sklearn 1.10 FutureWarning
  (C deprecated in favour of alpha); results are unaffected.
- The F1 gate as applied here uses per-outer-fold argmax *accuracy* (the
  repo's cTS precedent, outer0 0.8386). Per-fold BA is reported alongside
  and is within 0.001 of accuracy everywhere (classes are balanced), so the
  pass/fail conclusion is identical under either metric.
