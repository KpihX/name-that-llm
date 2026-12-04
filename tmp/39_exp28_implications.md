# 39 — Implications of exp28 (adversarial critic, READ-ONLY)

Date 2026-11-18. Evidence strictly from files on disk. No training, no push, no submit.
Only this file was written.

## 0. Pinned facts (all numbers cited)

| Fact | Value | Source |
|---|---|---|
| Prefit readout BA on matched-clean | **0.728121** | `tmp/19_eval_svc_prefit_readout.log:16`; `tmp/20_blend_svc_prefit.log:14` |
| exp28 retrained 4-view combined BA | **0.463415** | `tmp/28_core_views_fullpool.log:38` |
| Gap | **0.264706** | 0.728121 − 0.463415 |
| Same eval set for both | 24,443 matched-clean rows | `tmp/28_core_views_fullpool.log:6`; `tmp/19_eval_svc_prefit_readout.log:6` |
| exp28 train rows | 212,577 after removing 22,239 overlap rows (22,238 exact + 1 ws-norm) and 11,847 intra-train dups | `tmp/28_core_views_fullpool.log:8-17` |
| Prefit fit set | 244,374 = pool_v4n 241,675 + official 2,699 | `assets/inputs/svc_prefit/metadata.json` (arithmetic: 241675+2699=244374) |
| Prefit raw pool text available locally? | **NO** — "zip contains parquet=[], csv=[] -> RAW POOL TEXT IS NOT IN THE ZIP" | `tmp/31_quantify_contamination.log` |
| Matched-clean rows overlapping observable train sources | 17,364 / 24,443 = **71.04%** (open_pool 17,252 + external 4,987 − 1; official **0**) | `tmp/31_quantify_contamination.log` |
| exp28 classifier | `SGDClassifier(loss="modified_huber", alpha=1e-5, average=False)`, 4 epochs, chunk 4096, explicit balanced sample_weight | `tmp/28_core_views_fullpool.py:171-176`; `assets/outputs/embeds_core_views_meta.json:65-71` |
| Prefit classifier | `LinearSVC(C=0.5, max_iter=4000–5000, class_weight='balanced')` | `metadata.json` (`C:0.5`, `class_weight:balanced`); `/tmp/kapex/full_apex_source.py:2132,2866-2867` |
| exp28 warning handling | `warnings.filterwarnings("ignore")` → SGD convergence **unobservable** | `tmp/28_core_views_fullpool.py:26` |
| Original apex tokenizer | `lowercase=False`, word pattern `\b\w+\b|[^\w\s]`, char view analyzer `char` (not `char_wb`) | `/tmp/kapex/full_apex_source.py:2129-2132,2777-2787` |
| exp19 reconstruction tokenizer | char → `char_wb`; word/small → `\b\w\w+\b|[^\w\s]`; `lowercase=True` (default) | `tmp/19_eval_svc_prefit_readout.py:55-75` |
| Decisive leak-free tests exp33/exp38 | **INCOMPLETE, no meta, no headline** | logs stop mid-training; `assets/outputs/leakfree_official_meta.json` and `honest_holdout_meta.json` absent; `tmp/34_audit_report.md` defect #2 |
| exp33/exp38 classifier | **same SGD** as exp28 | `tmp/33_leakfree_official_eval.py:197-205`; `tmp/38_honest_holdout_readout.py:202-207` |
| Leaderboard reality | top-1 0.776, top-3 0.770, no submissions, v7 = 3-row smoke test | `AGENTS.md:63,68` |

Two immediate red flags before ranking:

1. **exp28 is not a controlled experiment.** It changed *two* things at once: training data (dedup against eval, 212,577 vs 244,374) **and** classifier/optimizer (SGD vs LinearSVC). Attributing the 0.264706 to leakage alone is unsupported by the files.
2. **exp28's own result is internally anomalous.** Combined BA 0.463415 is *below* its best single view (word 0.470018; char 0.430698, shape 0.197735, function 0.336340 — `28 log:29-38`). A properly fitted linear combination should not be worse than its best view on the same eval set. This points to an undertrained optimizer, not a data ceiling.

---

## 1. Ranked explanations for the ~0.26 BA gap

Ranking is by **support in the files** (not by which threat is largest). Hypotheses (a) and (b) are confounded and cannot be separated with the artifacts that exist.

### Rank 1 — (b) Classifier / optimizer: SGD modified_huber vs LinearSVC C=0.5

**Evidence for (from files):**

- Direct code difference: exp28 uses 4 epochs of chunked `partial_fit` with `average=False`, `alpha=1e-5`, `loss="modified_huber"`, warnings suppressed (`28.py:26,171-176`); the prefit uses `LinearSVC(C=0.5, max_iter=4000/5000, class_weight='balanced')` with source weights (apex source `:2129-2133,2866-2867`). `readout.npz` has `coef (18,540000)` + `intercept` and exp19 scores it via `X@coef.T + intercept`, i.e. LinearSVC decision values — classifier identity is confirmed, not inferred.
- Project history is consistent: every SGD-family component on matched-clean caps near **0.48–0.54** (`tmp/20_blend_svc_prefit.log:15` sgd **0.483802**; `tmp/RESULTS.md:17-18`: 0.4838 / best blend 0.5446), while the LinearSVC readout reaches **0.728121** on the same rows. Increasing data 4× (exp17 ~50k → exp28 212,577) did **not** improve SGD (0.4838 → 0.4634), which is hard to reconcile with "data volume/strength" as the driver and easy to reconcile with an optimizer bottleneck.
- The combined < best-single-view anomaly above.
- `tmp/25_validate_transfer_official_holdout.log` shows sklearn emitting `ConvergenceWarning: Maximum number of iteration reached before convergence` from `linear_model/_stochastic_gradient.py` for SGD refits; exp28 suppresses exactly this class of warning.

**Evidence against / limitation:** no like-for-like refit exists in the files (same 212,577 rows, LinearSVC C=0.5 instead of SGD). The *magnitude* of this factor is therefore not measured.

**Verifiability:** difference is **fully verifiable** from code. Effect size is **not** verifiable from local files; requires a controlled refit by the parent.

### Rank 2 — (a) Train/eval text overlap in the prefit pool (leakage)

**Evidence for:**

- 71.04% of matched-clean rows are exact/normalized duplicates of observable training sources (`tmp/31_quantify_contamination.log`). exp28 removed 22,239 such *source rows* and the score collapsed from 0.728 to 0.463.
- Prefit pool_v4n (241,675 rows) is larger than the observable filtered open_pool (226,191) by 15,484 rows, and its raw text is unavailable. The prefit fit set is exactly pool_v4n + official train. Because official train has **zero** overlap with matched-clean (exp31), any pool-driven memorization would have to come from pool_v4n — precisely the unobservable part.
- exp31 itself states overlap with unobservable pools is "UNVERIFIABLE" and all clean BAs are upper bounds.

**Evidence against / caveats (important):**

- On the *observable* duplicates, the effect on the deployed blend is small: full 0.752711 → clean 0.730563 (Δ −0.022149); calibrated 0.847966 → clean 0.834754 (Δ −0.013212) (`31 log`). If memorization of 71% of rows were inflating `svc_prefit` (weight 0.67) by 0.26, a much larger full-vs-clean gap would be expected in the blend. No per-component clean BA is logged, so this is suggestive rather than decisive.
- The duplicates are verbatim copies (exp35: fuzzy J≥0.80 flags exactly the 17,364 exact matches, **0** new near-dups) — consistent with corpus reuse, not paraphrase leakage, but still direct label reuse if the texts are in the prefit pool.
- exp28's train set also contains official train (2,699 rows) and deduplicated pool/external text; it is not obviously "weaker data", just differently weighted (apex downweighted pool rows to 0.35 via `_srcw`; exp28 used only class-balance weights 0.527–3.299).

**Verifiability:** **NOT verifiable with local files.** The decisive experiment (exp33) was designed to answer this but is truncated (`tmp/33_leakfree_official_eval.log` stops at "Training per-view classifier 'word' ..."; no meta/probs_combined). exp38 is likewise truncated. Both use the same SGD as exp28, so completing them still would not isolate leakage from (b).

**Verdict:** highest *potential* explanatory power; lowest *currently demonstrable* power. Ranked second only because the file evidence is circumstantial and the small full-vs-clean gap is real counter-evidence.

### Rank 3 — (d) View tokenization / sklearn version

**Evidence:**

- Verifiable mismatches exist: exp19 reconstructs the prefit with `char_wb` for the char view and `\b\w\w+\b|[^\w\s]` + lowercase for word/small (`19.py:55-75`), while the original prefit was fit with `char`, `\b\w+\b|[^\w\s]`, `lowercase=False` (apex `:2129-2132,2784-2787`). So the **0.728 readout itself is computed with a transformed feature space that does not match its own training tokenizer** — it is the operative number, but it is a reconstruction artifact, not a pristine measurement.
- exp28, by contrast, matches apex for word/shape/function and only differs on char (`char_wb` vs `char`) (`28.py:115-128`). It is *more* faithful to the apex recipe than exp19 is, yet scores 0.463 — so this mismatch cannot explain why the prefit appears stronger.
- sklearn drift is real but small: prefit metadata says 1.8.0, current env 1.9.1; re-running inner CV flips C 0.1→1.0 and yields 0.849126 / 0.846300 instead of 0.847966 / 0.844728 (`tmp/_sanity_calib_repro.log:1-4`; `tmp/34_audit_report.md` §A4). That is ~0.001, not 0.26.

**Verifiability:** code facts fully verifiable; effect size on the 0.26 gap is small and largely refuted as the main cause.

### Rank 4 — (c) Pool size 244,374 vs 212,577

- Difference is ~15% of rows. exp28's own sweep of evidence cuts against it: exp17's SGD on ~50k pool reached 0.4838; exp28's SGD on 212,577 reached 0.4634 — 4× more data produced no gain. A 15% increase is not a plausible primary cause of +0.26.
- The extra pool_v4n rows matter only if they are eval duplicates, which is hypothesis (a), not an independent "more data" effect.
- **Verifiability:** counts verifiable; causal effect not separable from (a).

### Rank 5 — (e) Label-order / view-weight mismatch — essentially refuted

- `tmp/34_audit_report.md` §A2 verdict: **LABEL ORDER — PASS**. The prefit→canonical permutation `[13,9,10,11,12,5,6,7,8,15,16,0,1,2,3,4,17,14]` is applied in `tmp/20_blend_svc_prefit.py:202-215` and asserted in exp25; exp19 saves labels verbatim from metadata; exp28 uses `LabelEncoder` on official train, which yields the same canonical (alphabetical) order (`28 log:3`), so the blend `p_cal`/`p_new` alignment is consistent.
- View weights in exp28 (1.0 / 0.7 / 0.5 / 0.5) exactly match `metadata.json` views and apex. The 4th view is named `function` in exp28 vs `small` in metadata but has identical params (word 1-3, 50,000, 0.5) and the same `function_view` transform; no weight mismatch.
- **Verdict:** no evidence for this explanation; drop it.

**Bottom line for Q1:** with files only, (b) is the best-supported *mechanical* cause and (a) is the largest *unmeasured* risk. They are confounded in exp28. No existing artifact decides between them.

---

## 2. Does the gap invalidate the headline 0.847966 / clean 0.834754?

### 2.1 Arithmetic — no

`tmp/34_audit_report.md` states a read-only recomputation reproduced `base full=0.752711`, `cal full=0.847966`, `base clean=0.730563`, `cal clean=0.834754`, `clean-only refit full=0.835663`. The numbers are real and reproducible. exp28 itself reproduces `0.847966` (`28 log:42`). Nothing in exp28 makes the arithmetic wrong.

### 2.2 Interpretation — yes, as a leak-free / LB claim

Both headline BAs are computed from a base blend whose dominant component is `svc_prefit` at weight **0.67** (`tmp/RESULTS.md:20`, weights 0.67/0.01/0.25/0.07). That component's 0.728 comes from a pool whose raw text is unavailable (exp31) and whose observable analogue contains 71.04% of the eval rows verbatim. exp34 defect #2 is explicit: **"No leak-free estimate exists. All headline BAs are contaminated-proxy upper bounds."** The v7 kernel is a 3-row smoke test and there are no submissions (`AGENTS.md:63`), so no LB number has ever validated the proxy.

exp28 sharpens the problem: it demonstrates that the single most important component's strength **does not reproduce** when the eval-overlapping rows are removed and the optimizer is changed. That is direct evidence that `svc_prefit`'s contribution should not be treated as a measured generalization ability.

### 2.3 Would the *calibration gain* survive a genuinely leak-free component?

Evidence that it would, at least in direction:

- **exp31 clean-only refit** (rows with zero observable overlap): clean base 0.730563 → clean refit full **0.835663**, held-out A→B **0.830686** (Δ +0.098392), B→A **0.829948** (Δ +0.101104), stable. `tmp/31_quantify_contamination.log`. The *shape* of the recalibration transfers to unseen texts. Still an upper bound: component scores on clean rows come from prefits whose pools are unverifiable.
- **exp25 leakage-free diagnostic** using only SGD + Qwen-HGB: matched-clean base 0.275140 → inner-CV A→B 0.339017; official prompt holdout base 0.220817 → calibrated **0.291124** (Δ **+0.070307**). `tmp/25_validate_transfer_official_holdout.log`. Caveat stated in that log: the auxiliary map was fit on matched-clean features produced by SGD/HGB originally trained on all official rows → indirect exposure.
- Multi-seed transfer positive 3/3 (mean +0.058770), exp26 OOF-averaged 0.846753 with bootstrap Δ +0.095318 [+0.090727, +0.100441] — but exp34 warns exp26's "leakage-free" label refers only to random row-level splits on text-overlapped data.

Evidence that it does **not** license the headline level:

- The gain is measured on top of a contaminated base (0.7527). Leak-free components sit at **0.22–0.48** (exp25 0.2208; exp28 0.4634). Applying a +0.07…+0.10 gain to a 0.46 base gives roughly **0.53–0.56** by simple inference — far below 0.765. This is an *inference from logged components*, not a measured BA; I am not claiming it as a result.
- exp28's blending test is decisive about one thing: adding the leak-free retrained component gives **0 stable gain**; best `w_new=0.00`, full BA unchanged at 0.847966, and the grid decreases monotonically to 0.463415 at w=1 (`28 log:44-66`). So simply mixing in a leak-free component does not rescue the proxy.

**Important correction to the exp28 "recalibration fails" claim:** it is not evidence against exp24's +0.095. At the selected `w_new=0.00`, `p_ext == p_cal` — the *already exp24-calibrated* artifact (`28 log:42,44,69`). exp28 fits a **second-stage** calibration on `log(p_cal)` and reports Δ +0.000352 / −0.004747 (`28 log:72-75`), which is the expected near-no-op for an idempotent transform on already-calibrated scores. By contrast exp24's +0.091978 / +0.094402 were measured against the **raw** base blend (A 0.752680 / B 0.752749; `tmp/24_finalize_calibration.log:6-8`). Do not cite exp28's failed guard as a refutation of exp24.

### Verdict for Q2

- **Not invalidated** as a reproducible proxy number or as evidence that log-prob recalibration is a real, stable effect on matched-clean and on clean/leak-free-ish rows.
- **Invalidated** as evidence of leaderboard-level capability. 0.847966 / 0.834754 are contaminated-proxy upper bounds whose dominant input is unverifiable. exp28 does not prove leakage, but it proves the key component is not reproducible under a decontaminated + differently-optimized rebuild, so the proxy cannot be used to claim ≥0.765.
- The calibration *gain* plausibly survives (+0.07 to +0.10) but on a far weaker leak-free base; the absolute target remains **unproven**. The honest status is "unknown, possibly well below 0.765", not "≈0.848".

---

## 3. Minimum honest path to a defensible top-3 claim

Ordered by necessity. Steps 1–2 are the scientific gate; without them nothing else matters.

1. **Run the controlled ablation that separates (a) from (b).** On the *same* 212,577 decontaminated rows and the *same* 4 views, fit `LinearSVC(C=0.5, max_iter≥4000, class_weight='balanced')` with apex source weights (official 1.0 / external `extra_w` / pool 0.35), reconstruct the readout on matched-clean, and compare to 0.463415 (SGD) and 0.728121 (prefit). Interpretation is binary: ≈0.73 ⇒ optimizer was the cause and leakage is not needed; ≈0.46 ⇒ the prefit's strength is data-overlap-driven. Record both BAs with held-out A/B. This is the single most informative experiment and does not exist yet.

2. **Complete a genuinely leak-free end-to-end evaluation with a LinearSVC readout.** exp33/exp38 are truncated **and use the same SGD as exp28** (`33.py:197-205`, `38.py:202-207`), so finishing them as written answers only "what does leak-free SGD achieve?" — not the deployable question. Required protocol: components trained with zero eval rows (dedup exact + ws-normalized vs official **and** matched_clean; keep exp35 fuzzy J≥0.80 filter), calibrator fit only on the 7,079-row strict-clean subset, evaluated on (i) strict-clean matched-clean and (ii) prompt-grouped official 120/30 holdout with disjoint `prompt_id`. Report **absolute BA**, not only gains. Gate: ≥0.765 on both, with stable A→B / B→A. Also report per-view BAs so combined ≥ best-single-view sanity is checked.

3. **Attempt to verify the prefit pool.** `nuridudak/ntl-svc-prefit-pool-v4n` is listed in `nbs/kernel-metadata.json:dataset_sources` — obtain `pool_v4n.parquet` (KπX decision / download) and measure matched_clean overlap directly. If it cannot be obtained, permanently retire all prefit-derived absolute BAs from any claim and keep them labelled "unverifiable upper bound".

4. **Freeze reproducibility.** Ship the saved calibrator parameters (C=0.1) rather than re-running inner CV under sklearn 1.9.1 (which flips to C=1.0 and 0.849126; `tmp/_sanity_calib_repro.log:1-4`; exp34 §A4). Pin sklearn or bake the fitted coefficients (`assets/outputs/calibrator_coef.npy`, `calibrator_intercept.npy`, `calibrator_frozen_manifest.json` exist). Update the notebook sanity assertion to the actual value.

5. **Promote the correct artifact.** `nbs/kernel-metadata.json:code_file` still points to `Name_That_LLM.ipynb` (old apex ~0.696); the audited calibrated pipeline is only `tmp/Name_That_LLM_calibrated_draft.ipynb` (exp34 defects #1, #4). Move it into `nbs/` with its own private, internet-off metadata, declare `ntl-calibration-artifacts` as a dataset source or remove that dependency, and get KπX's approval for any new upload. Fix the duplicated `kpihx-lab` install cell.

6. **Full scored kernel, then an LB claim.** Only after steps 1–5 pass, run a **full ~4k-row** private kernel (not a 3-row smoke test), confirm `kaggle competitions submissions` shows a scored entry, and compare the actual leaderboard BA against top-3 **0.770** (`AGENTS.md:63`). A "top-3" claim without a real scored submission is not defensible — every local number is a proxy. Requires KπX explicit green light for any push or submit.

7. **Label everything.** Until step 6, every reported BA must carry the tag "contaminated-proxy upper bound" or "leak-free local estimate, not an LB estimate". Retire the unqualified "comfortably ≥ 0.765" wording already conditioned in `tmp/RESULTS.md`.

---

## Bottom line (for the parent)

- The 0.264706 gap is **not proof of leakage**: exp28 changed the classifier at the same time, its SGD is undertrained (warnings suppressed, 4 epochs, `average=False`), and its combined score is below its own best single view. File evidence ranks classifier (b) above pool overlap (a), but the two are confounded.
- The headline is **arithmetically valid but epistemically invalid** as a top-3 signal: 0.847966 / 0.834754 are contaminated-proxy upper bounds dominated by an unverifiable prefit component (weight 0.67).
- The exp24 calibration gain probably survives on leak-free rows (+0.07…+0.10) but applied to a ~0.22–0.48 base, so a leak-free pipeline may be far below 0.765. exp28's "failed recalibration" is a no-op second-stage test and must not be cited against exp24.
- Minimum honest path: controlled LinearSVC-vs-SGD ablation on decontaminated data → completed leak-free eval with a LinearSVC readout and absolute BAs → frozen calibrator → correct notebook/metadata → full scored private kernel → only then a top-3 claim. No push/submit without KπX's green light.
