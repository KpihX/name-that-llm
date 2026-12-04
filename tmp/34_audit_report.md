# 34 — Adversarial audit of the canonical calibration pipeline (READ-ONLY)

Date 2026-11-18. Evidence strictly from files on disk; no train / push / submit / file edits except this report.
Read-only recomputation confirmed: `base full=0.752711`, `cal full=0.847966`, `base clean=0.730563`,
`cal clean=0.834754`, `clean-only refit full=0.835663` (numpy/pandas/sklearn 1.9.1, seeds in scripts).

**VERDICT: NOT READY for Kaggle preview.** The audited calibrated pipeline is a *draft in `tmp/`*; the only
kernel with metadata (`nbs/kernel-metadata.json`) still points at the old apex notebook, and no leak-free
estimate of the deployed pipeline exists. Nothing here licenses even a preview push.

---

## A. Category verdicts (with exact evidence)

### 1. LEAKAGE — PARTIAL PASS / FAIL on "clean" claims
- **PASS (official holdout labels):** deployed calibrator is fit only on matched-clean A-half
  (`tmp/25_validate_transfer_official_holdout.py:210-223`, meta `probs_transfer_validation_meta.json:46-54`,
  log `tmp/25_validate_transfer_official_holdout.log:7-8`). Prompt sets verified disjoint (log:11-12).
- **FAIL (headline official-holdout BA):** `0.881290 → 0.948148` is built from prefit-contaminated
  components; `bank` scores **0.994444** by memorisation (log:20-22, 27-29; meta:55-66, 152). Only the
  delta (+0.066858) is interpretable; the file itself says so (meta:152-153).
- **FAIL (train/eval text overlap):** 17,364/24,443 matched-clean rows (71.04%) are exact/normalized
  duplicates of component training sources (`clean_subset_meta.json:30-76, 139-165`). Clean-subset BA is
  still an **upper bound** because `svc_prefit`/`bank` pools are unreachable and no fuzzy/near-dup filter
  exists (`clean_subset_meta.json:131-137, 216`; `tmp/31_quantify_contamination.py:24-31`).
- **WARN:** exp26 calls OOF-averaged BA "leakage-free" (`probs_final_robustness_meta.json:125`), but
  `tmp/26_final_robustness.py:155-164` only does random row-level A/B splits on full matched-clean — no
  clean mask and no train/eval text de-duplication.
- **WARN:** the decisive leak-free experiment has **no result**: `tmp/33_leakfree_official_eval.log` stops
  at "Fitting TF-IDF view 'word'" and no exp33 meta exists in `assets/outputs/`.
- **PASS (clean-mask consistency):** mask defined `31:350-351, 447`, consumed unchanged by
  `32:63-70, 85`; per-class counts match exp31 meta (`specialist_clean_subset_meta.json:45-70`).

### 2. LABEL ORDER — PASS
- `svc_prefit` meta→canonical permutation `[13,9,10,11,12,5,6,7,8,15,16,0,1,2,3,4,17,14]` applied in
  exp20 (`tmp/20_blend_svc_prefit.py:202-215`) and exp22 (`tmp/22_calibration_logit_blend.py:84-87, 228-235`);
  exp25 asserts it (`tmp/25_validate_transfer_official_holdout.py:63, 232-236`) and also permutes bank
  (`:278`) and aligns SGD/HGB (`:338, 346`). Verified on disk: `probs_svc_prefit_labels.json == metadata.labels`
  and derived perm == `EXPECTED_PERM`; bank `labels == canon` (identity perm); exp16/18 use LabelEncoder(train).
  Notebook applies `reorder_to_canonical` to both prefit readouts (cell 8). No mixed-order combination found.

### 3. OVERFIT — PASS with explicit caveat
- Gains stable across A/B and seeds: exp24 meta `fitA_B=0.844728, fitB_A=0.847082`
  (`probs_best_calibrated_meta.json:7-11`); exp23 5-seed gains `+0.0916±0.0026 / +0.0942±0.0036`
  (`:321-327`); exp31 clean held-out `0.830686/0.829948` (`clean_subset_meta.json:194-203`); exp26
  5-split cross-half mean `0.845335` (`probs_final_robustness_meta.json:76-79`).
- Specialist add-on correctly **rejected**, not shipped (`specialist_clean_subset_meta.json:441-450`).
- No contaminated component is presented as clean: exp25/26 metas carry explicit caveats
  (`probs_transfer_validation_meta.json:148-153`; `probs_final_robustness_meta.json:123-128`).

### 4. REPRODUCIBILITY — PASS for saved artifacts / FAIL for the deployable notebook
- Saved `.npy` numbers reproduce exactly under the current environment (read-only check above).
- **FAIL:** the draft *recomputes* the calibrator. With current sklearn **1.9.1**, inner CV picks
  **C=1.0 instead of 0.1** → `full=0.849126, A→B=0.846300` instead of `0.847966/0.844728`
  (`tmp/_sanity_calib_repro.log:1-4`; notebook cell 7 explicitly warns about this). Meta inner-CV scores
  drift and flip order (`probs_best_calibrated_meta.json:15-19` vs current `0.843866/0.844137`);
  prefit metadata declares sklearn **1.8.0** (`clean_subset_meta.json:92`). The notebook gate "verify
  printed sanity BA ≈ 0.847966" (cell 11 item 5) therefore cannot be met as written.

### 5. CONTEST CONSTRAINT — FAIL
- Offline / no bare pip: `enable_internet: false` and private kernel in `nbs/kernel-metadata.json`;
  install cell OFF and uv-only (`tmp/Name_That_LLM_calibrated_draft.ipynb` cells 0, 2). MINOR: cell 2
  uses `sys.executable -m uv pip install ... kpihx-lab kpihx-lab` (duplicated package, non-magic form)
  instead of the prescribed `!uv pip install -P 'kpihx-lab' 'kpihx-lab'`.
- Submission schema: PASS — exactly `['id','model']`, ids/order match `sample_submission.parquet`
  (verified: 3×2 StringDtype, ids identical to `test.csv`); cell 10 asserts all of this.
- **FAIL (wrong artifact would be pushed):** `nbs/kernel-metadata.json` has
  `"code_file": "Name_That_LLM.ipynb"` (apex ~0.696 notebook, per `AGENTS.md:18, 65`). The audited
  calibrated pipeline is only `tmp/Name_That_LLM_calibrated_draft.ipynb`; it has no metadata and was never promoted.
- **FAIL (data contract / upload):** the draft requires a **new** Kaggle dataset slug
  `ntl-calibration-artifacts` (`/kaggle/input/ntl-calibration-artifacts/...`, cells 3, 5, 6). That slug is
  **absent** from `nbs/kernel-metadata.json:dataset_sources`; as-is, `find_artifact` returns `None` and the
  notebook fails at cell 4/6. Attaching it would be a new (private) data upload needing approval.

### 6. CONTRADICTIONS — no major false "ship-ready"; three minor imprecisions
- No literal "ship-ready" or "far below 0.765" claim exists; `tmp/RESULTS.md:61-63` already conditions
  the earlier "comfortably ≥ 0.765" wording. PASS on that point.
- `clean_subset_meta.json:215` labels `0.012303` an "optimistic_inflation_upper_bound", but it is computed
  from two in-sample-half numbers (`0.847966 − 0.835663`, meta:169-170, 198). The same-calibrator gap is
  `0.847966 − 0.834754 = 0.013212` (meta:169-170) and a genuinely clean held-out comparator is ~0.8303.
  "Upper bound" is too strong; `AGENTS.md:58` repeats it.
- `AGENTS.md:55` groups exp23's class-balanced **0.8506** (different calibrator, C=1.0, pre-exp24 —
  `probs_best_calibrated_meta.json:329-331`) with exp24/26 deployed metrics. Context conflation.
- `probs_transfer_validation_meta.json:3` documents a manual post-run meta edit; the on-disk `tmp/25_...py:464-522`
  writes a different meta schema (no `provenance`, different `source` string). Meta is not byte-reproducible
  from its script.

---

## B. Numbered defects (priority order)

1. **No kernel metadata for the audited pipeline.** The only pushable notebook is the old apex one
   (`nbs/kernel-metadata.json:code_file`), not the calibrated draft (`tmp/Name_That_LLM_calibrated_draft.ipynb`).
2. **No leak-free estimate exists.** All headline BAs are contaminated-proxy upper bounds (71.04% overlap,
   unverifiable prefit pools); the one decisive leak-free run (exp33) produced no result
   (`tmp/33_leakfree_official_eval.log` truncated, no meta).
3. **sklearn drift breaks the notebook's reproducibility gate.** C flips 0.1→1.0 and 0.847966→0.849126
   (`tmp/_sanity_calib_repro.log:1-4`); the sanity assertion in cell 11 item 5 will mislead.
4. **Undeclared/new data dependency.** Draft needs `ntl-calibration-artifacts`, absent from
   `kernel-metadata.json:dataset_sources`; attaching it is a new upload requiring approval.
5. **0.948 official-holdout headline is contaminated** (bank 0.994444 memorisation); only the +0.066858
   delta is valid, and the file itself says so (`probs_transfer_validation_meta.json:152`).
6. **exp26 "leakage-free" OOF label overstates** — random row-level splits on text-overlapped data
   (`probs_final_robustness_meta.json:125`; `tmp/26_final_robustness.py:155-164`).
7. **Mislabeled inflation bound** `0.012303` and AGENTS.md context mix (`clean_subset_meta.json:215`;
   `AGENTS.md:55, 58`).
8. **exp25 meta manually edited** — script on disk no longer regenerates it byte-for-byte (`:3` vs `:464-522`).
9. **MINOR** — notebook install cell uses non-prescribed uv invocation with duplicated package (cell 2).

## C. Minimum remediation before any Kaggle preview

1. Promote the draft to `nbs/` with its **own** `kernel-metadata.json` (`is_private: true`,
   `enable_internet: false`, correct `code_file`), and declare the exact dataset sources it reads — or
   replace external attachments with verified artifacts and get KπX's approval for any new upload.
2. Pin/skip the C-selection drift: either ship the **frozen** `probs_best_calibrated_matched.npy`-equivalent
   calibrator parameters (C=0.1) without re-running inner CV, or pin the sklearn version in the notebook
   and re-verify `0.847966 / 0.844728` before scoring test. Update the sanity gate to the actual value.
3. Stop characterising proxy numbers as leak-free. Either complete exp33 (zero-official-row,
   decontaminated vs official+matched, matched-clean-CLEAN-fitted calibration) and report its BA, or keep
   every BA explicitly labelled "contaminated-proxy upper bound" in any notebook/metadata pushed.
4. Correct `optimistic_inflation_upper_bound` (use same-calibrator `0.013212` or a held-out clean
   comparator) and fix the `AGENTS.md:55` context mix; regenerate exp25 meta from its script or record the
   manual edit in the script itself.
5. Only then request KπX's explicit green light; keep preview/fast-commit private.

**Bottom line:** science is honest and the calibration gain is real *as a proxy result*, but the deployable
artifact is not the audited one, and the "leak-free" case is unproven. Do not push or submit.
