# Kaggle Submission Ledger (single source of truth for preflight)

> Read/updated by `scripts/preflight_kaggle.py`. English only, one row per
> pushed/submitted notebook, no `|` inside cells. The `code_sha256` is computed
> over **code-cell sources only** (`notebook_code_hash`) so outputs/execution
> counts do not create false diffs. Pre-ledger hashes below were computed from
> the current working-tree copies; they are authoritative for duplicate
> detection from now on.

## Operating rule (iterative loop)

1. Work on the `xssh` fleet (see `docs/INFRA.md` / `docs/lb_targets.md`); never
   heavy compute on the local workstation.
2. Beat the **current BASELINE row** below with the canonical leakage-free
   k=2 gate (`scripts/canonical_gate.py`), guards F1/F2/F3 included.
3. Write a **new versioned notebook** in `nbs/` (e.g.
   `Name_That_LLM_vNN_<change>.ipynb`), register it in `nbs/README.md`.
4. Re-read the live Top-3 with `scripts/lb_target.py`; pick the tier
   (`calibration` for periodic CV-vs-LB alignment, `final` for a major CV jump
   or a Top-3 beat); run `scripts/preflight_kaggle.py --notebook ... --cv-score
   ... --tier ...` (0 = ALLOWED).
5. Push/submit AUTONOMOUSLY whenever preflight passes (AGENTS.md §6). Record
   unsubmitted winners as `local_best`; only a real ref + scored LB may become
   BASELINE (`--set-baseline`). Keep BASELINE as the single submitted/scored bar.

Historical numbers in `docs/STATE.md` (0.765 / 0.770 / 0.7754) are archived
experiment context, **not** targets. The moving target is the live Top-3 in
`assets/outputs/lb_target.json`, and the local bar is the BASELINE row here.

<!-- submissions-ledger:v1 -->

| version | notebook | code_sha256 | cv_score | lb_score | ref | status | notes |
|---|---|---|---|---|---|---|---|
| v8 | nbs/Name_That_LLM.ipynb | b9ad6d598d15d03b2cd9bd5b76871f3327287a62b33c6e0e5a4c54e491275ae1 | - | 0.696 | 58520656 | submitted | APEX v8 dual-SVC; only valid scored LB baseline |
| v10 | nbs/submit_v9/solution.ipynb | f6743fbd2ba624c389722f7ca5116ed797d95aac3b14444e7a16c3de62c361be | - | 0.435 | 58551925 | submitted | 7-cell minimal trap; catastrophic drop - never reuse |
| v8-diag | nbs/Name_That_LLM.ipynb | b9ad6d598d15d03b2cd9bd5b76871f3327287a62b33c6e0e5a4c54e491275ae1 | - | - | 58659316 | diagnostic | duplicate re-submit of v8; forbidden |
| BASELINE-PRIOR | nbs/Name_That_LLM.ipynb | b9ad6d598d15d03b2cd9bd5b76871f3327287a62b33c6e0e5a4c54e491275ae1 | 0.751648 | 0.696 | 58520656 | superseded | prior local bar retained for audit: conservative provenance-confirmed k=2 ceiling (STATE §34); the true submitted/scored bar is restored in the BASELINE row below per AGENTS.md §6 |
| v8-rescore-1 | nbs/Name_That_LLM.ipynb | b9ad6d598d15d03b2cd9bd5b76871f3327287a62b33c6e0e5a4c54e491275ae1 | - | 0.694 | 58659316 | scored | duplicate v8 re-submission, PENDING in older snapshot; CLI + live competition page both verified COMPLETE 0.694 on 2026-12-01 |
| v8-rescore-2 | nbs/Name_That_LLM.ipynb | b9ad6d598d15d03b2cd9bd5b76871f3327287a62b33c6e0e5a4c54e491275ae1 | - | 0.693 | 58663934 | scored | v8 duplicate re-submission discovered 2026-12-01; CLI + live competition page both verified COMPLETE 0.693; auto-selection keeps best two (0.696/0.694) |
| v39 | nbs/Name_That_LLM_v39_pb115.ipynb | 280283a7251f3a9b07a21049d51122fbcd2a8520ef8c2dd3da9cfc7c55949bc5 | 0.766704 | - | - | local_best | PB-115 guarded delta, first signal to pass F1/F2/F3; unsubmitted LOCAL_BEST (never BASELINE per AGENTS.md §6); final-tier submit BLOCKED by live Top-3 0.809; calibration tier remains a KpihX decision |
| BASELINE | nbs/Name_That_LLM.ipynb | b9ad6d598d15d03b2cd9bd5b76871f3327287a62b33c6e0e5a4c54e491275ae1 | 0.751648 | 0.696 | 58520656 | baseline | only submitted/scored bar (APEX v8, ref 58520656); restored per AGENTS.md §6 after an unsubmitted candidate was incorrectly promoted; CV gate uses 0.751648 |
| v42 | nbs/Name_That_LLM_v42_segfix.ipynb | e25dfc5ed40e0c8869ec3371795c3f6dbce5e38a404202d7c1d548212d048b0a | 0.766704 | 0.692 | 59268396 | scored | calibration submit 2026-12-02T19:28Z; CLI verified COMPLETE/publicScore 0.692 at 2026-12-03T03:20:35Z (auth restored after a ~30 min block); v8 CV 0.751648 -> LB 0.696 vs v42 CV 0.766704 -> LB 0.692: the +0.015 in-fold CV gain did NOT transfer (LB −0.004). NOT promoted to BASELINE — v8 remains the best scored LB (0.696) and the CV gate uses 0.751648 |
| v43 | nbs/Name_That_LLM_v43_famspec_center.ipynb | e8fdbbeb111f8d7773fdc416dc2e6c25ac7ec612e70a84e67fa2336800d3b133 | 0.754111 | 0.694 | 59280632 | scored | calibration-tier autonomous submit 2026-12-03T01:59Z; kernel v20 COMPLETE; **SCORED 0.694 at 2026-12-03T17:13Z** — CLI `SubmissionStatus.COMPLETE publicScore 0.694` + live browser 'Version 20 Succeeded 15h ago · 0.694' AGREE (rule 9). Essentially unchanged vs v8 0.696 / v42 0.692: the embedded centered-famspec head did NOT move the hidden-test score — consistent with the preview log's `FAST_COMMIT True` / `v43 famspec status=skipped` (3-row stub) and the documented no-transfer of in-fold PB-115 deltas. NOT promoted: BASELINE stays v8 (best scored LB 0.696) |
| v44 | nbs/Name_That_LLM_v44_lr_glm.ipynb | 1d4e10a65f8b475083d03dc706a56f68119ea67486aa5c6276c3055b1c4fc0bf | 0.755887 | 0.691 | 59316803 | scored | **SCORED 0.691 at 2026-12-04T03:57Z** — CLI `SubmissionStatus.COMPLETE publicScore 0.691`; below BASELINE v8 0.696 and v43 0.694, so the compact LR+GLM CV gain (0.755887) did NOT transfer. NOT promoted. Original submit record: calibration-tier autonomous submit 2026-12-03T20:09Z; kernel v21 pushed COMPLETE; submitted with `-f submission.parquet` after first attempt without `-f` failed ("No file specified"); CLI ref 59316803 PENDING + live browser 'Version 21 Notebook Running · 39s ago' AGREE (rule 9). Compact 52 KB embedded LR PB-115 head + published GLM marginal rule alpha=0.60; fold-held gate 0.755887, F1 0.2486 / F2 0.1921 / F3 +0.012232 all PASS; strict stability winners=[] (same caveat as v43). NOT promoted: BASELINE stays v8 (scored 0.696) until a real score > 0.696 arrives |
| v45 | nbs/Name_That_LLM_v45_novel_runtime.ipynb | 49cf9a18ec82cffa4f9ae1ef34150b1fa3176ac0f9cd1d05b1a4010e6cbffd14 | 0.755765 | 0.693 | 59319792 | scored | **SCORED 0.693 at on_close 2026-12-04T06:45Z** — CLI `SubmissionStatus.COMPLETE`, publicScore 0.693 (authoritative `kaggle competitions submissions name-that-llm`). CV 0.755765 vs LB 0.693 confirms CV→LB overstatement. Below BASELINE 0.696 — NOT promoted. Calibration submit 2026-12-03T22:16Z; kernel v23. Runtime novel-pool TF-IDF/LinearSVC head + v44 GLM rule; gate F1 0.4508 / F2 0.3742 / F3 +0.012110 all PASS; strict stability winners=[] |
| v46 | nbs/Name_That_LLM_v46_fammarginal.ipynb | e3a63b4f20a398bfcb514233009cb31e8939a1608d2aea5113b558db5f659674 | 0.757899 | 0.695 | 59320965 | scored | **SCORED 0.695 at on_close 2026-12-04T06:45Z** — CLI `SubmissionStatus.COMPLETE`, publicScore 0.695 (authoritative CLI). CV 0.757899 vs LB 0.695; below BASELINE 0.696 — NOT promoted. Calibration submit 2026-12-03T23:01Z; kernel v24. Embedded famspec head + compact LR family-marginal at w=0.20; gate F1 0.1769 / F2 0.1514 / F3 +0.014245 all PASS; strict stability winners=[] |
| v47 | nbs/Name_That_LLM_v47_famglm.ipynb | c751cf755e262c2fb55c34ec933001f44070ab4ed52af0c1a7d1a681fcdd518d | 0.768475 | 0.692 | 59324681 | scored | **SCORED 0.692** (CLI verified 2026-12-04T17:11Z, `SubmissionStatus.COMPLETE`); CV 0.768475 → LB 0.692 confirms CV→LB overstatement. Below BASELINE 0.696 — NOT promoted. Originally submitted 2026-12-04T00:33Z; kernel v25 pushed (pulled code hash matches exactly, 42 cells); CLI ref 59324681 SubmissionStatus.PENDING + live competition page 'Version 25 Notebook Running · 1m ago · Calibration v47 - FAM+GLM full-fit NM mix, k2 CV 0.768475' AGREE (rule 9). Full-fit NM weights FAM 0.02671 / GLM 0.07963 (fresh-seed gain +0.027692, naive equal/heavy addition -0.0669); F1 0.2319 / F2 0.2207 / F3 PASS; strict stability winners=[] caveat. NOT promoted: BASELINE stays v8 (scored 0.696) |
| v48 | nbs/Name_That_LLM_v48_zscoredelta.ipynb | 7931055eb6c4de6f0c61bdb0777fd611a6f541e140fe903b72a6fccf76fc50ec | 0.768475 | 0.692 | 59328197 | scored | **SCORED 0.692** (CLI verified 2026-12-04T17:11Z, `SubmissionStatus.COMPLETE`); runtime z-scored delta fix, CV 0.768475 → LB 0.692. Below BASELINE 0.696 — NOT promoted. |
| v49-local-ens | - | - | 0.770427 | - | - | local_best | research-only v48 base + centered7 ensemble w=0.10, no bias; wins dual-base / all-k / inferred-group / both-half proxies but 7 halley adapters absent from kernel-metadata.json — NEVER promote to BASELINE, no ref, no LB |
| v49-local-lam3 | - | - | 0.761885 | - | - | local_best | research-only λ=3 (γ=0.25) GLM bias artifact `assets/outputs/glm_folded_bias_lam3_oof.npy`, guards F1/F2/F3 PASS; worst-base deployment superior to v49, gate lower — no ref, no LB, never BASELINE |
| v49 | nbs/Name_That_LLM_v49_biasglm.ipynb | f8ffe8e9d116a238724fefa71586c73dbf9fa468a4fcc467b36f64090eac5a2b | 0.770988 | 0.692 | 59332251 | scored | **SCORED 0.692** (CLI verified 2026-12-04T17:11Z, `SubmissionStatus.COMPLETE`); best CV 0.770988 → LB 0.692 — decisive proof the gate gain does not transfer. Below BASELINE 0.696 — NOT promoted. |
| v50 | nbs/Name_That_LLM_v50_lam3bias.ipynb | 1e65d839dcc94de1938a9bb79c5db790cfa675652db74448a162607d30dc3b10 | 0.761885 | 0.691 | 59360654 | scored | calibration-tier autonomous submit 2026-12-04T19:49:13Z; kernel v28 COMPLETE. Scored 0.691 at 2026-12-05T03:41:59Z — dual verified CLI `SubmissionStatus.COMPLETE publicScore=0.691` + live page "Version 28 Succeeded 0.691". NOT promoted: 0.691 < BASELINE v8 0.696. |
| v51 | nbs/Name_That_LLM_v51_nocomp.ipynb | 865f02fc4a9b20a1834c1d926d1f316bed6db371d6e0504aa908ac87870402cc | 0.761885 | 0.693 | 59365124 | scored | v50 verbatim except exactly one line: runtime comp_w 0.15→0.0 (family-gate stack strictly weaker than base per family_gate_stack_meta). adapt_thr restored to 0.15 after a patch bug. calibration preflight ALLOWED; PUSHED + SUBMITTED 2026-12-04T23:00Z kernel v30 ref 59365124. Scored 0.693 at 2026-12-05T06:58:02Z — dual verified CLI `SubmissionStatus.COMPLETE publicScore=0.693` + live page "Version 30 Succeeded 0.693". NOT promoted: 0.693 < BASELINE v8 0.696. |
