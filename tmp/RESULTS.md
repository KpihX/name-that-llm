# Name That LLM — experiment recap (exps 09 → 26)

Append-only record. Proxy = `matched_clean` (`nlm_matched_clean.parquet`, 24 443 rows, 18 classes)
unless stated otherwise. Metric = balanced accuracy (BA). Last updated 2026-11-18.

| Exp | Setup | Proxy BA | Key artifacts | Caveats |
|-----|-------|---------:|---------------|---------|
| 09–11 | TF-IDF / stylometric / embedding ensembles | ~0.3337 (best prompt-holdout blend, early history) | `probs_09_best.npy` | weak transfer; superseded |
| 12 | Subsampled open-pool SGD | official 0.2208 / pool 0.3801 / off+pool **0.3856** | `tmp/12_*` | prompt distribution shift |
| 13 | Prefit SVC bank scored on official holdout | **0.9944 — INVALID** | `tmp/13_prefit_svc_bank_eval.py` | leakage: bank trained on all 2 699 official rows |
| 14 | Prefit SVC bank on matched-clean | **0.4346** | `assets/inputs/svc_bank/` | first honest proxy for the bank |
| 15 | SVC bank + pool SGD blend | **0.5096** (bank 0.8) | `tmp/15_*` | — |
| 16 | Qwen3-Embedding-0.6B (local, XPU) + LR / HGB | LR **0.3149**, HGB 0.2290 | `probs_qwen_lr.npy`, `probs_qwen_hgb.npy`, `qwen_embeds_matched.npz` | embeddings weak alone |
| 17 | Pool 50k + external 17.8k + official + bank | SGD 0.4838, bank 0.4346, blend **0.5367** (bank 0.7) | `tmp/17_expanded_pool_ensemble.py` | expanded data |
| 18 | exp17 components + Qwen probs | SGD+bank+QwenHGB **0.5446** (0.20/0.68/0.12) | `tmp/18_blend_qwen_ensemble.log` | long-standing local best |
| 19 | Prefit SVC readout evaluated on matched-clean | **0.7281** | `probs_svc_prefit_matched.npy`, `probs_svc_prefit_labels.json` | prefit pool later flagged as contaminated |
| 20 | 4-component prob blend (svc_prefit / sgd / bank / qwen_hgb) | **0.752711** | `probs_best_blend_matched.npy` | full-set tuned weights (0.67/0.01/0.25/0.07); argmax reconstruction agreement 1.0 |
| 21 | Cached BGE embeddings blend | **0.752711** (no gain; bge-large LR 0.2390) | `probs_best_blend_exp21_matched.npy`, `embeds_bge-large_matched_train.npz` | embeddings add nothing |
| 22 | Calibration search on saved probs (temp / bias / logreg / blends) | full **0.843120**; held-out A→B 0.839452, B→A 0.840794 | `probs_best_calibrated_matched.npy`, `probs_best_calibrated_meta.json` | fit-on-A/eval-B protocol; stable gains |
| 23 | Robustness: 5 seeds + class-balanced eval | balanced-B logreg_balanced_C1.0 **0.850570**; gain +0.0916/+0.0942 ±0.0026/0.0036 | `tmp/23_calibration_robustness.log` | log cites older meta keys (historical) |
| 24 | Deployed calibrator finalized: balanced logreg on log-probs, inner-CV C | full **0.847966**; held-out A→B 0.844728, B→A 0.847082 | `probs_best_calibrated_matched.npy` (overwritten), `probs_best_calibrated_meta.json` | inner-CV C=0.1 (A) / 1.0 (B); primary artifact |
| 25 | Transfer to official prompt-grouped 120/30 holdout (n=539) | primary 0.881290 → **0.948148** (+0.066858); inverse +0.055683; leakage-free diagnostic +0.070307; seeds 3/3 mean +0.058770 ±0.007846 | `tmp/25_validate_transfer_official_holdout.log`, `tmp/25_validate_transfer_official_holdout.py` | svc_prefit/bank components are prefit-contaminated; calibration map itself fit ONLY on matched-clean — official-holdout BA is a transfer diagnostic, not a clean generalization estimate |
| 26 | Saved-prob robustness: stratified bootstrap (200×), averaged calibrators (5 splits), explicit prior override | deployed cal **0.847966**; bootstrap delta +0.095318 [+0.090727, +0.100441], P(Δ>0)=1.0; OOF-averaged cal **0.846753**, full-averaged 0.850097 / 0.850854; prior override: uniform 0.847966 (no change), matched-clean empirical 0.831236 | `tmp/26_final_robustness.py`, `tmp/26_final_robustness.log`, `probs_final_robustness_meta.json` | bootstrap of deployed cal is in-sample (stability only); OOF average is leakage-free on matched-clean but matched-clean remains a proxy; empirical prior correction double-corrects an already balanced calibrator |

## Key artifact chain

`probs_best_blend_matched.npy` (0.752711) → `probs_best_calibrated_matched.npy` (0.847966, exp24 deployed)
→ transfer check exp25 (official prompt holdout, contaminated components, caveated)
→ robustness exp26 (bootstrap + averaged calibrator + prior override).

## Conclusion

**Best calibrated proxy BA = 0.847966** (deployed calibrator, matched-clean; held-out A→B 0.844728 / B→A 0.847082).
**Transfer is positive in 3/3 seeds** (mean +0.058770 ± 0.007846) and the **leakage-free diagnostic is positive**
(+0.070307); exp26 bootstrap Δ = +0.095318 [+0.090727, +0.100441], and the OOF-averaged calibrator stays
at 0.846753 — all comfortably **≥ 0.765**. Caveats stand: svc_prefit/bank are prefit-contaminated and
matched-clean is only a proxy for the shifted official test.

**Kaggle push / submission NOT done. It requires KπX's explicit green light.**

---

## EXP 31 — contamination quantification (2026-11-18; append-only)

| Exp | Setup | Proxy BA | Key artifacts | Caveats |
|-----|-------|---------:|---------------|---------|
| 31 | Exact/normalized overlap of matched-clean eval vs observable sources + clean-subset proxy | FULL base **0.752711** → deployed calibrated **0.847966**; CLEAN (n=7,079, 28.96%) base **0.730563** → deployed **0.834754**; clean-only exp24-style refit A→B **0.830686** / B→A **0.829948** / full-clean **0.835663** (Δ **+0.105100** vs base) | `tmp/31_quantify_contamination.{py,log}`, `assets/outputs/clean_subset_indices.npy`, `clean_subset_meta.json` | calibrated artifact was fit on ALL matched-clean → clean-cal BA partially in-sample; `svc_prefit`/`svc_bank` prefit pools unverifiable → **all clean BAs are UPPER BOUNDS**, not leak-free LB estimates |

### Reconciliation — exp28 "22,239 dropped SOURCE rows" vs exp31 "17,364 unique eval rows"

These are **different perspectives; do not conflate.**

- **exp28 (22,239)** = number of *source/training rows* dropped from the concatenated train pool (pool + external + official): 22,238 exact-key matches + 1 normalized-only, each counted **per source row**.
- **exp31 (17,364)** = number of *distinct matched-clean evaluation rows* whose normalized text appears in `open_pool ∪ external ∪ official` (union, overlap counted **once**): open_pool **17,252** + external **4,987** + official **0** → union **17,364 / 24,443 = 71.04%** (exact-key equivalent 17,363 = 71.03%).
- One eval text can appear in several source rows / several sources, so 22,239 source drops collapse onto 17,364 unique eval rows. The contamination rate relevant to **eval optimism** is the unique-eval-row rate (**71.04%**), **not 91%**.

### Revised conclusion (conditions the earlier Conclusion above; prior text retained)

Best calibrated proxy BA remains **0.847966** (deployed calibrator, matched-clean; held-out A→B 0.844728 / B→A 0.847082), with positive transfer (exp25, 3/3 seeds, mean +0.058770 ± 0.007846) and exp26 robustness. **exp31 now bounds the observables:** 71.04% of matched-clean rows exactly/normalized-overlap observable prefit sources; removing them drops the base blend only to **0.730563** and a clean-only refit still reaches **0.835663** (held-out A→B 0.830686 / B→A 0.829948; Δ +0.105100). Inflation attributable to **observable exact overlap is ≤ +0.0123** (0.847966 − 0.835663). The recalibration *shape* therefore transfers to unseen texts, but this is still a **proxy upper bound**: `svc_prefit`/`svc_bank` were prefit on unreachable pools (`pool_v4n.parquet` absent from the attached zip), so exact/near overlap there is **unverifiable**; the clean filter removes only exact/normalized matches (**no near-duplicate/fuzzy filter**).

### Correction entry — "ship-ready" wording (append-only; no prior text deleted)

No literal "ship-ready" string existed in this file. The earlier Conclusion's unqualified claim that proxy results are "comfortably ≥ 0.765" is hereby **conditioned**: those figures are contaminated-proxy / upper-bound estimates, **not** leak-free leaderboard estimates. Nothing here licenses a submission on its own.

**Kaggle push / submission STILL NOT done. It requires KπX's explicit green light.**

### FINAL UPDATE (append-only, 2026-11-18) — supersedes the optimistic conclusion above

The "Best calibrated proxy BA remains 0.847966 ... still a proxy upper bound" paragraph above is now **superseded** by decisive leak-free evidence. Do not rely on it.

- **exp33** (SGD, components trained with ZERO official rows, dedup vs official+matched): full official **0.479026**, prompt-holdout 539 **0.454662**. The exp24 calibrator fit on matched-clean **DEGRADED** official (holdout 0.4547 → 0.3931, Δ −0.0616).
- **exp38** (SGD, readout trained on official-fit 120 prompts only, holdout 539 never seen): honest holdout **0.446679**.
- **exp40** (LinearSVC C=0.5 balanced — the faithful prefit recipe — on 212,038 decontaminated rows, 3 view-configs, converged without warnings): holdout **0.463474 / 0.480204 / 0.478289**. SGD and LinearSVC give the SAME result ⇒ the ~0.26 gap to `svc_prefit` (0.728) is **data overlap / unavailable pool_v4n**, NOT optimizer. Calibration on strict-clean helps in-domain (A→B 0.5316) but **degrades the unseen holdout** (0.4635 → 0.4598).
- **Verdict:** 0.847966 / 0.834754 are **contaminated upper bounds, definitively invalid as top-3 evidence**. Honest leakage-free BA ≈ **0.45–0.48**, i.e. **0.285 below the 0.765 target**. Local lexical features + calibration are exhausted (3 optimizers, same ceiling).
- **Kaggle:** kernel v8 pushed COMPLETE, but private push sees `test.csv` = 3 rows (`FAST_COMMIT True` in log) → `submission.parquet` (3,2) all `gpt-5.5`; `kaggle competitions submissions` → "No submissions found". A private push does NOT trigger the hidden test or scoring — only `kaggle competitions submit` does, and that is forbidden without KπX's explicit green light. **No real LB score exists.**
- **Standing caveat (kept):** the top-3 bar is **0.770** (top-1 0.776) on the actual leaderboard. No result here demonstrates it. Any future claim must come from a real scored submission, not a proxy.

### Correction entry — exp30 "far below 0.765" falsehood (append-only; original text retained)

The exp30 suggestion stated: "+0.002 BA is far below the ~0.765 target and won't change leaderboard standing". **That statement is FALSE.** The absolute BA after the add-on was **0.850000**, which is ABOVE both 0.765 and the 0.770 top-3 bar. What was actually true is narrow: the marginal *gain* was only +0.002034 and unstable on the clean subset (dropped to +0.0009, 1/4 seeds), so the add-on was correctly DROPPED — but the reason was instability, NOT an absolute score below target. Do not repeat the false claim. (The exp26 "ship-ready on proxy evidence" wording and the exp28 "strong evidence of leakage" inference were already corrected by append in `AGENTS.md` / this file; those corrections stand.)

### 🔴 PIVOT — le gate « top-3 local » était un artefact de validation (2026-11-19, exps 121/122)

** Reproduction locale (`tmp/121_subsampled_k_eval.py`, 20 graines, sur `oof_stack_logits.npy`) :** k=1 → argmax 0.6327 / Hongrois 0.6327 (gain 0) ; k=2 → 0.6388 / 0.6431 (+0.0043) ; k=3 → 0.6351 / 0.6470 (+0.0119) ; k=18 → 0.6372 / **0.7698** (+0.1327). Le gain de +0.133 vient donc entièrement de la structure factorielle 18-modèles du TRAIN, absente du TEST caché.

** Trois sources de terrain indépendantes concordent :** `PiKa919/kaggle-name-that-llm` (post-mortem v1→v22, §6.1 « saturation law » gain→0 à BA 0.66, §6.2 Hongrois −0.015 LB, v21 rétracté, preuve matérielle : un rerun caché a crashé sur l'hypothèse `len(test)%18==0`) ; `dev.to/jun-matsui` top-5 (test = 1–3 passages/prompt, k=2 CV corrélé r=0.91 au LB) ; `yauwes/name-that-llm-sota-artifacts` (~4000 passages / ~2000 prompts, k≈2, corrélation k=18 r=0.13 vs k=2 r=0.91).

** Conséquence :** toutes les annonces antérieures de « top-3 atteint en local » (exp84 0.771, exp95 0.770, exp106 0.782, exp110 0.749 inféré) sont **invalides comme preuve de déploiement** — elles mesurent le Hongrois k=18. Le seul LB réel reste **0.696** (v8, réf 58520656). Le nouveau gate canonique est **BA k=2 cross-fitté** ; meilleur proxy actuel **0.649** (exp122). Écart à la cible 0.770 : **0.121**.

** Corrige aussi :** l'entrée « 🏆 VERDICT FINAL DEUX SPLITS » et « ✅ ROBUSTESSE CONFIRMÉE Hongrois +0.198 sur 6/6 splits » dans AGENTS.md — vraies sur k=18, sans objet sur k=2. Ne jamais les citer comme top-3.

** Conséquence technique sur exp120 :** le script `tmp/120b_llama_oof_score.py` centre les features par `prompt_id` (18 passages). Sur des clusters k=2 de test, ce centrage détruit la séparationpar laboratoire (biais de prototype à échantillon fin, §6.3 de PiKa919) → signal de déploiement invalide. À remplacer par des readouts **plain** (non centrés) uniquement.

** Exp122 :** OOF publics `emmanuelocheme/ntl-oof-mistral-olmo-lora` téléchargés (`assets/inputs/new_oof/`) : Mistral7B argmax 0.586, OLMo2-7B 0.576, moyenne 0.604 ; blend avec stack6 → k=2 argmax **0.649** (w_new=0.6). Signal réel, très insuffisant.

### 🚨 REJET CONTAMINATION — shadowes OOF (2026-11-19, exp135) — ne PAS utiliser

Le dataset `shadowes/ntl-oof-restore` (`assets/inputs/new_oof3/ntl_oof/`) publie `final_logits` + 16 `component_logits` sur 2699 lignes (5 folds prompt-disjoints entre eux, couverture 0..2698). Standalone k=2 : ll8v5 **0.9282**, q14v5_twin 0.8646, FINAL blend 0.8303 — tous au-dessus de la cible 0.765.

**Test décisif (exp135) :** sur les 539 lignes exactes du holdout `outer0` (où l'extraction sans fuite exp62 donnait **0.4838** plain / **0.7157** center+Hungarian), shadowes FINAL obtient **0.9314** et ll8v5 **0.9425** ; sur les 2160 autres lignes, 0.9194 / 0.9269. Écart de **+0.45** sur des lignes jamais vues par nos readouts → les adapters de la source ont été entraînés sur TOUTES les lignes officielles, y compris outer0. Le « OOF » ne porte que sur le meta-blender, pas sur les têtes de base.

**Verdict :** signal rejeté, à classer avec exp13 (0.9944) et exp83 (0.9366) — bornes hautes contaminées, invalides comme preuve. Le fait que le split soit prompt-disjoint entre folds ne garantit PAS l'absence de fuite si les modèles de base ont vu les lignes évaluées. Ne jamais promouvoir `shadowes` ni ses composants dans le gate.

**Garde-fou adopté :** tout nouvel artefact OOF externe doit être testé sur `outer0` (539 lignes, référence 0.4838) AVANT tout calcul de gain. Seuil de rejet : accuracy > 0.75 sur outer0.

### Correction entry — Kaggle submission status (append-only, 2026-11-18)

The line above stating "`kaggle competitions submissions` → 'No submissions found'" and "only `kaggle competitions submit` does, and that is forbidden" is **superseded**: after KπX completed the identity verification, the authorized submit succeeded — `Submission ref: 58520656`, `SubmissionStatus.PENDING`, description "APEX v8 SOTA dual-SVC residual refinement - KPIX authorized LB scoring run" (evidence: `kaggle competitions submissions name-that-llm`, `tmp/42_submit_kernel.log`, `assets/outputs/lb_submission_meta.json`). **One submission used, 4 remaining.** It is still true that **no score exists yet** (`publicScore` empty). Do not cite "No submissions found" as current state.
