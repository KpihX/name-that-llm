# Night 2026-12-10 — Phase 3: clean stack + 3 delta signals, GLM fixed, v8 repro plan

## Phase 3a — F1 check on the +3 delta signals (05:13 CET)

`s421`, `s434`, `pb115`: per-fold argmax accuracy on their own prompt-disjoint
OOF folds (utkarsh folds), same method as phase 2. All PASS, wide margins:

| signal | worst outer-fold acc | repo outer0 | verdict |
|--------|----------------------|-------------|---------|
| s421   | 0.293 | 0.280 | PASS |
| s434   | 0.117 | 0.078 | PASS |
| pb115  | 0.267 | 0.263 | PASS |

Threshold F1: outer-fold accuracy < 0.75 (the flagged cTS was 0.8386).

## Phase 3b — clean stack + 3 (05:24 CET)

10 signals: 6 F1-PASS LoRA OOFs + fresh TF-IDF OOF + s421/s434/pb115.
Same seed-0 grouped folds and HGB configs as phases 1–2.

- (100,31): grouped BA **0.6624**, k=2 0.6675 [0.6461, 0.6889]
- (200,31): grouped BA **0.6650**, k=2 0.6698 [0.6468, 0.6929] (best)
- vs clean stack phase 2: 0.6024 → +0.063. GLM family recall repaired:
  0.317 → **0.707** (glm-5.3 0.700, glm-5.3-flash 0.713). Kimi 0.62, Qwen 0.76.
- F2-style: max signal→stack correlation 0.641, nothing > 0.88.

**Verdict: NOT a preflight candidate.** F1 passes for all signals, but the
score is still below the baseline CV bar 0.751648 (−0.087) and below the
scored LB 0.696. The +3 signals fix GLM and add +0.063 on the clean stack,
but the clean stack has no signal as strong as the flagged cTS (0.8162 alone
in phase 1). Nothing submitted to Kaggle.

## Grouping simulation (prepared 07:17–07:18 CET, not run)

`tmp/night_grouping_sim.py` + `tmp/deploy_grouping_sim.sh`: hide `prompt_id`,
infer groups by TF-IDF clustering k=100 (v43 recipe), measure fidelity
(ARI/NMI/purity), re-score the clean+3 stack with inferred groups
(retrain + mismatch variants). Decisive for any test-time group centering.
Runs on an X machine, CPU only. Not run: SSH route to the X machines was
cut on the morning of 2026-12-10 (proxy 198.19.0.1:3128 timeouts from 07:10).

## v8 reproduction (prepared 07:17–07:24 CET, not launched)

`tmp/REPRO_V8.md` + `tmp/launch_repro_v8.sh`: plan + launcher for the
07:30 close's top priority — reproduce the submitted 0.696 baseline
(APEX v8) first, then optimise from there. Local notebook hash
`2c995c6a…` ≠ pushed hash `b9ad6d59…` (ledger, ref 58520656, LB 0.696,
CV 0.751648): the exact pushed code is only on Kaggle; the repro runs the
local code and notes the gap. Launcher ready for 18:15 (scan, 2× 24 Go
machines, venv torch cu121, nbconvert, hard kill 07:00). Blocked this
morning by the cut SSH route; Kaggle state 07:26: last submission
2026-12-04 23:00, 0.693; notebook in ERROR; nothing running.

## Close 07:30 CET

- SSH route to X machines still cut (proxy timeout, verified 07:25–07:27);
  no further retries — per Ivann's 07:28 rule, one attempt per action, no
  retry loops, no re-asking for already-authorised machines. Last verified
  clean state on X machines: 00:11 CET (no Muse jobs running). No Muse GPU
  job launch is recorded after 00:11; phases 2–3 ran on local CPU.
- Kaggle: no new competition submission (last 2026-12-04 23:00, 0.693).
  Kernel `ivannkamdem/name-that-llm` shows a run started 07:29:39 CET
  (v36, T4×2, test run of the local v8 code, launched via direct Kaggle API
  — no competition submission).
- Commit 07:30: this file + phase-3 scripts/outputs + v8 repro plan +
  grouping simulation.
