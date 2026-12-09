# Name That LLM

Kaggle **Featured** competition [Name That LLM](https://www.kaggle.com/competitions/name-that-llm) (50,000 USD):
18-class LLM authorship attribution (which of 18 models wrote a passage), scored by balanced accuracy.
Owner: KpihX (Kaggle account `ivannkamdem`). Code-only submissions through the Kaggle kernel `ivannkamdem/name-that-llm`.

## Layout
- `AGENTS.md` — canonical entry point for agents and humans (protocol, rules, full history).
- `docs/` — `STATUS.md` (Kaggle snapshot), `STATE.md` (benchmarks), `SUBMISSIONS.md` (submission ledger), `PLAYBOOK.md`, `INFRA.md`, `NOTEBOOKS.md`, `WINDOWS.md`, audits.
- `nbs/` — versioned Kaggle notebooks (v42 … v51) and deploy heads; `scripts/` — gate, preflight, leaderboard tools; `tests/` — smoke checks.
- `assets/outputs/` — small derived outputs (score watch JSONs, reports). Large data/models/embeddings are git-ignored (`assets/inputs/`, `assets/models/`, `*.npz`, big `.npy`, `tmp/` heavy files, `catboost_info/`, `.venv/`).
- Tooling: Python via `uv` (`pyproject.toml`, `uv.lock`), `Makefile` (`make help`, `make check`, `make smoke-scripts`).

## Current status (as of 2026-12-09)
Source: Kaggle CLI, read-only, 2026-12-09 21:54 UTC. Full tables in [`docs/STATUS.md`](docs/STATUS.md).

- Competition slug `name-that-llm`; deadline **2027-01-14 23:59:00.817 UTC**; 8839 teams; **our rank (`userRank`): 3182**.
- Public leaderboard top visible score: **0.835**.
- 13 submissions, all `COMPLETE`. **Best public score 0.696** (ref 58520656, APEX v8, 2026-11-18). **Latest: ref 59365124, v51, 2026-12-04 23:00:02 UTC, public 0.693** (v50: 0.691 on 2026-12-04 19:49:08 UTC).
- Kernel `ivannkamdem/name-that-llm`: status `KernelWorkerStatus.ERROR`, last run 2026-12-04 22:43:27 UTC.
- Local work: notebooks up to v51; score-watch snapshots in `assets/outputs/v50_score_watch.json` and `v51_score_watch.json` (a watchdog may keep rewriting them).
