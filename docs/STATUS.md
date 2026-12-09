# Name That LLM — Kaggle status snapshot (2026-12-09)

> Snapshot read-only via the `kaggle` CLI 2.2.5 on 2026-12-09 21:54 UTC (22:54 Paris), account `ivannkamdem`.
> Values are reported exactly as Kaggle returned them. Nothing was submitted while producing this file.
> Refresh with: `kaggle competitions submissions name-that-llm`, `kaggle competitions list -s "name that llm"`,
> `kaggle competitions leaderboard name-that-llm --show`, `kaggle kernels status ivannkamdem/name-that-llm`.
> For the narrative history, CV numbers and decisions see `docs/STATE.md` and `docs/SUBMISSIONS.md`.

## Competition

| Field | Value |
|---|---|
| Slug | `name-that-llm` (https://www.kaggle.com/competitions/name-that-llm) |
| Category / reward | Featured / 50,000 USD |
| Deadline | 2027-01-14 23:59:00.817 UTC |
| Teams (`teamCount`) | 8839 |
| User has entered | True |
| **User rank (`userRank`)** | **3182** |
| Top public LB score visible (page 1 of `leaderboard --show`) | 0.835 (UC Berkeley, 2026-12-09 00:07:35 UTC) |

Top of the public leaderboard as returned: 0.835, 0.829, 0.818, 0.818, 0.816, 0.815, 0.813, 0.810, 0.809, 0.804.

## Submissions (`kaggle competitions submissions name-that-llm`) — 13 entries, all `SubmissionStatus.COMPLETE`

| ref | date (UTC) | description | public score |
|---|---|---|---|
| 59365124 | 2026-12-04 23:00:02 | Calibration v51 - drop weaker comp blend, k2 CV 0.761885 | 0.693 |
| 59360654 | 2026-12-04 19:49:08 | Calibration v50 - lambda=3 class-prior bias, k2 CV 0.761885 | 0.691 |
| 59332251 | 2026-12-04 04:33:03 | Calibration v49 - bias-folded GLM mix, k2 CV 0.770988 | 0.692 |
| 59328197 | 2026-12-04 02:21:26 | Calibration v48 - runtime z-scored delta fix for FAM+GLM mix, k2 CV 0.768475 | 0.692 |
| 59324681 | 2026-12-04 00:33:19 | Calibration v47 - FAM+GLM full-fit NM mix, k2 CV 0.768475 | 0.692 |
| 59320965 | 2026-12-03 23:01:19 | Calibration v46 - family marginal plus famspec head, k2 CV 0.757899 | 0.695 |
| 59319792 | 2026-12-03 22:16:29 | Calibration v45 - runtime novel pool head plus GLM rule, k2 CV 0.755765 | 0.693 |
| 59316803 | 2026-12-03 20:09:16 | Calibration alignment check v44 - compact LR PB115 head with public GLM marginal log-odds rule, k2 CV 0.755887 | 0.691 |
| 59280632 | 2026-12-03 01:59:38 | Calibration alignment check v43 - centered family specialist head, k2 CV 0.754111 | 0.694 |
| 59268396 | 2026-12-02 19:28:06 | Calibration alignment check v42 - GLM segment mirrors repaired, k2 CV 0.766704 | 0.692 |
| 58663934 | 2026-11-21 11:21:01 | test version 8 | 0.693 |
| 58659316 | 2026-11-21 09:01:16 | v8 apex known COMPLETE - diagnostic 3rd submission | 0.694 |
| 58551925 | 2026-11-19 08:52:24 | v10 torchao-fixed pipeline - 2nd parallel submission | 0.435 |
| 58520656 | 2026-11-18 18:04:27 | APEX v8 SOTA dual-SVC residual refinement - LB scoring run | 0.696 |

(Descriptions above omit the "KPIX authorized" suffix present on the 4 oldest entries; `privateScore` is empty for all.)

- **Best public score:** 0.696 — ref 58520656 (APEX v8, 2026-11-18).
- **Latest submission:** ref 59365124, v51, 2026-12-04 23:00:02 UTC, public 0.693.
- All v42–v51 calibration submissions sit in the 0.691–0.695 band; local k2 CV (0.754–0.771) does not translate into public-LB gains.

## Kernels / notebooks

| Kernel | Status (`kaggle kernels status`) | Last run (UTC) | Votes |
|---|---|---|---|
| `ivannkamdem/name-that-llm` ("Name That LLM") | `KernelWorkerStatus.ERROR` | 2026-12-04 22:43:27 | 1 |

This is the only kernel of the account tied to this project (other kernels on the account are unrelated course labs).
Local notebooks are in `nbs/` (v42 … v51 plus `submit_*` dirs); `Makefile` var `KERNEL_KAGGLE=ivannkamdem/name-that-llm`.
