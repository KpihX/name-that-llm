# LB Targets & Free GPU Fleet Catalogue

## Live snapshot — 2026-12-02T21:41:50Z

`scripts/lb_target.py` → `assets/outputs/lb_target.json` (kaggle-cli, 20 rows): top-1 **0.820**, top-2 **0.816**, top-3 **0.813** (up from 0.810 earlier the same day). Calibration ref `59268396` PENDING/unscored; BASELINE stays scored v8 (0.751648, ref 58520656).

> **Archived snapshot (2026-11-21).** The live target is re-read each decision cycle with
> `.venv/bin/python scripts/lb_target.py` → `assets/outputs/lb_target.json`; the live fleet
> ranking comes from `xssh scan` (see `docs/INFRA.md` for the workflow). Numbers below are
> historical context, not targets.

> Generated: 2026-11-21 09:32 UTC (date -u)
> DSI window: OPEN - closes 2026-11-23 07:45 (45.21 h remaining)
> Scope: analysis only. No Kaggle submit, no GPU training, no nbs/ edits.

## Part A - Current Leaderboard Targets (live)

Source commands (read-only), local machine:
  kaggle competitions leaderboard name-that-llm --show
  kaggle competitions submissions name-that-llm

### A.1 Top-5 public leaderboard (2026-11-21 09:32 UTC)

| Rank | Team | Submission date (UTC) | Public score |
|:----:|:-----|:----------------------|:------------:|
| 1 | Team Aillis | 2026-11-21 00:00:59 | 0.781 |
| 2 | Meni David Gottesman | 2026-11-17 00:48:55 | 0.776 |
| 3 | NguyenThanhNhan | 2026-11-20 09:28:15 | 0.776 |
| 4 | Hod Carriers | 2026-11-20 14:05:29 | 0.772 |
| 5 | Ngo Dinh Luan | 2026-11-20 16:03:29 | 0.771 |

Ranks 6-7 tied at 0.770, 8-9 at 0.769, 10 at 0.767. CLI emitted a Next Page Token; page 1 already contains the top-5.

### A.2 Our submissions

| Ref | Date (UTC) | Description | Status | Public score |
|:----|:-----------|:------------|:-------|:------------:|
| 58659316 | 2026-11-21 09:01:16 | v8 apex known COMPLETE - diagnostic 3rd submission - KpihX authorized | PENDING | - (unscored) |
| 58551925 | 2026-11-19 08:52:24 | v10 torchao-fixed pipeline - KpihX authorized 2nd parallel submission | COMPLETE | 0.435 |
| 58520656 | 2026-11-18 18:04:27 | APEX v8 SOTA dual-SVC residual refinement - KpihX authorized LB scoring run | COMPLETE | 0.696 (best scored) |

Quota: 3 used, 2 remaining. Ref 58659316 is a diagnostic re-submission of the known 0.696 v8 kernel; no score yet.

### A.3 Stop criterion - MOVING target

- Current top-2 = top-3 = 0.776; current top-1 = 0.781.
- To strictly beat top-2/top-3 requires > 0.776; to take the lead, > 0.781.
- Our best scored 0.696 -> gap 0.080 to top-2/3, 0.085 to top-1.
- WARNING: docs/STATE.md section 31 recorded "top-3 = 0.770"; live top-3 is now 0.776 (+0.006) and a new #1 (0.781, dated 2026-11-21) appeared. Re-read the CLI immediately before any go/no-go decision; this snapshot is valid only at the timestamp above.

## Part B - Free 24 GB GPU Fleet

Source: xssh scan (169 hosts, parallelism 30, sort=gpu,users,cpu,ram), 2026-11-21 ~09:32 UTC. Sorted by GPU-free descending, so all hosts with >= 23 GiB appear at the top.

Qualification rule: GPU free >= 23 GiB, users = 0, load < 1 (full 24 GB cards, 23.4 GiB free = idle VRAM).

### B.1 Qualifying hosts by room

Room 34 - 11 hosts:
| Host | Load | GPU free | GPU util | RAM free |
|:-----|-----:|---------:|---------:|---------:|
| carrelet | 0.08 | 23.4 GiB | 0% | 60.2 GiB |
| brochet | 0.00 | 23.4 GiB | 0% | 57.8 GiB |
| raie (my host) | 0.00 | 23.4 GiB | 0% | 57.4 GiB |
| sole | 0.00 | 23.4 GiB | 0% | 56.4 GiB |
| lotte | 0.00 | 23.4 GiB | 0% | 56.2 GiB |
| anguille | 0.01 | 23.4 GiB | 0% | 56.9 GiB |
| silure | 0.01 | 23.4 GiB | 0% | 56.1 GiB |
| roussette | 0.01 | 23.4 GiB | 0% | 55.9 GiB |
| gardon | 0.14 | 23.4 GiB | 0% | 58.0 GiB |
| requin | 0.00 | 23.4 GiB | 1% | 57.3 GiB |
| ablette | 0.00 | 23.4 GiB | 0% | 58.3 GiB |

Room 31 - 7 hosts:
| Host | Load | GPU free | GPU util | RAM free |
|:-----|-----:|---------:|---------:|---------:|
| hibou | 0.00 | 23.4 GiB | 0% | 58.9 GiB |
| perdrix | 0.00 | 23.4 GiB | 0% | 57.4 GiB |
| traquet | 0.00 | 23.4 GiB | 0% | 57.0 GiB |
| ombrette | 0.01 | 23.4 GiB | 0% | 58.7 GiB |
| bengali | 0.04 | 23.4 GiB | 0% | 58.2 GiB |
| urabu | 0.05 | 23.4 GiB | 0% | 56.3 GiB |
| harpie | 0.78 | 23.4 GiB | 0% | 58.5 GiB |

Total qualifying: 18 hosts (room 34: 11, room 31: 7).

### B.2 Near-misses excluded

- mulet (room 34, 23.4 GiB): 1 user -> excluded.
- albatros, coucou (room 31, 23.4 GiB): load 7.39 / 7.79 -> excluded.
- gelinotte (room 31, 23.1 GiB): load 24.31 -> excluded.
- 9 room-31 hosts at 21.7-21.9 GiB: GPU free < 23 GiB (partly used).
- rooms 33/35/36 (~19.4 GiB, 20 GB cards), rooms 30/32 (~15.4 GiB, 16 GB cards): not 24 GB.

### B.3 Recommended 6-host assignment (spread across rooms)

Only two rooms have idle 24 GB cards, so "different rooms" = balanced 3+3 split. Quietest hosts; raie kept as orchestrator.

| Subagent | Room | Host | Rationale |
|:--------:|:----:|:-----|:----------|
| A | 34 | brochet | 0.00 load; already has /tmp/ntl/ venv + Qwen3-14B staged (docs/INFRA.md) |
| B | 34 | sole | 0.00 load, 0% util |
| C | 34 | lotte | 0.00 load, 0% util |
| D | 31 | hibou | 0.00 load, 0% util |
| E | 31 | perdrix | 0.00 load, 0% util |
| F | 31 | traquet | 0.00 load, 0% util |

Fallback pool: room 34 -> anguille, silure, roussette, ablette, carrelet; room 31 -> ombrette, bengali, urabu. Avoid harpie (load 0.78).

Caveats: per-room diversity capped at 2 rooms; >2 rooms would require admitting 20 GB cards (rooms 33/35/36), breaking the 24 GB requirement. Use local NVMe /tmp/ntl/ (room 34: ~186-235 GiB, noquota, volatile), never the 30 GiB NFS home quota. Never SIGSTOP. Keep to <=80% resource envelope.

## Evidence (verbatim command output)

$ date -u '+%Y-%m-%d %H:%M:%S UTC'
2026-11-21 09:32:27 UTC

$ python3 scripts/check_window.py
{"is_open": true, "current_time": "2026-11-21 10:32:32", "weekday": "Saturday", "next_boundary": "2026-11-23 07:45:00", "seconds_remaining": 162747, "hours_remaining": 45.21}

$ kaggle competitions leaderboard name-that-llm --show
Next Page Token = CfDJ8CXkJvnxKG5Ktgac76JjV5EFdTuBNFHegO7mkKIvm0YPIZMdAv0hfvJsc6...
  teamId  teamName                  submissionDate              score
--------  ------------------------  --------------------------  -----
17137893  Team Aillis               2026-11-21 00:00:59.033000  0.781
17135987  Meni David Gottesman      2026-11-17 00:48:55.056000  0.776
17167595  NguyenThanhNhan           2026-11-20 09:28:15.863000  0.776
17109387  Hod Carriers              2026-11-20 14:05:29.516000  0.772
17158247  Ngo Dinh Luan             2026-11-20 16:03:29.193000  0.771
17109889  Le Viet                   2026-11-20 03:27:58.126000  0.770
17109528  Soren Ravn Andersen       2026-11-20 13:21:07.200000  0.770

$ kaggle competitions submissions name-that-llm
     ref  fileName            date                        status                     publicScore
58659316  submission.parquet  2026-11-21 09:01:16.843000  SubmissionStatus.PENDING
58551925  submission.parquet  2026-11-19 08:52:24.400000  SubmissionStatus.COMPLETE  0.435
58520656  submission.parquet  2026-11-18 18:04:27.297000  SubmissionStatus.COMPLETE  0.696

$ xssh scan
xssh: scanning 169 host(s) (parallelism=30, sort=gpu,users,cpu,ram)...
 LOAD    AVAIL RAM     GPU FREE     GPU UTIL    USERS    ROOM, HOST
 0.08      60.2 GiB     23.4 GiB      0%         0       34, carrelet
 0.00      57.8 GiB     23.4 GiB      0%         0       34, brochet
 0.00      57.4 GiB     23.4 GiB      0%         0       34, raie
 0.00      56.4 GiB     23.4 GiB      0%         0       34, sole
 0.00      56.2 GiB     23.4 GiB      0%         0       34, lotte
 0.01      56.9 GiB     23.4 GiB      0%         0       34, anguille
 0.01      56.1 GiB     23.4 GiB      0%         0       34, silure
 0.01      55.9 GiB     23.4 GiB      0%         0       34, roussette
 0.14      58.0 GiB     23.4 GiB      0%         0       34, gardon
 0.00      57.3 GiB     23.4 GiB      1%         0       34, requin
 0.22      54.9 GiB     23.4 GiB      1%         1       34, mulet     <-- excluded (1 user)
 0.01      56.1 GiB     23.4 GiB      0%         0       34, ablette
 0.00      58.9 GiB     23.4 GiB      0%         0       31, hibou
 0.00      57.4 GiB     23.4 GiB      0%         0       31, perdrix
 0.00      57.0 GiB     23.4 GiB      0%         0       31, traquet
 0.01      58.7 GiB     23.4 GiB      0%         0       31, ombrette
 0.04      58.2 GiB     23.4 GiB      0%         0       31, bengali
 0.05      56.3 GiB     23.4 GiB      0%         0       31, urabu
 0.78      58.5 GiB     23.4 GiB      0%         0       31, harpie
 7.39      56.1 GiB     23.4 GiB      0%         0       31, albatros   <-- excluded (load)
 7.79      56.2 GiB     23.4 GiB      0%         0       31, coucou     <-- excluded (load)
24.31      56.9 GiB     23.1 GiB      0%         0       31, gelinotte  <-- excluded (load)
... (remaining hosts have GPU free < 23 GiB)
