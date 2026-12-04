# Compute Infrastructure & The `xssh` Fleet Workflow

This document maps the **real** compute path for the Name That LLM project: the
campus `xssh` GPU fleet is the primary compute substrate; the local workstation
is orchestration-only. Older notes that used campus machine FQDNs for direct SSH
access are **deprecated** — those hosts reject our keys (STATE §36) and are now
only short hostnames inside the fleet, reached through `xssh`. Live leaderboard
and host inventory live in `docs/lb_targets.md`.

---

## 1. Compute Platform Matrix

| Platform | Access path | Hardware / role | Notes |
| :--- | :--- | :--- | :--- |
| **Campus GPU fleet (`xssh`)** — PRIMARY | `xssh scan`, `xssh run`, `xssh -m <host>`, `xssh sync` | 18 qualifying hosts with idle 24 GB cards (room 34: 11, room 31: 7); heavy LLM inference, LoRA/14B/27B feature extraction | Short hostnames only (e.g. `brochet`, `raie`, `sole`, `lotte`, `hibou`, `perdrix`, `traquet`). Never hardcode FQDNs. Re-scan each session; inventory is volatile. |
| **Secondary laptops** | `ssh nelson`, `ssh demartino` (Tailscale) | WSL2 Ubuntu + native CUDA; high-RAM mirror / daytime relay | Optional mirror only; not part of the GPU dispatch loop. |
| **Local workstation** (`kpihx-ubuntu`) | local shell | Intel Core Ultra 7 155H, 30 GB RAM, Intel Arc XPU, ~51 GB free disk (~92% full) | **Orchestration ONLY — heavy compute BANNED.** Kaggle CLI, light metric gates (`scripts/canonical_gate.py`), small CPU/TF-IDF/SVC checks, code and docs. |

**INVIOLABLE — no heavy compute on the local workstation.** Never run long LLM
inference/training, 14B/27B extraction, multi-gigabyte downloads, or
memory-hungry matrix builds here (30 GB RAM and a ~92%-full disk have already
killed runs and the server). All heavy reproducible work is dispatched to the
`xssh` fleet. Keep RAM/VRAM at **≤80%** of free capacity, write atomic
checkpoints for every long job, and check `python scripts/check_window.py`
before starting or before a window closes.

---

## 2. Storage Realities & Quotas (measured truths)

### Campus fleet — per host
- **NFS home** (`/users/eleves-a/...`): strict personal quota of **30 GiB**.
  Never store model weights, virtual environments, or large datasets here.
  This is the binding constraint that forces the NVMe workflow below.
- **Local NVMe scratch** (`/tmp`): `noquota` mount, ~186–235 GB free depending
  on host. **Canonical workspace: `/tmp/ntl/`** — holds the venv, staged base
  models (e.g. Qwen3-14B-Base ~28 GB), checkpoints and output logits.
  ⚠️ `/tmp` is local and volatile; it can be purged during OS re-imaging. Keep
  critical code and metadata synced back to the project root.

### Local workstation
- Disk ~92% full (~51 GB free): avoid downloading multi-gigabyte models
  locally; stream on the remote hosts or use the fleet's NVMe.

---

## 3. Standard `xssh` workflow (do this every session)

1. **Window check** (local, cheap):
   `.venv/bin/python scripts/check_window.py` — timezone-aware `Europe/Paris`;
   exit 0 = OPEN, 1 = CLOSED. Never freeze VRAM-holding processes with
   `SIGSTOP`; flush checkpoints, `torch.cuda.empty_cache()`, leave 0 MB VRAM.
2. **Rank the fleet**: `xssh scan` (169 hosts, parallelism 30, sort by
   gpu/users/cpu/ram). Qualify only 24 GB hosts with **GPU free ≥ 23 GiB,
   0 users, load < 1**. Copy the resulting table into `docs/lb_targets.md` with
   a UTC timestamp; spread shards across rooms 34/31 and avoid loaded hosts.
3. **Sync code**: `xssh sync` (or `xssh run '<cmd>'` / `xssh -m <host> ...`).
   Keep the venv and models under remote `/tmp/ntl/`, e.g. `/tmp/ntl/venv`
   (Python 3.12 via `uv`), not under the 30 GiB NFS home.
4. **Dispatch independent shards concurrently**, one host per shard, with
   atomic checkpoint writes (`*.tmp` → `os.replace`) so a crash is resumable.
   Stay ≤80% RAM/VRAM; never run two 8B models on one host.
5. **Collect artifacts** back into `assets/outputs/` and update `docs/STATE.md`
   with exact parameters, scores and status.
6. **Decision cycle**: `scripts/lb_target.py` (live Top-3) →
   `scripts/canonical_gate.py` (CV gate) → new versioned notebook →
   `scripts/preflight_kaggle.py` → KπX authorization → submit. See
   `docs/SUBMISSIONS.md` and `docs/STATE.md` §0.

### Quick reference

| Action | Command |
| :--- | :--- |
| Window status | `.venv/bin/python scripts/check_window.py` |
| Fleet inventory | `xssh scan` |
| Dispatch a shard | `xssh run '...' ` / `xssh -m <host> '...'` |
| Sync code/artifacts | `xssh sync` |
| Remote scratch | `/tmp/ntl/` (NVMe, noquota, volatile) |
| Live LB target | `.venv/bin/python scripts/lb_target.py` → `assets/outputs/lb_target.json` |
| CV gate | `.venv/bin/python scripts/canonical_gate.py` |
| Preflight blocker | `.venv/bin/python scripts/preflight_kaggle.py --notebook <versioned.ipynb> --cv-score <BA>` |
