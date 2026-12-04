# DSI Permitted Windows & Process Safety Protocol

This document defines the strict scheduling boundaries enforced by the Direction des Systèmes d'Information (DSI) of École Polytechnique, the rationale behind clean termination, and the deadline-aware training architecture.

---

## 1. DSI Policy & Authorized Hours

Extracted directly from the DSI portal (`https://portail.polytechnique.edu/dsi/salles-informatiques`) and formal warning notice (Hotmail UID 15513, 2026-10-20):

| Day / Period | Permitted Status | Exact Window | Action |
| :--- | :---: | :---: | :--- |
| **Weekdays (Mon–Fri)** | 🔴 **FORBIDDEN** | **07:45 – 18:10 CET** | **All background tasks must be stopped.** VRAM released to 0 MB. No heavy SSH processes. |
| **Weeknights (Mon–Thu)**| 🟢 **PERMITTED** | **18:10 – 07:45 CET** | Autonomous GPU inference / feature extraction allowed at full speed. |
| **Weekends** | 🟢 **PERMITTED** | **Fri 18:10 → Mon 07:45 CET** | **61.5 consecutive hours** of continuous GPU computation. |

### DSI Daytime Enforcement Mechanisms
1. **Automated Kill Cron**: Every weekday at 08:00 CET, the DSI automated supervisor kills user processes running without a physical user sitting at the console.
2. **GPU Throttling**: Clock speeds and power limits are throttled during classroom hours to minimize acoustic noise.
3. **Account Sanctions**: Unattended background jobs disrupting classes result in account suspension and LDAP access lockout.

---

## 2. Why Clean Termination Beats `SIGSTOP`

- **The Freeze Trap (`SIGSTOP`)**: Pausing a process via `SIGSTOP` or `kill -STOP` keeps all GPU memory buffers allocated (e.g. 19.4 GB on an RTX 3090). When an in-person student or lecturer logs in at 08:30 for a practical lab (TP Matlab / Python / CUDA), the GPU is full, `CUDA out of memory` is thrown, and an incident report is filed with the DSI.
- **The Clean Exit Protocol**:
  1. The worker inspects the time before starting every batch.
  2. Approaching `07:45 CET`, the worker finishes its current batch, flushes the atomic checkpoint (`z_s.tmp` → `z_s.npy`), deletes the model graph, empties PyTorch cache (`torch.cuda.empty_cache()`), and exits cleanly with code `0`.
  3. Memory returns to 0 MB. The machine remains completely silent and available for class.
  4. At 18:10 CET, the worker is re-awakened, loads the pre-existing checkpoints instantly, and resumes row extraction seamlessly.

---

## 3. Deadline-Aware Training Architecture

Any remote worker script must accept a `--deadline <timestamp>` argument or calculate its remaining seconds before every batch. If remaining seconds < 2× batch duration:
```python
if time.time() + 2 * batch_duration > deadline:
    print("Approaching window boundary. Flushing checkpoints and exiting cleanly.")
    break
```
