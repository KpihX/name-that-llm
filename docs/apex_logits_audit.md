# APEX v8 TEST log-prob audit (`nbs/Name_That_LLM.ipynb`)

**Date:** 2026-11-21 · **Scope:** cells 2, 10, 12, 23 (`infer.py`), 25 (`comp_stack.py`), 27–28
(orchestration), 31–33 (V1 GLM). **No notebook edited, no submission made, no secrets touched.**

## 1. Verdict

1. **`--save_lp` is real but dead code.** It is declared at cell 23 line 41
   (`p.add_argument('--save_lp', default='')`) and consumed only at lines 432–434:
   `tot = sum(LP.values()); if a.save_lp: np.save(a.save_lp, tot)`.
   Cell 28's `cmd` (lines 13–20) passes `--save_final_logits` but **never `--save_lp`**, and no
   other cell does. The explorer subagent's claim is confirmed: it is not passed anywhere.
2. **Even if enabled, `--save_lp` would NOT dump per-model log-probs.** It writes exactly one
   `(N_test, 18)` `float64` array: the *sum* of the 15 `LP` entries computed so far. It is executed
   at line 432, **before** comp_stack (435–449), atlas (541–566), GSQ-27B (569–586), native-q8
   (597–644) and V1 GLM (cells 31–33), so all of those are absent from `tot`.
3. **The per-model arrays do exist on TEST inside the kernel** (15 `LP` keys), plus several other
   already-computed signal matrices. Dumping them costs **zero extra GPU work**, ≤ ~9 MB at
   4 000 test rows and < 0.1 s of `np.save` time.
4. **Hard Kaggle constraint:** cell 2 line 49 sets `FAST_COMMIT = len(test.csv) < 50`. A private
   kernel run sees the 3-row stub → cell 28 writes a stub submission and **never calls infer.py**.
   Full-test arrays exist only in a competition rerun. The only no-new-submission retrieval path is
   `kaggle kernels output ivannkamdem/name-that-llm`; currently the kernel is `QUEUED` with last
   completed run 2026-11-19 (the 9.3 KB v10 minimal notebook), so no v8 apex output files are
   available today. (Command evidence in §4.)

## 2. Signal-by-signal table

`N` = number of test rows; `CLASSES` = cell 23 lines 7–9 alphabetical `LABELS` (identical to cell 25
lines 21–24 and to the local gate's `CLASSES`). All `LP` arrays are `(N, 18)`; dtypes are the raw
array dtype in the kernel (float32 from l24/enc heads, float64 from `core_votes`; the weighted
products/sum promote to float64).

| Signal | Computed at | Dumped on TEST today? | Shape / dtype | Column order | Extra dump cost | Usable as new feature? |
|---|---|---|---|---|---|---|
| `tfidf`, `svc4`, `distort` (ntl666 prefit core) | cell 23 l213–218, `core_votes()` weights 12.0 / 0.25 / 0.10 | only inside `LP`; aggregate via `--save_lp` if enabled | `(N,18)` float64 each | CLASSES — `Readout` asserts `meta['labels']==LABELS` and `classes==range(18)` (cell 12 l88–89, l116) | 0 compute; 576 KB each @4k | **Yes** if per-model dict dumped |
| `q14v5`, `q14v5_gauss`, `q14v5_twin`, `q8v5`+twin, `ll8v5`+twin, `n14b_clean`+twin, `q25_14`+twin, `deb` | cell 23 l361–413 from cell 28 `MODELS` (6 members; 3 gauss/twin extras) | only inside `LP`; aggregate only via dead flag | `(N,18)` float32→float64 after weighting (15 keys total) | CLASSES; each head's `meta.json['labels']` is permuted with `[_lab.index(l) for l in LABELS]` (l334–335, l396–399) | 0; 8.6 MB for all 15 @4k | **Yes** — highest-fidelity v8 member signals |
| `comp_logit` (complementary stylometric stack) | cell 25 l932–934, loaded cell 23 l436–444 | **ALREADY DUMPED** to `/kaggle/working/comp_logit.npy` + `comp_meta.json` (active in cell 27) | `(N,18)` float32, unnormalised logits | CLASSES; `comp_meta['ids'] == test.id` asserted at l439 | **0 — already on disk** | **Yes** — immediately scorable; currently blended at only 0.15 weight |
| `native-q8` plain / centered / centered_bias / folds | `native_q8.py` l249–252 → `/kaggle/temp/native/native.npz` | saved to **temp only**, overwritten next run, discarded from kernel output | `plain`,`centered`: `(5,N,18)` float64; `centered_bias` `(5,18)`; `folds` `(5,)`; ids + manifest labels | native labels remapped with `[labels.index(l) for l in LABELS]` at cell 23 l614–618; ids asserted equal to test ids | 1 copy line; 2.9 MB @4k | **Yes** — strongest untapped per-fold signal |
| GSQ-27B `Q27` | `gsq_stage.run()` cell 23 l579, blended at 0.03 (l584) | computed, **discarded** | `(N,18)` float64 probabilities | CLASSES passed explicitly to `_gs.run(..., LABELS, ...)` | 1 `np.save`; 576 KB | Yes (weak 3 % share) |
| Atlas | cell 23 l541–566 | **not computed** in v8 (`atlas_mode` default `off`, `atlas_dir=''`) | — | — | — | No |
| V1 GLM-5.3/Flash member `ll` | payload `v1_stage.py` l64–73, l204 (≤30 % of test) | computed then **discarded**; only `{flash,glm53}_features.csv`, `report.json` saved in `/kaggle/working/v1/` | `(n_sel,18)` float64 log-probs | `model['classes']` remapped to final labels at l204 | 1 `np.save`; ~173 KB @1 200 rows | **Yes** — reconstructable from saved features + `ll_model.json` even without a notebook edit |
| `final-logits.npz` (`ids`,`labels`,`logits`) | cell 23 l483–486, active | **ALREADY DUMPED** to `/kaggle/temp/final-logits.npz`, read by V1 | `(N,18)` float64 sinkhorn log-scores | CLASSES; V1 asserts `ids` match test at l122 | 0 | aggregate only — diagnostic, not per-model |

**Already computed but discarded:** the 15 per-model `LP` arrays (only their sum is optionally
saved), `native.npz` (temp only), GSQ-27B `Q27`, V1 `ll`. **Already computed and saved:**
`comp_logit.npy` + `comp_meta.json`, `final-logits.npz`, V1 feature CSVs.

## 3. Label order — CLASSES vs HALLEY

The apex kernel has **no HALLEY ordering**. `LABELS` is alphabetical in both `infer.py` (c23 l7–9)
and `comp_stack.py` (c25 l21–24) and equals the local gate's `CLASSES`. External artifacts are
remapped into CLASSES at load time (`meta.json['labels']` for l24/enc heads; `native.npz['labels']`
for native; `model['classes']` for V1). HALLEY is the *halley1812 repo* order used only by local
gate scripts (e.g. `tmp/160_oof_guard.py` l20–23); permutation `perm = [HALLEY.index(c) for c in
CLASSES] = [9,10,11,12,13,5,6,7,8,15,16,0,1,2,3,4,17,14]`. If a HALLEY-ordered artifact is
scored without that permutation, accuracy collapses (reproduced below: 0.0 → 1.0).

## 4. Reproduction on `sole` — command output evidence

Host: `sole.polytechnique.fr`, 2026-11-21 09:33 UTC, load 0.00, 0 users, RTX 3090 23 973 MiB free,
56 GiB RAM free; `scripts/check_window.py` → `is_open: true`, boundary 2026-11-23 07:45,
45.19 h remaining. NFS home is shared with brochet, but the campus copy of the project is a stale
snapshot (`nbs/Name_That_LLM.ipynb` 9 344 B = v10, no full `assets/`; only `tmp/00…03`), so the
audit script was copied to `/tmp/ntl/apex_repro.py` and run against the cached 3-row test slice and
cached probs arrays there with the project venv (Python 3.12.15). It verifies the *array contract*
(shapes, dtypes, ordering, guards, finiteness), not model quality.

```
$ NTL_ROOT=$PWD .venv/bin/python /tmp/ntl/apex_repro.py
HOST-REPRO rows test=3 train=2699 labels=18
LABELS[0:3] ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8'] LABELS[11:14] ['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol']
cached train_labels aligned to CLASSES: True dtype int64 shape (2699,)
LP keys ['deb', 'distort', 'll8v5', 'll8v5_twin', 'n14b_clean', 'n14b_clean_twin', 'q14v5',
 'q14v5_gauss', 'q14v5_twin', 'q25_14', 'q25_14_twin', 'q8v5', 'q8v5_twin', 'svc4', 'tfidf']
all LP arrays: shape (3, 18) finite True dtypes ['float64']
save_lp payload (3, 18) float64 finite True bytes 560
comp_logit (3, 18) float32 finite True rowsum True
final-logits.npz keys ['ids', 'labels', 'logits']
  ids aligned True labels == CLASSES True logits (3, 18) float64 finite True
ID GUARD FIRES on permuted comp_meta ids: PASS
HALLEY->CLASSES perm first 6 [9, 10, 11, 12, 13, 5]
argmax accuracy raw(HALLEY cols) 0.0 -> remapped(CLASSES cols) 1.0
native.npz keys ['ids', 'labels', 'finite', 'folds', 'plain', 'centered', 'centered_bias'] plain (5, 3, 18) float64 -> canonical (5, 3, 18) finite True
COST @4000 rows: one (N,18) float64 matrix = 576000 bytes; 15 per-model LP dict = 8640000 bytes; native (5,N,18) = 2880000 bytes; np.save time < 0.1 s
REPRO OK
```

Kaggle output availability (no submission consumed):

```
$ kaggle kernels status ivannkamdem/name-that-llm
ivannkamdem/name-that-llm has status "KernelWorkerStatus.QUEUED"
$ kaggle kernels list --user ivannkamdem | grep name-that-llm
ivannkamdem/name-that-llm  Name That LLM  Ivann KAMDEM  2026-11-19 08:00:19.737000  1
$ kaggle kernels output ivannkamdem/name-that-llm -p /tmp/opencode/kout   # produced no files
```

## 5. Minimal notebook change — PROPOSAL ONLY, NOT APPLIED

All dumps must target `/kaggle/working/` (downloadable via `kaggle kernels output`); `/kaggle/temp/`
files are lost. Adding dump lines does not change any prediction, so A/B LB risk is zero.

**A. Per-model `LP` dict (~3 lines).** Cell 23, replace lines 433–434:
```python
if a.save_lp:
    np.savez(
        a.save_lp,
        ids=test.id.astype(str).values.astype("U"),
        labels=np.array(LABELS),
        **{k: np.asarray(v) for k, v in LP.items()},
    )
```
Cell 28, append to the `cmd` list (after line 20):
```python
       '--save_lp', '/kaggle/working/lp_members.npz']
```
Result: one `npz` with `ids` (U), `labels` (CLASSES order) and all 15 member arrays `(N,18)`;
`tot` is recoverable as `sum(arrays)`. No change to model code or weights.

**B. Native per-fold logits (~1 line).** Cell 23 after line 612 (`z = np.load(out, ...)`):
```python
shutil.copy(out, "/kaggle/working/native.npz")
```
(import `shutil` already available in the notebook's cell 2). Exposes plain/centered/centered_bias
per fold without touching `native_q8.py`.

**C. GSQ-27B / V1 (~1 line each, higher friction).** After cell 23 line 579:
`np.save('/kaggle/working/gsq27_q27.npy', Q27)`. For V1, add
`np.save(Path(a.outdir)/'v1_ll.npy', ll)` after `v1_stage.py` l204 — but `v1_stage.py` lives inside
the base64 payload of cell 32, so this needs a payload regeneration (do not do casually).

**Operational caveat:** a private kernel push keeps `FAST_COMMIT=True` (3-row stub), so these dumps
only fire on a competition rerun. A `kaggle kernels push` does **not** consume submission quota,
but any push/submit still requires KπX's explicit green light under the project rules; no push or
submit was performed for this audit.
