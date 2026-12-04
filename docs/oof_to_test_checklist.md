# OOF → Test Porting Checklist

**Purpose.** Prevent the six alignment hazard classes that produced false signals this session when
carrying an OOF signal, its label order, its stack weights, or its centering convention from the
local canonical gate into test-time inference.

**Scope.** Applies to every port of `assets/outputs/*_oof_*` / `assets/inputs/**oof**` into
`nbs/Name_That_LLM.ipynb` (cells 2 / 23 / 25 / 28 / 33) or any other test scorer.
It is a *documentation artifact only*: it authorizes no notebook edit and no submission.

**Source of truth for the protocol and each bug:**
- `docs/STATE.md` §§7, 10, 18, 20–21, 24–25, 27, 31
- `scripts/canonical_gate.py` (single canonical CV gate entry point, promoted from `tmp/173_canonical_gate.py`: id map, `CLASSES`/`HALLEY`, `halley()`, `load_csv()`, `guarded_accept()`)
- `tmp/203_kokatrn_score.py` + `tmp/203_kokatrn_score.log` (exp203 label-order trap)
- `tmp/227_hgb_stack_corrected.py` (correct global-row k=2 scorer)
- `tmp/229_outer1_hgb.py` (prompt-disjoint outer1, local→global `pos1` map done correctly)
- `tmp/233_hgb_custom.py` vs `tmp/234_hgb_custom_correct.py` (local/global index bug and fix)
- `nbs/Name_That_LLM.ipynb` cell 2 (paths/fast-commit), 23 (`infer.py`), 25 (`comp_stack.py`), 28 (runner command)

**Canonical constants (must be shared, never re-declared):**
`K=18`; `CLASSES` = alphabetical order (the label order of `y` and of the canonical gate);
`HALLEY` = gpt-first order; `REF = 0.7436545527933395`; outer0 reference BA = **0.4838** (exp62);
chance = **1/18 = 0.0556**.

---

## 0. One-screen preflight — all must hold before any score is trusted

```python
assert K == 18 and len(CLASSES) == len(HALLEY) == 18 and set(CLASSES) == set(HALLEY)
assert CLASSES == sorted(CLASSES)  # canonical alphabetical order
assert y.shape == (N,) and g.shape == (N,)  # y = CLASSES index, g = prompt_id
for name, A in signals.items():  # every ported signal
    assert A.shape == (N, K) and np.isfinite(A).all(), name
    assert signal_meta[name]["label_order"] in {"CLASSES", "HALLEY", "<readout.classes>"}
    assert signal_meta[name]["fit_regime"] in {"fold_held", "full_fit"}
# scorer baseline must reproduce the frozen reference before any new claim
assert abs(gate_nm(baseZ)[0] - 0.7436545527933395) < 1e-6
# any known-signal sanity must land in its expected band
assert 0.67 <= ts_k2_sanity <= 0.70
```

If any assertion fails, stop. Do not "interpret" the number; the number is wrong.

---

## 1. train ↔ test id mapping

**What goes wrong.** OOF arrays are indexed by *train row position*; test rows carry only
`id,text` and their ids are disjoint from every train id. There is **no join key** between an OOF
prediction and a test row. Treating test row order as train row order, or trying to merge on `id`,
silently produces predictions for the wrong row or an empty join.

**Exact facts (verified locally 2026-11-21):**
- `train.csv`: `id, prompt_id, text, model`, 2699 rows, 150 prompts, 17–18 rows/prompt.
- `test.csv`: `id, text`, 3 rows in the visible stub (~4k in the hidden set), **no `prompt_id`**,
  **0 id overlap with train**, no duplicate ids on either side.

**Rule.** Build the mapping once from `train.csv` and use it for *every* external artifact:

```python
id2row = {str(r.id): k for k, r in enumerate(train.itertuples())}  # tmp/173 line 29
Q = np.full((N, K), np.nan)
for i, id_ in enumerate(d["id"].astype(str)):
    Q[id2row[id_]] = d[cmap].values[i]  # scatter by id, never by file order
assert np.isfinite(Q).all()  # every train row covered exactly once
```

For test, the only valid key is the row order of `test.csv` itself; persist it with the output:
`np.savez(path, ids=test.id.astype(str).to_numpy(), labels=np.array(CLASSES), logits=A)`.

**Symptom if violated.** `assert np.isfinite(Q).all()` fails (partial coverage), or a plausible
BA is obtained with rows permuted — the classic silent failure that the `comp` path guards with
`assert _cm['ids'] == test['id'].astype(str).tolist()` (cell 23, line 439).

**Assertions to add**
```python
assert set(map(str, test.id)).isdisjoint(set(map(str, train.id)))
assert not train.id.duplicated().any() and not test.id.duplicated().any()
assert "prompt_id" not in test.columns  # document the missing group key
assert len(id2row) == N and set(d["id"].astype(str)) <= set(id2row)
assert np.array_equal(np.array([id2row[i] for i in d["id"].astype(str)]), expected_rows)
```

---

## 2. Label ordering — `CLASSES` vs `HALLEY` vs each readout's own classes

**What goes wrong.** Three label spaces coexist:
| Space | Order | Where |
|---|---|---|
| `CLASSES` | alphabetical (`claude-fable-5 … qwen3.8-max`) | `y` in all gate scripts, `infer.py` `LABELS` (cell 23), `comp_stack.py` `LABELS = sorted([...])` (cell 25 — the input list is gpt-first but `sorted()` makes it alphabetical) |
| `HALLEY` | gpt-first: gpt(5), gemini(4), claude(5), qwen, glm(2), kimi | halley-family OOF logits: `llama8b_centered_loo_oof.npy`, `llama8b_centered_group_oof.npy`, `lora14b_e2/p2x_g1/p9_centered_group_oof.npy` |
| readout-specific | `readouts.npz['classes']`, `oof_predictions.npz['classes']`, `comp_meta.json['labels']` | `C24`, `q35_*`, comp stack |

**Correct permutations (as implemented in `tmp/173`):**
```python
def halley(path):  # lines 149-154
    a = np.asarray(np.load(path), float)
    if a.ndim == 3:
        a = a.mean(0)
    a = a[:, [HALLEY.index(c) for c in CLASSES]]  # HALLEY -> CLASSES
    return np.log(np.clip(a, 1e-12, 1))


p2 = [list(r["classes"]).index(c) for c in CLASSES]  # line 46, C24 readout
cls = list(z["classes"])
a = a[:, [cls.index(c) for c in CLASSES]]  # line 159, q35
_cl = np.load(comp)[:, [_cm["labels"].index(l) for l in LABELS]]  # cell 23 line 440
```
`HALLEY→CLASSES` is a **permutation of columns**, not a transpose, and must be applied exactly once.

**The exp203 trap (STATE §7).** The `kokatrn` head is **already in CLASSES order** (prefilter used
the identity permutation). Applying the HALLEY→CLASSES perm anyway scrambled labels and produced
**chance 0.153** (vs the corrected 0.5484 global argmax, F1 outer0 0.5343). The fix in
`tmp/203_kokatrn_score.py` line 198 is exactly `C = Lk  # already CLASSES order`. This is the
inverse error of forgetting the perm on a halley readout (which also lands near chance,
typically 0.048–0.06).

**Symptom if violated.** BA collapses to 0.0481 / 0.0556 / 0.153 on a slice that should score
0.48–0.70; predictions concentrate on a few classes; correlation to gate becomes meaningless.

**Assertions to add**
```python
assert set(readout_classes) == set(CLASSES) and len(readout_classes) == 18
perm = [readout_classes.index(c) for c in CLASSES]
assert sorted(perm) == list(range(18))  # a true permutation, no duplicates
assert not (np.asarray(perm) == np.arange(18)).all() or source_order == "CLASSES"
# anchored sanity, on a labeled prompt-disjoint slice only:
ba = (A[outer0][:, perm].argmax(1) == y[outer0]).mean()
assert ba > 0.30, f"label-order failure: {ba:.4f}"  # e.g. 0.48-0.55 for a clean signal
# never permute the same array twice: store applied_order in meta, refuse re-permute
assert signal_meta[name].get("perm_applied") is False or signal_meta[name]["perm"] == perm
```
Additionally record `label_order` in every saved OOF artifact's metadata; a bare `.npy` is not
self-describing and is the root cause of this hazard.

---

## 3. Centering scope — full 18-row prompt group vs 4-row subbatch

**What goes wrong.** Train is factorial: 150 prompts × 18 models, so "center over the prompt group"
means subtracting the mean of all 17–18 rows sharing `prompt_id`. Two failure modes:

1. **Wrong scope at extraction (§24/§25).** The custom-adapter extraction centered each 4-row
   inference subbatch instead of the full 18-row group → outer0 argmax **0.0481 = chance**
   (predictions collapsed to 3 classes). Re-centering the identical saved checkpoint over the
   **full group** gave **0.5574** — a ~10× recovery with no retraining. No label-perm fixed the
   buggy version (inverse-perm 0.0463, perm-again 0.050), which is how a centering bug is told
   apart from §2's label-order bug.
2. **Undefined at test.** Test has **no `prompt_id`** and the hidden test contains **1–3 passages
   per prompt** (AGENTS.md §REFONTE; the train factorial structure is absent). A "18-row prompt
   group" does not exist there. With an inferred group of size 1 the centered feature is exactly
   **zero**; with size 2 the two rows are exact negatives (sign ambiguity); averaging over
   TF-IDF/embedding clusters (cell 25 `mixed_groups` / `capped_agglo`) is a different statistic,
   not the train-time one. **Centered OOF signals are not portable by identity.**

**Rule.** Every centered signal's metadata must state `center_scope` = `prompt18` | `row_dc` |
`inferred_group(k,method)`. To port:
- either reproduce the *same* scope at test (per-row DC removal `z - z.mean(1)`, the
  deployment-matched readout used by TS14B exp147 and kokatrn exp202), re-guard; or
- drop the centered variant and use a plain/uncentered signal that was independently guard-passed.
  Recall exp150/151: for the same fold-held adapters, `centered` passed F1 (0.6957) but `plain`
  **failed** F1 (0.8163) — validation belongs to a *specific readout*, never to a backbone family.

**Assertions to add**
```python
# train-time extraction
sizes = np.bincount(pd.factorize(g)[0])
for scope_rows in groups_used_for_centering:
    assert 17 <= len(scope_rows) <= 18, f"centering over {len(scope_rows)} rows: §25 bug"
# at test
assert "prompt_id" not in test.columns
assert center_scope_at_test == center_scope_at_train or center_scope_at_test == "row_dc"
assert not (center_scope_at_test == "prompt18")  # impossible without prompt_id
if inferred_groups:
    assert 2 <= min_group_size and max_group_size <= 18
# guard a centered signal before porting, never after
assert outer0_ba < 0.75 and 0.30 < outer0_ba  # 0.0481 would fail both
```

---

## 4. Local vs global index — exp233 false npass=3, fixed in exp234

**What goes wrong.** An outer fold `o` is a set of **global train rows**. If you build
`pos = {r: i for i, r in enumerate(o)}`, then sample in that local space and index the global
arrays `y` / `LP` with those local integers, you score the wrong rows — often with a *higher*,
enticing BA.

**Exact bug (exp233, `tmp/233_hgb_custom.py` lines 185–196):**
```python
pos  = {int(r): i for i, r in enumerate(o)}
ogl  = [np.array([pos[int(r)] for r in x]) for x in og]  # LOCAL positions
rr   = sampled from ogl                                   # LOCAL
accs.append(balanced_accuracy_score(y[rr], LP[rr].argmax(1)))  # WRONG: y, LP are GLOBAL
```
**Fix (exp234, lines 183–194):**
```python
og = [np.intersect1d(np.where(g == p)[0], o) for p in dict.fromkeys(g)]  # GLOBAL rows
rr = sampled from og
accs.append(balanced_accuracy_score(y[rr], LP[rr].argmax(1)))            # correct
```
`tmp/229_outer1_hgb.py` does the same thing correctly: `o1` global rows, `pos1` used **only** to
convert oracle groups to indices of the already-sliced `LP[o1]` / `y[o1]` (lines 214–218).

**Symptom.** exp233 reported HGB18 `npass=3` (false attainment). exp234 gave
`0.7365 / 0.7881 / 0.7884 / 0.7522`, mean **0.766299**, `npass=2` — exactly reproducing exp230.
Same error class: exp224 scored `scoreL` with within-fold positions (**0.0599**, a check bug),
exp226 `P[loc]` (**0.0617**), exp210 `y[rr]` instead of `y[o1][rr]` (**≈0.06**). All near-chance
or spuriously high; none is a real signal.

**Rule.** Name the index space in the variable: `s`/`rr` = global train rows, `loc` = position in a
fold-local matrix. Global labels/logits are indexed **only** by global rows; a local index may
touch only a matrix already sliced to that fold (`L = W[:, te]` then `L[loc]`, as in `tmp/173`
line 87). Never let one variable name carry both meanings.

**Assertions to add**
```python
assert rr.ndim == 1 and np.issubdtype(rr.dtype, np.integer)
assert np.all(np.isin(rr, o)), "sampled rows must be global rows of the held-out fold"
assert rr.max() < N and len(np.unique(rr)) == len(rr)
# scorer self-check: recover labels by id, not by position
assert np.array_equal(y[rr], np.array([CLASSES.index(m) for m in train.model.iloc[rr]]))
# a fold-local matrix must be explicitly sliced before local indexing
assert L.shape[0] == len(te)
```
And the **cross-check that actually caught it**: re-score a known config (HGB18) and require it
to reproduce a previously verified number (exp230's 0.766299 / npass=2). A new "best" that
appears without changing the data is a bug, not progress.

---

## 5. Fold-held train vs full-fit test distribution mismatch

**What goes wrong.** All OOF signals are produced by **fold-held adapters**: row `i` is predicted
by a model that never saw `i` or its prompt. At test, `infer.py`/`comp_stack.py` use **final**
models fitted on all 2699 rows (`q8v5`, `q14v5`, `ll8v5`, `lora24/final/COMPLETE.json`,
`job_final`, `final.safetensors`, GSQ `gsq120k-trained`, plus pool/external data — cell 2, 23, 25,
28). Final-fit logits are typically sharper and differently calibrated than OOF logits.

Consequences when porting:
- z-score statistics and OOF-fitted weights (Nelder-Mead pin 0.45, HGB stack trained on OOF
  features) describe the fold-held distribution, not the full-fit test distribution;
- the HGB stack was trained on 18 **OOF** signals; feeding it **final-fit** test features is an
  out-of-distribution input, so its 0.7754 in-fold BA says nothing about test;
- even with fold-held features, weights selected on the same prompts do not transfer to new
  prompts: outer1 = **0.7365–0.7472** (§21), outer1/outer4 fail for every config (§§28–30), and
  exp239 shows outer1 is intrinsically hardest for all 18 signals. Real LB v8 = **0.696**,
  top-3 = 0.770 (§31).

**Rule.** Treat `fit_regime` as part of a signal's identity. Never apply a weight, calibrator, or
stack fitted on `fold_held` features to `full_fit` test features without a prompt-disjoint A/B
that uses the **same regime** on both sides. Any deployment claim must be based on
prompt-disjoint outer1–4, never on the in-fold gate. A pass of the in-fold gate (even 0.7754) is
necessary but not sufficient.

**Assertions / interlocks to add**
```python
assert meta[name]["fit_regime"] == signal_fit_regime_at_test
# weights and stack must carry the regime and the split they were selected on
assert stack_meta["fit_regime"] == "fold_held" and stack_meta["selection"] == "in_fold_only"
assert deployment_report["prompt_disjoint_splits"] >= 4
assert deployment_report["n_splits_ge_0.765"] >= 3  # operative >=3/4 bar, currently unmet
# distribution drift between OOF calibration inputs and test features
for k in signals:
    assert 0.5 <= test_mean[k] / (oof_mean[k] + 1e-9) <= 2.0, k
assert lb_reference["v8_public_score"] == 0.696 and lb_reference["top3"] == 0.770
```
If `fit_regime` differs, the port is **invalid by construction**: regenerate test features from
fold-held adapters (costly) or downgrade the claim to "in-fold proxy only".

---

## 6. `save_lp` dead code in `infer.py` — per-model log-probs discarded

**What goes wrong (notebook cell 23, `infer.py`).**
- Line 41 declares `p.add_argument('--save_lp', default='')`.
- Lines 432–434: `tot = sum(LP.values()); if a.save_lp: np.save(a.save_lp, tot)`.
- The runner in **cell 28 never passes `--save_lp`** — it passes only
  `--save_final_logits FINAL_LOGITS`. The flag is dead code.
- Even if passed, it would save only `tot` (the *sum* of log-probs), **not the per-model `LP`
  dict**. `save_final_logits` (lines 483–486) writes `ids, labels, logits=decide_scores(P)` —
  post-blend, post-sinkhorn decision scores; the native stage (line 641) overwrites them again
  with `log(max(probs,1e-15))`.

**Symptom.** No test-time artifact exists that contains the 18 per-signal log-probs required to
(a) compute the HGB stack features, (b) check signal label order (§2), (c) check centering (§3),
or (d) compare OOF vs test distributions (§5). Only a blended score survives, so an OOF→test
port cannot be audited at all.

**Rule.** Before any run whose output may be used for OOF→test porting, make `infer.py` persist
the *dict*, with ids and label order attached:
```python
if a.save_lp:
    np.savez(
        a.save_lp,
        ids=test.id.astype(str).to_numpy(),
        labels=np.array(LABELS),
        **{k: np.asarray(v, np.float64) for k, v in LP.items()},
    )  # per model, not sum
```
and pass `--save_lp /kaggle/working/lp_per_model.npz` in the runner. Keep
`--save_final_logits` as well — they are different artifacts.

**Assertions to add**
```python
z = np.load(a.save_lp)
assert np.array_equal(z["ids"], test.id.astype(str).to_numpy())
assert list(z["labels"]) == CLASSES
for k in member_names:
    A = z[k]
    assert A.shape == (len(test), K) and np.isfinite(A).all()
assert np.allclose(sum(z[k] for k in member_names), tot)
assert set(z.files) >= set(member_names) | {"ids", "labels"}  # not just "tot"
```

---

## Traceability — the false-signal families this checklist intercepts

| Hazard | False number | Correct number / verdict | Reference |
|---|---|---|---|
| wrong label perm on an already-CLASSES head (kokatrn) | chance **0.153** | 0.5484 global, F1 0.5343 | STATE §7, exp203 |
| subbatch vs full-group centering | **0.0481** | 0.5574 same checkpoint | STATE §§24–25 |
| local/global rows in outer scorer | `npass=3` | `npass=2`, mean 0.766299 | exp233 vs exp234 |
| within-fold position used on global arrays | **0.0599 / 0.0617 / ≈0.06** | 0.759917 global reconstruction | exp224/226/210 |
| no test id join / per-model log-probs discarded | no auditable test artifact | `--save_lp` must persist `LP` dict | cell 23/28 |

**Final gate reminder:** even a clean port does not authorize a submission. Canonical in-fold
0.7754 is reproducible but prompt-disjoint ≥3/4 is still unmet (2/4), real LB = 0.696, top-3 =
0.770. No kernel push, no `kaggle competitions submit`, no notebook edit follows from this file.
