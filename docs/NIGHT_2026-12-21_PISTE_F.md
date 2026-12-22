# Night 2026-12-21/22 — Piste F: different-family backbones (OOF complete, gate pending)

Pre-declared before any result (see PROGRESS.md 2026-12-21 18:15): 4 families
absent from the deployed proxy (q14/q8/ll8/modernbert), exact qmlp2 recipe
(HEAD=mlp, BS=8, EPOCHS=4, SEED=42, folds2, LoRA r16, 9-layer pool),
HF selective download direct on X machines. Scripts in `tmp/fam21/`.

Arms / hosts (fold0..4):
- mistral Mistral-7B-v0.3: silure, requin, raie, murene, mulet
- granite granite-3.3-8b-base: carrelet, roussette, baudroie, truite, baudroie
  (f1/f3/f4 redeployed 20:07-20:18 after original coucou/anchois/hibou GPUs
  were taken by other students; f2+f4 share baudroie out/, distinct files)
- phi Phi-4-mini-instruct: mouette, dindon, venturi, temporal, sternum
- smollm SmolLM3-3B-Base: bengali, somme, rover, rolls, porsche

## Result: 20/20 folds done 2026-12-21 18:48-21:23 CET

held_acc ep3 per fold (ep2 in parentheses where notable):

- mistral: 0.4564 / 0.4407 / 0.4352 / 0.3815 / 0.4222 — mean **0.4272**
- granite: 0.4490 (ep2 0.4675) / 0.4148 / 0.4019 / 0.3852 / 0.4241 — mean **0.4150**
- phi:     0.3785 / 0.3926 / 0.3796 / 0.3759 / 0.3315 — mean **0.3716**
- smollm:  0.4750 / 0.3944 / 0.4167 / 0.4241 / 0.4000 — mean **0.4220**

For reference qmlp2 (Qwen3-8B) ep3 mean was ~0.436. No arm is obviously
stronger alone; the question is orthogonality in blend, which only the
gate decides.

## Gate: NOT run at morning close — first task next window

Morning close 2026-12-22 ran late (SSH approval cards: /root/.ssh was empty,
connections went direct instead of via the Allemagne gateway; restored
~08:00). All 20 hosts verified sequentially ~08:02: no Muse process anywhere,
GPUs idle except murene (16.9 GB / 99%, another student, no Muse proc).
Nothing ran in daytime: watchers cut off 04:00, no fold start after 06:00,
last fold finished 21:23.

The pre-declared gate (`tmp/fam21/gate_fam.py`, CPU on an X machine,
layout: train.csv + folds2.npy + outputs/ proxy OOFs +
fam-out/<arm>/<host>/ meta+ep2/ep3 logits) was deliberately NOT run after
the 07:45 window close, and no local compute either. Collected outputs
(meta + ep2/ep3 logits + logs, 20 folds) are in the Muse workspace
`hackathon-llm/fam21-out/<arm>/<host>/`; proxy OOFs in `gate20-stage/outputs/`.

Gate criterion (unchanged, pre-declared): per arm ep3, blend cross-fit
k2 fresh48 base 60000, PASS only if delta >= +0.005 AND >=4/5 folds
positive vs deployed proxy AND vs exp2 cell. Secondaries: last2,
fixed w=0.08, 4-arm ensemble. PASS -> build deployable candidate
(adapters + base attached on Kaggle + int8 single-T4 inference proven in
commit run) + preflight + direct submission. FAIL everywhere ->
different-family piste closed with evidence, no submission.

## Kaggle

Unchanged: latest v62 ref 60134127 COMPLETE public 0.682, v56 0.692,
v55 0.691, best v8 0.696 / v51 0.693. No submission (no gate, no candidate).
