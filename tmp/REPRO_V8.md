# Reproduction APEX v8 (baseline 0,696) — état 2026-12-10 07:24 CET

## 1. Code source : RETROUVÉ localement, mais NON IDENTIQUE au code poussé

- Fichier : `nbs/Name_That_LLM.ipynb` — 34 cellules (21 code), 246 570 o, 207 575 car. de code.
- Ledger (`docs/SUBMISSIONS.md`, ligne v8 / BASELINE) : code hash poussé
  `b9ad6d59…` (ref Kaggle 58520656, soumis 2026-11-18, **LB 0,696**, CV 0,751648).
- Hash canonique local (méthode `scripts/preflight_kaggle.py:notebook_code_hash`) :
  `2c995c6aef5041670d7feb52545f302b250fc40a186b6c9b924893b4a99cf7e7`.
- **Mismatch confirmé** : le fichier local n'est PAS le code exact poussé.
  `git log` : un seul commit touche ce notebook (060ea81, 2026-12-04) — le repo
  n'a JAMAIS contenu le hash `b9ad6d59…` (ni le `733fb2cd…` post-format cité dans
  `docs/STATE.md`). Le code poussé n'existe qu'à ce jour sur Kaggle.
- Contenu vérifié quand même : cellule 0 = « SOTA 0.696 | Clean LoRA 0.684 Base +
  V1 GLM-5.3 Likelihood Graft on 2×T4 », `RUN_LIMIT_S = 7,5 h`, budget 8,8 h.
  Étapes : S10 Clean LoRA (base 0,684) + V1 GLM-5.3/Flash contrastive likelihood
  (moteur GGUF segmenté `segrun`, 6 segments flash + 19 segments glm53).

## 2. Ce qu'il faut pour relancer

- **GPU** : 2×T4 sur Kaggle ; sur X : 1 GPU 24 Go suffit en principe
  (salle 31 RTX A5000 / salle 34 RTX 3090) — V1 est séquentiel (GGUF IQ3),
  S10 = Qwen3-8B + adaptateurs. À valider à 18:15 (risque OOM sur 16 Go).
- **Temps estimé** : ~6,2 h pour 4 000 lignes test (S10 ~2,25 h / 1 200 lignes),
  limite 7,5 h, garde 8,8 h, plafond Kaggle 9 h. Sur X : même ordre, à mesurer.
- **Métrique** : balanced accuracy groupée par prompt.
  Critère de reproduction sur X : OOF train ≈ **0,751648 ± 0,01** (CV ledger).
  Le LB 0,696 ne se re-vérifie QUE par push + submit Kaggle ensuite.
- **Données** : `train.csv` (2 699), `test.csv`, `sample_submission.parquet`
  (déjà dans `workspace/hackathon-llm/resources/name-that-llm/`) +
  29 `dataset_sources` de `nbs/kernel-metadata.json` (dont les 3
  `tbn12321/glm53-*-mirror2` — remplacement des `jamesliebel/*` vidés le
  2026-11-30, fix v42 déjà dans les métadonnées) + 9 `kernel_sources` +
  10 `model_sources` (Qwen3 8B/14B, Qwen2.5, Llama-3.1-8B, embeddings 8B).
  Le notebook découvre segments/adaptateurs par glob sous `/kaggle/input/**`
  (seuls 2 chemins littéraux : `/kaggle/input/competitions`,
  `/kaggle/input/name-that-llm`).
- **Env X** : venv python 3.12 (uv) + torch cu121 (recette validée nuit 09/12),
  `nbconvert`, `scikit-learn`, `transformers`, `accelerate`, `peft`,
  `bitsandbytes`, `safetensors`. Scratch `/tmp/ntl-repro-v8/` (jamais le home NFS).

## 3. Script de lancement : PRÊT

- `tmp/launch_repro_v8.sh` (bash, `set -euo pipefail`).
- Phase A (VM, préparation uniquement) : staging `repro-v8-staging/`,
  copie train/test/sample + téléchargement des 29 datasets via
  `custom.kaggle/bin/kaggle_api.py download` (lecture seule, credential vault).
- Phase B (X) : check fenêtre (`scripts/check_window.py`), scan frais ou hosts
  en argument, rsync repo + inputs vers `/tmp/ntl-repro-v8/`, venv torch,
  `nbconvert` + réécriture du préfixe `/kaggle/input` → staging local,
  lancement `nohup` avec `timeout 39600` (kill dur 07:00, propre à 07:30).
- **Non testé en conditions réelles** (SSH coupé ce matin, voir §4) :
  le premier run à 18:15 doit d'abord valider venv + inputs + 10 premières
  minutes de log avant de laisser tourner 6 h.

## 4. Ce qui bloque encore

1. **Code exact poussé non récupérable en local** : `kaggle kernels pull` ne
   donne que la dernière version (v52), pas la v8. Règle Ivann 07:26 : JAMAIS
   via le site Kaggle / navigateur — tout par CLI directe avec le token du
   coffre (custom.kaggle). Piste : librairie KaggleApi avec le token en Bearer
   en contournant l'introspection (vérifié 07:26 : lectures submissions/statut
   OK) ; vérifier si l'API expose le téléchargement d'une version de kernel
   donnée, sinon la v8 exacte reste non récupérable et la repro porte sur le
   code local (hash `2c995c6a…`). État Kaggle vérifié 07:26 par CLI : dernière
   soumission 2026-12-04 23:00, 0,693 ; notebook en ERROR ; rien ne tourne,
   v8 non relancée.
2. **SSH coupé ce matin** : route port 22 via proxy 198.19.0.1:3128 bloquée
   (timeout banner / reset) sur allemagne, angleterre, autriche, atlas,
   ablette, traquet — vérifié 07:10–07:16, tentatives toutes les 3 min
   jusqu'à 07:28 (log `workspace/hackathon-llm/ssh-retry-v8-2026-12-10.log`).
   HTTPS vers portail.polytechnique.edu (200) et Kaggle OK : c'est la route
   SSH qui est bloquée, pas le réseau. Aucun déploiement possible tant que
   la route n'est pas revenue.
3. **Modèles HF** (`model_sources`, 10) : téléchargement depuis le hub HF sur X
   au runtime, non pré-stagé — à confirmer à 18:15 (poids Qwen3-8B/14B, 27B GSQ).
4. **Aucun calcul local** : règle Ivann 07:15 — VM = préparation/orchestration
   uniquement. Aucun smoke test CPU local fait (consigne corrigée).

## 5. Check-list 18:15 ce soir

1. `check_window.py` → fenêtre ouverte ; scan frais, choisir 2 machines 24 Go libres.
2. Vérifier SSH revenu (sinon : signaler, ne pas forcer).
3. Si possible : récupérer la v8 exacte via CLI/API Kaggle (JAMAIS le navigateur,
   règle Ivann 07:26) et comparer son hash à `b9ad6d59…` ; sinon lancer avec le
   code local en notant l'écart.
4. Lancer `tmp/launch_repro_v8.sh <host1> <host2>` ; vérifier venv + inputs +
   10 premières minutes de log ; laisser tourner ; kill dur 07:00, propre 07:30.
5. Au matin : BA groupée OOF vs 0,751648 ; si ≈, push + submit Kaggle pour
   re-vérifier le LB 0,696 (preflight requis, ne pas soumettre sans passer le preflight).
