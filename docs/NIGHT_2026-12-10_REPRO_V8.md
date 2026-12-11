# Nuit 2026-12-10/11 — Reproduction APEX v8 : phase A incomplète, pas de run, pas de candidat

Fermeture 07:30 CET, ven 2026-12-11. Fenêtre DSI jusqu'à 07:45.

## Grouping sim — NO-GO (finlande, 18:15, CPU, 77 s)

- Fidélité clustering TF-IDF k=100 vs 150 vrais prompts : ARI 0,0276, NMI 0,6085,
  pureté 0,3246, F1 par paire 0,0396. Un cluster contient 1 389 lignes, 53 singletons.
- Stack propre+3 (sans pb115) : référence vrais groupes 0,6094 ;
  MISMATCH train-vrai / test-inféré 0,5075 (delta −0,102) ;
  RETRAIN tout-inféré 0,5271 (delta −0,082). GLM recall 0,21 en mismatch (vs 0,707).
- Contrôle formule : re-centrage vrai par soustraction de moyenne = 0,5983 vs 0,6094
  stocké — les `*_center` stockés ne sont pas des logits centrés (readouts sur
  features centrées, exp62/65b).
- Conclusion : le centrage de groupe sans `prompt_id` ne transfère pas pour le
  stack propre+3. Le design v52 qui en dépend est fermé sur ce point.
- Fichiers : `tmp/grouping_sim_fetched/` (metrics JSON, rapport, log).

## Repro v8 — phase A : 94/124 lignes OK, 30 échecs, phase B jamais lancée

- 18:15 : premier lanceur mort avec le redémarrage VM ~19:46 (log figé 18:15:49,
  phase A bloquée sur le dataset 1, rien déployé sur traquet/carrelet — machines
  reprises depuis par d'autres étudiants).
- 20:05 : scan frais, 6 machines libres en 24 Go VRAM. Choisies **lieu** et
  **saumon** (salle 34, RTX 3090 24 Go, /Data 745 Go libres — seules capables de
  tenir les ~650 Go). Fetcher détaché `x_fetch.sh` lancé sur les deux
  (lieu pid 259178, saumon pid 228756), téléchargement direct X par curl
  streaming sur URLs signées Kaggle (~43 Mo/s mesuré).
- Besoins réels du notebook : 29 datasets (538,1 Go) + 5 modèles Kaggle
  (106,7 Go) + 9 `kernel_sources` (94 fichiers) ≈ 650 Go. Manifeste 124 lignes.
- Résultat (identique sur les 2 machines) : fetchers terminés ~00:38/00:48,
  **94 ok, 30 échecs**, 468 Go dans `/Data/ntl-repro-v8/dl/` sur chaque machine.
  La passe par fichier (1 184 URLs, manifeste partiel 406 lignes) n'a jamais été
  lancée ; `x_run_v8.sh` refuse de lancer tant que la phase A est incomplète.
- Les 30 échecs incluent les fichiers critiques : les 3 segments GGUF glm53
  (395,7 Go au total) et les 5 modèles Kaggle (qwen-3 8b/14b-base, qwen2.5 14b,
  llama-3-1-8b-base, qwen-3-embedding 8b — 106,7 Go). Sans eux, le notebook ne
  peut pas tourner. Symptôme typique : réponse 172 octets (erreur) au lieu du
  contenu, puis 3 tentatives avec reprise échouées.
- Données laissées sur place : 468 Go par machine dans `/Data/ntl-repro-v8/dl/`
  (213 Go libres restants sur saumon) — à réutiliser ce soir (18:15) pour la
  reprise des 30 échecs + la passe par fichier, ou à supprimer sur demande.
- Fichiers : `tmp/repro_v8_manifest.tsv` (124 lignes, URLs signées retirées —
  elles expirent en 72 h et sont régénérées à chaque session),
  `tmp/repro_v8_manifest_perfile.tsv` (406 lignes, partiel),
  `tmp/repro_v8_datasets/` (inventaire 29 datasets),
  `tmp/x_fetch.sh`, `tmp/x_run_v8.sh`, `tmp/build_manifest*.py`,
  `tmp/kaggle_signed_url.py`, `tmp/repro_v8_fetch_progress_*.json`.

## Arrêt propre (vérifié 07:25–07:27 CET)

- lieu : aucun processus Muse (ni fetcher, ni curl, ni python), GPU 0 %, 140 MiB.
- saumon : idem, GPU 0 %, 124 MiB.
- Aucun job Muse en cours sur aucune machine X cette nuit après ~00:48.
  (traquet/carrelet de 18:15 n'ont jamais rien reçu et sont occupés par d'autres.)
- VM Muse redémarrée dans la nuit (`/root/.ssh` vidé à nouveau, restauré depuis
  `/home/hatch/.ssh` à 07:25 — même reset que le 10/12 matin).

## Kaggle (API directe, 07:28 CET)

- Dernière soumission inchangée : 2026-12-04 23:00, 0,693, ref 59365124.
- Kernel `ivannkamdem/name-that-llm` : statut ERROR (run de test v36 du 10/12
  07:29 CET), rien ne tourne.
- **Aucune soumission cette nuit : aucun candidat, preflight non applicable.**
  Rien de nouveau n'a été produit (pas de run notebook, pas de nouvel OOF).

## Ce soir 18:15

- Priorité inchangée : reproduire le 0,696.
- Reprendre les 30 échecs de la phase A (d'abord comprendre pourquoi les
  glm53 + modèles échouent — URLs signées régénérées, vérifier le 429/404),
  finir la passe par fichier, puis lancer la phase B (`x_run_v8.sh`).
- Re-vérifier SSH + scan frais au lancement (les machines de 18:15 sont prises).
