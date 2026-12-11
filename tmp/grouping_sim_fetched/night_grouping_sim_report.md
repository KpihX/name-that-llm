# Simulation de regroupement test — stack propre +3 (sans prompt_id)

Date : 2026-12-10 (nuit, avant fermeture 07:30). Protocole : prompt_id caché
sur le train, groupes inférés par TF-IDF word 1-2gram + MiniBatchKMeans k=100
(seed 0, recette v43). HGB i200_l31, folds groupés seed 0 (identiques partout,
seul le centrage utilise les groupes inférés).

## Fidélité du regroupement (vs 150 vrais prompts)
- ARI = 0.0276 ; NMI = 0.6085 ; pureté = 0.3246
- Paires : précision = 0.0202 ; rappel = 0.8861 ; F1 = 0.0396
- Clusters inférés : 100, taille min 1, max 1389, moyenne 27.0, singletons 53

## Stack propre +3, balanced accuracy groupée
- Référence (vrais groupes) : 0.6094 (attendu 0,6650)
- MISMATCH train-vrai / test-inféré (cas réel au test) : 0.5075 (delta -0.1019)
- RETRAIN tout-inféré : 0.5271 (delta -0.0823)
- Contrôle formule (re-centrage vrai) : 0.5983
- k2 : baseline 0.6090 ; mismatch 0.5126 ; retrain 0.5257

## Verdict centrage sans prompt_id : NO-GO
- GO si le mismatch tient à moins de 0,02 de la référence ; CONDITIONAL si seul
  le retrain tient (il faudrait alors entraîner le stack sur groupes inférés) ;
  NO-GO sinon. Rappel : la barre de soumission reste 0,7516 — le stack propre
  +3 est à 0,6650 même avec les vrais groupes, donc ce verdict ne porte que
  sur la faisabilité du centrage, pas sur la soumission.
- Caveat : les fichiers *_center stockés ne sont pas reproduits exactement
  par soustraction de la moyenne de groupe des fichiers plain (fivefold :
  corr 0,916). Les BA inférées utilisent la définition « soustraction de la
  moyenne de groupe » du design v52.

Métriques JSON : grouping_sim_metrics.json. Durée : 76.8 s.
