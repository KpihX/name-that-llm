#!/usr/bin/env bash
# x_fetch_v2.sh — correctif du fetcher repro v8 (nuit 2026-12-10/11).
#
# DIAGNOSTIC (vérifié 2026-12-11 matin, sans calcul sur les machines X) :
#   La nuit dernière : 94 ok / 30 échecs, identiques sur lieu et saumon.
#   94 = exactement les 94 fichiers kernel ; 30 = exactement les 25 datasets
#   + 5 modèles. Cause systématique, pas réseau :
#   - Le manifeste TSV enregistre pour un dataset la taille totale NON COMPRESSÉE
#     (`totalBytes`, somme des fichiers) et pour un modèle la somme des tailles
#     des fichiers, alors que l'URL pointe vers une ARCHIVE (zip / tar.gz).
#   - x_fetch.sh exigeait `taille_téléchargée == taille_manifeste` exactement.
#   - Vérification par HEAD (11 déc. 2026, URLs signées encore valides) :
#       dophuchung/ntl-proxy-generations : manifeste 891 947 o, zip réel 322 990 o
#       qwen-lm/qwen-3 8b-base           : manifeste 16 393 043 378 o,
#                                          tar.gz réel 13 107 849 698 o
#     L'égalité ne peut jamais être atteinte : tout dataset/modèle, même
#     parfaitement téléchargé, était rejeté après 3 tentatives, zip/tar laissé
#     dans $BASE/dl/ (d'où les 468 Go « stagés » sur lieu/saumon).
#   - Les kernels passaient parce que leur taille manifeste est 0 et que la
#     branche kernel accepte tout fichier non vide.
#
# CORRECTIF v2 :
#   - dataset/modèle : on n'exige plus l'égalité avec totalBytes. On valide
#     l'archive elle-même (`unzip -t` / `tar -tzf`) puis on extrait ; la somme
#     des octets extraits est comparée à totalBytes à titre de contrôle
#     (avertissement seulement, l'invariant correct est sur l'extrait, pas
#     sur l'archive).
#   - RÉUTILISATION des 468 Go déjà sur place : si le zip/tar est déjà dans
#     $BASE/dl/ et passe le test d'intégrité, on l'extrait sans re-télécharger.
#     Un fichier partiel échoue le test et repart en téléchargement avec
#     reprise (`curl -C -`).
#   - Branches kernel/file inchangées (elles fonctionnaient ; la passe par
#     fichier utilise des tailles par fichier = tailles réelles).
#   - URLs signées datasets : X-Goog-Expires 72 h depuis le 10 déc. ~19:42,
#     donc valides jusqu'au ~13 déc. 19:42 — encore valides le soir du 11 déc.
#     Vérifier quand même avant le lancement ; si expirées, régénérer avec
#     build_manifest_zips.py / build_manifest_models_kernels.py.
#   - La passe par fichier (repro-v8-manifest-perfile.tsv) n'a que 406/1 184
#     lignes (arrêt sur 429) : la finir avant de lancer cette passe.
#
# Usage (soir, sur machine X, fenêtre DSI ouverte) :
#   nohup bash x_fetch_v2.sh repro-v8-manifest.tsv > /Data/ntl-repro-v8/fetch-v2.log 2>&1 &
#   puis, une fois la passe principale terminée, même commande avec le
#   manifeste par fichier.
set -u
MANIFEST="$1"
BASE="/Data/ntl-repro-v8"
DL="$BASE/dl"
mkdir -p "$BASE/kaggle/input" "$DL"
LOG="$BASE/fetch-v2-$(basename "$MANIFEST" .tsv).log"
PROGRESS="$BASE/fetch-progress-$(basename "$MANIFEST" .tsv).json"

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

mark() { # mark <slug> <status> <detail>
  python3 - "$PROGRESS" "$1" "$2" "$3" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
d = json.loads(p.read_text()) if p.exists() else {}
d[sys.argv[2]] = {"status": sys.argv[3], "detail": sys.argv[4], "ts": __import__("datetime").datetime.now().isoformat(timespec="seconds")}
p.write_text(json.dumps(d, indent=1))
PY
}

extracted_bytes() { # somme des octets des fichiers sous $1
  find "$1" -type f -exec stat -c%s {} + 2>/dev/null | awk '{s+=$1} END {print s+0}'
}

zip_ok() { unzip -t -q "$1" >>"$LOG" 2>&1; }
tar_ok() { tar -tzf "$1" >>"$LOG" 2>&1; }

n_ok=0; n_fail=0
while IFS=$'\t' read -r kind ref url size dest; do
  [ -z "$kind" ] && continue
  key="$ref"; [ "$kind" = "file" ] && key="$ref:$(basename "$dest")"
  log "=== $kind $ref (manifeste ${size} o) -> $dest"
  case "$kind" in
    dataset)
      zip="$DL/$(echo "$ref" | tr '/' '_').zip"
      if [ -d "$dest" ] && [ "$(find "$dest" -type f | wc -l)" -gt 0 ]; then
        log "déjà extrait: $dest — saut"
        mark "$ref" "done" "déjà présent"
        n_ok=$((n_ok+1)); continue
      fi
      # 1) réutiliser l'archive déjà sur place si elle est intègre
      ok=0
      if [ -f "$zip" ] && zip_ok "$zip"; then
        log "zip déjà présent et intègre: $zip — pas de re-téléchargement"
        ok=1
      else
        [ -f "$zip" ] && log "zip présent mais incomplet/corrompu — reprise du téléchargement"
        for try in 1 2 3; do
          if curl -L -C - --retry 3 --retry-delay 10 --connect-timeout 30 -o "$zip" "$url" 2>>"$LOG"; then
            got=$(stat -c%s "$zip" 2>/dev/null || echo 0)
            if [ "$got" -gt 0 ] && zip_ok "$zip"; then ok=1; break; else log "archive invalide après téléchargement ($got o, tentative $try)"; fi
          else
            log "curl échoué (tentative $try)"
          fi
          sleep 20
        done
      fi
      if [ "$ok" != 1 ]; then log "ÉCHEC téléchargement $ref"; mark "$ref" "failed" "download"; n_fail=$((n_fail+1)); continue; fi
      mkdir -p "$dest"
      if unzip -q -o "$zip" -d "$dest" >>"$LOG" 2>&1; then
        rm -f "$zip"
        ext=$(extracted_bytes "$dest")
        log "OK $ref extrait dans $dest (extrait $ext o, totalBytes manifeste $size o)"
        [ "$ext" != "$size" ] && log "AVERTISSEMENT: extrait $ext != totalBytes $size (archive OK, écart noté, pas bloquant)"
        mark "$ref" "done" "extrait"
        n_ok=$((n_ok+1))
      else
        log "ÉCHEC extraction $ref"; mark "$ref" "failed" "unzip"; n_fail=$((n_fail+1))
      fi
      ;;
    model)
      tar="$DL/$(echo "$ref" | tr '/' '_').tar.gz"
      if [ -f "$dest/config.json" ] || [ -f "$dest/model.safetensors.index.json" ]; then
        log "modèle déjà extrait: $dest — saut"
        mark "$ref" "done" "déjà présent"; n_ok=$((n_ok+1)); continue
      fi
      ok=0
      if [ -f "$tar" ] && tar_ok "$tar"; then
        log "tar déjà présent et intègre: $tar — pas de re-téléchargement"
        ok=1
      else
        [ -f "$tar" ] && log "tar présent mais incomplet/corrompu — reprise du téléchargement"
        for try in 1 2 3; do
          if curl -L -C - --retry 3 --retry-delay 10 --connect-timeout 30 -o "$tar" "$url" 2>>"$LOG"; then
            got=$(stat -c%s "$tar" 2>/dev/null || echo 0)
            if [ "$got" -gt 0 ] && tar_ok "$tar"; then ok=1; break; else log "archive invalide après téléchargement ($got o, tentative $try)"; fi
          else
            log "curl échoué (tentative $try)"
          fi
          sleep 20
        done
      fi
      if [ "$ok" != 1 ]; then log "ÉCHEC téléchargement modèle $ref"; mark "$ref" "failed" "download"; n_fail=$((n_fail+1)); continue; fi
      mkdir -p "$dest"
      if tar -xzf "$tar" -C "$dest" >>"$LOG" 2>&1; then
        rm -f "$tar"
        ext=$(extracted_bytes "$dest")
        log "OK modèle $ref extrait dans $dest (extrait $ext o, somme fichiers manifeste $size o)"
        [ "$ext" != "$size" ] && log "AVERTISSEMENT: extrait $ext != somme manifeste $size (archive OK, écart noté, pas bloquant)"
        mark "$ref" "done" "extrait"
        n_ok=$((n_ok+1))
      else
        log "ÉCHEC extraction modèle $ref"; mark "$ref" "failed" "untar"; n_fail=$((n_fail+1))
      fi
      ;;
    kernel|file)
      mkdir -p "$(dirname "$dest")"
      if [ -f "$dest" ] && { [ "$size" = "0" ] && [ "$(stat -c%s "$dest")" -gt 0 ]; } || { [ "$size" != "0" ] && [ "$(stat -c%s "$dest")" = "$size" ]; }; then
        log "fichier kernel déjà présent: $dest — saut"
        mark "$key" "done" "déjà présent"; n_ok=$((n_ok+1)); continue
      fi
      ok=0
      for try in 1 2 3; do
        if curl -L -C - --retry 3 --retry-delay 10 --connect-timeout 30 -o "$dest" "$url" 2>>"$LOG"; then
          got=$(stat -c%s "$dest" 2>/dev/null || echo 0)
          if { [ "$size" = "0" ] && [ "$got" -gt 0 ]; } || { [ "$size" != "0" ] && [ "$got" = "$size" ]; }; then ok=1; break; else log "taille inattendue $got != $size (tentative $try)"; fi
        else
          log "curl échoué (tentative $try)"
        fi
        sleep 20
      done
      if [ "$ok" = 1 ]; then log "OK kernel $ref -> $dest"; mark "$key" "done" "téléchargé"; n_ok=$((n_ok+1));
      else log "ÉCHEC kernel $ref"; mark "$key" "failed" "download"; n_fail=$((n_fail+1)); fi
      ;;
  esac
done < "$MANIFEST"
log "TERMINÉ : $n_ok ok, $n_fail échecs"
mark "__total__" "done" "$n_ok ok / $n_fail échecs"
