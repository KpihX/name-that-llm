#!/usr/bin/env bash
# Téléchargeur côté machine X pour la repro v8 — tourne DÉTACHÉ (nohup), survit à un redémarrage de la VM.
# Entrée : manifeste TSV (1 ligne par artefact) :
#   dataset|<slug>|<url>|<size_octets>|<destdir>
#   model|<ref>|<url>|<size_octets>|<destdir>        (tar.gz -> extraction, zip supprimé ensuite)
#   kernel|<slug>|<url>|<size_octets>|<destfile>      (fichier unique, URL signée)
#   file|<slug>|<url>|<size_octets>|<destfile>        (fichier unique d'un dataset sans zip, URL signée)
# Destinations : datasets/modèles/kernels sous $BASE/kaggle/input/ (racine /kaggle/input simulée).
#   $BASE = /Data/ntl-repro-v8  (gros fichiers ; /Data 745 Go libres sur lieu/saumon)
#   Les zips/tars transitent par $BASE/dl/ et sont supprimés après extraction vérifiée.
# Usage : nohup bash x_fetch.sh <manifeste.tsv> > $BASE/fetch.log 2>&1 &
set -u
MANIFEST="$1"
BASE="/Data/ntl-repro-v8"
DL="$BASE/dl"
mkdir -p "$BASE/kaggle/input" "$DL"
LOG="$BASE/fetch-$(basename "$MANIFEST" .tsv).log"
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

n_ok=0; n_fail=0
while IFS=$'\t' read -r kind ref url size dest; do
  [ -z "$kind" ] && continue
  key="$ref"; [ "$kind" = "file" ] && key="$ref:$(basename "$dest")"
  log "=== $kind $ref (${size} o) -> $dest"
  case "$kind" in
    dataset)
      zip="$DL/$(echo "$ref" | tr '/' '_').zip"
      if [ -d "$dest" ] && [ "$(find "$dest" -type f | wc -l)" -gt 0 ]; then
        log "déjà extrait: $dest — saut"
        mark "$ref" "done" "déjà présent"
        n_ok=$((n_ok+1)); continue
      fi
      # téléchargement streaming + reprise (3 tentatives)
      ok=0
      for try in 1 2 3; do
        if curl -L -C - --retry 3 --retry-delay 10 --connect-timeout 30 -o "$zip" "$url" 2>>"$LOG"; then
          got=$(stat -c%s "$zip" 2>/dev/null || echo 0)
          if [ "$got" = "$size" ]; then ok=1; break; else log "taille inattendue $got != $size (tentative $try)"; fi
        else
          log "curl échoué (tentative $try)"
        fi
        sleep 20
      done
      if [ "$ok" != 1 ]; then log "ÉCHEC téléchargement $ref"; mark "$ref" "failed" "download"; n_fail=$((n_fail+1)); continue; fi
      mkdir -p "$dest"
      if unzip -q -o "$zip" -d "$dest" >>"$LOG" 2>&1; then
        rm -f "$zip"
        log "OK $ref extrait dans $dest"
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
      for try in 1 2 3; do
        if curl -L -C - --retry 3 --retry-delay 10 --connect-timeout 30 -o "$tar" "$url" 2>>"$LOG"; then
          got=$(stat -c%s "$tar" 2>/dev/null || echo 0)
          if [ "$got" = "$size" ]; then ok=1; break; else log "taille inattendue $got != $size (tentative $try)"; fi
        else
          log "curl échoué (tentative $try)"
        fi
        sleep 20
      done
      if [ "$ok" != 1 ]; then log "ÉCHEC téléchargement modèle $ref"; mark "$ref" "failed" "download"; n_fail=$((n_fail+1)); continue; fi
      mkdir -p "$dest"
      if tar -xzf "$tar" -C "$dest" >>"$LOG" 2>&1; then
        rm -f "$tar"
        log "OK modèle $ref extrait dans $dest"
        mark "$ref" "done" "extrait"; n_ok=$((n_ok+1))
      else
        log "ÉCHEC extraction modèle $ref"; mark "$ref" "failed" "untar"; n_fail=$((n_fail+1))
      fi
      ;;
    kernel|file)
      mkdir -p "$(dirname "$dest")"
      # taille 0 = inconnue (liste kernel) : on accepte tout fichier non vide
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
