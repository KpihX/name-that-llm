#!/usr/bin/env bash
# Chaîne run5 (13/12 13:30) sur lieu : fetch modèles extra (Qwen2.5-7B +
# Qwen3-4B-base, dans /tmp) puis x_run_v8_gennaria.sh corrigé (GSQ stride + symlinks).
# Si GPU pris au moment du lancement (exit 3), réessaie toutes les 5 min,
# aucun lancement après lundi 01:00 (fermeture propre lundi 07:30).
set -u
WORK="/tmp/ntl-repro-v8"
LOG="$WORK/chain-run5.log"
log() { echo "[$(date '+%F %H:%M:%S')] $*" | tee -a "$LOG"; }
cd "$WORK" || exit 1
log "fetch modèles extra démarré"
bash x_fetch_v2_tmp.sh repro-v8-manifest-extra-models.tsv >>"$LOG" 2>&1
log "fetch terminé (exit $?) — vérification configs"
for rel in "qwen2.5/Transformers/7b/1" "qwen-3/Transformers/4b-base/1"; do
  if [ ! -f "$WORK/models-extra/$rel/config.json" ]; then
    log "MANQUANT $rel — abandon, pas de run5 incomplet"; exit 1
  fi
done
log "modèles extra OK"
CUTOFF=$(date -d "2026-12-14 01:00:00" +%s)
while :; do
  if [ "$(date +%s)" -ge "$CUTOFF" ]; then log "cutoff lundi 01:00 atteint — pas de lancement"; exit 1; fi
  bash x_run_v8_gennaria.sh > run_v8_setup.log 2>&1
  rc=$?
  log "x_run_v8_gennaria.sh exit $rc"
  if [ "$rc" -eq 0 ]; then log "run5 lancé"; exit 0; fi
  if [ "$rc" -eq 3 ]; then log "GPU occupé — attente 5 min"; sleep 300; continue; fi
  log "échec non-GPU — abandon"; exit "$rc"
done
