#!/usr/bin/env bash
# Watcher GPU week-end 2026-12-12 v2 : attend un GPU libre (poll 5 min,
# jusqu'à lundi 2026-12-14 06:00) puis lance x_run_v8.sh.
# Correctif v2 (18:15) : la v1 sortait dès que x_run_v8.sh avait spawné
# le run — le run de 14:41 est mort en secondes (pyarrow manquant) et
# plus rien ne surveillait. Ici on surveille run_v8.py après lancement :
# s'il meurt en <15 min, on archive son log et on réessaie (max 3
# tentatives au total), sinon on le laisse tourner et on sort.
# Correctif 2026-12-12 20:00 : la tentative 1/3 (18:34) est morte sur
# NameError get_ipython (%%writefile en python plain) ; x_run_v8.sh
# lance désormais via ipython. Ce watcher accepte le nombre de
# tentatives déjà consommées en argument ($1) pour ne pas remettre le
# compteur à zéro au redémarrage, et ne lance plus après lundi 01:00
# (run ~3-6 h, fermeture lundi 07:30) tout en continuant le poll
# jusqu'à lundi 06:00.
set -u
WORK="/tmp/ntl-repro-v8"
LOG="$WORK/watch-gpu-phaseb.log"
log() { echo "[$(date '+%F %H:%M:%S')] $*" >> "$LOG"; }
attempts="${1:-0}"
case "$attempts" in (*[!0-9]*|'') attempts=0;; esac
log "watcher GPU v2 démarré (pid $$, tentatives déjà consommées : $attempts/3)"
for i in $(seq 1 492); do
  if [ "$(date +%s)" -ge "$(date -d '2026-12-14 06:00' +%s)" ]; then
    log "borne lundi 06:00 atteinte — abandon watcher"
    exit 1
  fi
  if [ "$(date +%s)" -ge "$(date -d '2026-12-14 01:00' +%s)" ]; then
    log "cutoff lundi 01:00 dépassé — plus de lancement, poll jusqu'à 06:00 (poll $i)"
    sleep 300
    continue
  fi
  if pgrep -f "run_v8.py" >/dev/null 2>&1; then
    log "run_v8.py déjà en cours — watcher terminé"
    exit 0
  fi
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
  UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
  if [ -n "${USED:-}" ] && [ "$USED" -lt 1000 ] 2>/dev/null; then
    attempts=$((attempts+1))
    log "GPU libre (${USED} MiB, util ${UTIL}%) — lancement phase B (tentative $attempts/3)"
    [ -f "$WORK/run_v8.log" ] && cp "$WORK/run_v8.log" "$WORK/run_v8.log.attempt$attempts.$(date +%H%M%S)" 2>/dev/null
    cd "$WORK" && bash x_run_v8.sh >> "$LOG" 2>&1
    RC=$?
    log "x_run_v8.sh terminé (exit $RC)"
    if [ "$RC" -eq 3 ]; then
      attempts=$((attempts-1))
      log "GPU repris entre-temps — reprise du poll"
    elif [ "$RC" -ne 0 ]; then
      log "échec setup phase B (exit $RC) — voir run_v8_setup.log, abandon watcher"
      exit "$RC"
    else
      # Surveiller le run spawné : mort rapide = échec à réessayer.
      sleep 60
      alive=0
      for w in $(seq 1 14); do
        if pgrep -f "run_v8.py" >/dev/null 2>&1; then alive=1; sleep 60; else alive=0; break; fi
      done
      if [ "$alive" = 1 ] && pgrep -f "run_v8.py" >/dev/null 2>&1; then
        log "run_v8.py vivant après 15 min — watcher terminé, run en cours"
        exit 0
      fi
      log "run_v8.py mort en <15 min (tentative $attempts) — dernières lignes :"
      tail -n 15 "$WORK/run_v8.log" >> "$LOG" 2>&1
      if [ "$attempts" -ge 3 ]; then
        log "3 tentatives épuisées — abandon watcher, diagnostic au prochain point"
        exit 1
      fi
      log "reprise du poll pour nouvelle tentative"
    fi
  else
    log "GPU occupé (${USED:-?} MiB, util ${UTIL:-?}%) — attente 5 min (poll $i)"
  fi
  sleep 300
done
log "timeout watcher — abandon"
exit 1
