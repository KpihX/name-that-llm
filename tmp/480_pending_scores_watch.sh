#!/usr/bin/env bash
# Poll all pending calibration submissions until each has a public score.
set -u
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm || exit 1
unset SSL_CERT_FILE REQUESTS_CA_BUNDLE CURL_CA_BUNDLE HTTPS_PROXY HTTP_PROXY https_proxy http_proxy ALL_PROXY
for ref in 59316803 59319792 59320965; do
  for i in $(seq 1 180); do
    LINE=$(kaggle competitions submissions name-that-llm 2>&1 | grep "^$ref" || true)
    echo "$(date -u +%FT%TZ) $ref $LINE"
    if echo "$LINE" | grep -q 'COMPLETE'; then
      echo "SCORED $ref $LINE" >> assets/outputs/pending_scores_scored.log
      break
    fi
    sleep 300
  done
done
echo ALL_PENDING_SCORES_CHECKED
