#!/usr/bin/env bash
# Poll the live Kaggle submissions until v44 (ref 59316803) has a public score.
set -u
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm || exit 1
unset SSL_CERT_FILE REQUESTS_CA_BUNDLE CURL_CA_BUNDLE HTTPS_PROXY HTTP_PROXY https_proxy http_proxy ALL_PROXY
OUT=assets/outputs/v44_score_watch.json
for i in $(seq 1 180); do
  LINE=$(kaggle competitions submissions name-that-llm 2>&1 | grep '^59316803' || true)
  echo "$(date -u +%FT%TZ) $LINE"
  if echo "$LINE" | grep -q 'COMPLETE'; then
    printf '{"status":"SCORED","ref":"59316803","line":%s,"captured_utc":"%s"}\n' \
      "$(printf '%s' "$LINE" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))')" "$(date -u +%FT%TZ)" > "$OUT"
    echo V44_SCORED
    break
  fi
  sleep 300
done
