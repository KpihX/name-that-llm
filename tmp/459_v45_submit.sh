#!/usr/bin/env bash
# Wait for Kaggle kernel v22 to finish, then submit it autonomously.
set -u
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm || exit 1
unset SSL_CERT_FILE REQUESTS_CA_BUNDLE CURL_CA_BUNDLE HTTPS_PROXY HTTP_PROXY https_proxy http_proxy ALL_PROXY
for i in $(seq 1 90); do
  ST=$(kaggle kernels status ivannkamdem/name-that-llm 2>&1 | tail -1)
  echo "$(date -u +%FT%TZ) $ST"
  case "$ST" in
    *COMPLETE*)
      kaggle competitions submit name-that-llm -k ivannkamdem/name-that-llm -v 22 \
        -f submission.parquet \
        -m "Calibration alignment check v45 - runtime novel-pool head plus GLM rule, k2 CV 0.756208" \
        2>&1 | tail -6
      break
      ;;
    *Error*|*Failed*|*CANCELLED*)
      echo KERNEL_FAILED
      break
      ;;
  esac
  sleep 120
done
