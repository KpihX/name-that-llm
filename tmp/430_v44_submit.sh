#!/usr/bin/env bash
# Wait for Kaggle kernel v21 to finish, then submit it autonomously.
set -u
cd /home/kpihx/Labs/Pro/Kaggle/name-that-llm || exit 1
unset SSL_CERT_FILE REQUESTS_CA_BUNDLE CURL_CA_BUNDLE HTTPS_PROXY HTTP_PROXY https_proxy http_proxy ALL_PROXY
for i in $(seq 1 90); do
  ST=$(kaggle kernels status ivannkamdem/name-that-llm 2>&1 | tail -1)
  echo "$(date -u +%FT%TZ) $ST"
  case "$ST" in
    *COMPLETE*)
      kaggle competitions submit name-that-llm -k ivannkamdem/name-that-llm -v 21 \
        -m "Calibration alignment check v44 - compact LR PB115 head with public GLM marginal log-odds rule, k2 CV 0.755887" \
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
