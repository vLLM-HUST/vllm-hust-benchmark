#!/bin/bash
set -euo pipefail
cd /tmp/myc-9455-lite-curve-1129
export DOCKER_HOST=unix:///run/user/1007/nvidia-swe-docker.sock
export no_proxy='*' NO_PROXY='*' MSWEA_GLOBAL_CONFIG_DIR=/tmp/myc-swe-benefit-1129/config
export PYTHONPATH=/tmp/myc-swe-benefit-1129/lib:/tmp/myc-swe-benefit-1129 MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT=1
base=http://10.72.0.158
export SERVE_URL=$base:18081
export MODEL_ENDPOINTS=$base:18080/model-0,$base:18080/model-1,$base:18080/model-2,$base:18080/model-3
for arm in "$@"; do
    c=${arm:1}
    c=${c%%r*}
    if [ -s "$arm/summary.json" ]; then continue; fi
    for n in 0 1 2 3; do curl -fsS --max-time 5 "$base:18080/model-$n/v1/models" >/dev/null; done
    if [[ $arm == B* ]]; then curl -fsS --max-time 10 "$SERVE_URL/migration-identity" >identity-"$arm".json; fi
    python3 -u curve_client.py "$arm" "$c" "${WARMUP_SECONDS:-300}" "${MEASURE_SECONDS:-600}" >"$arm.log" 2>&1
    python3 audit_curve.py "$arm" >"$arm-audit.json"
done
