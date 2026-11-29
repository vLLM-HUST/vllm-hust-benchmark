#!/bin/bash
set -eu
export VLLM_BATCH_INVARIANT=1 HF_HUB_OFFLINE=1
exec vllm serve /data/shared_upload/myc-instance-9455-1119-r1-model \
    --served-model-name qwen --port 18000 --max-model-len 16384 \
    --num-gpu-blocks-override 2048 --enforce-eager --enable-prefix-caching \
    --distributed-executor-backend mp --max-num-batched-tokens 2048
