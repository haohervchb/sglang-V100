#!/usr/bin/env bash
# Validated TP4 V100 v5.3-opt profile: 262K FP16 KV, MTP-3/4, up to 16 concurrent agents.
set -euo pipefail

q38_profile_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
q38_model=${1:-RadixArk/Qwen3.8-Flash-Next-NVFP4}
if (( $# )); then shift; fi

export SGLANG_SM70_BATCHED_MOE=${SGLANG_SM70_BATCHED_MOE:-1}
export SGLANG_SM70_BATCHED_MOE32=${SGLANG_SM70_BATCHED_MOE32:-1}
export SGLANG_SM70_BATCHED_FUSIONS=${SGLANG_SM70_BATCHED_FUSIONS:-1}
export SGLANG_SM70_MOE_PAIRED_MIN_ROWS=${SGLANG_SM70_MOE_PAIRED_MIN_ROWS:-16}
export SGLANG_SM70_MTP_TAIL_PRUNE=${SGLANG_SM70_MTP_TAIL_PRUNE:-1}
export SGLANG_SM70_SP_HC=${SGLANG_SM70_SP_HC:-1}
export SGLANG_SM70_QSA_HMMA=${SGLANG_SM70_QSA_HMMA:-1}
export SGLANG_SM70_MTP_LOCAL_TOP1=${SGLANG_SM70_MTP_LOCAL_TOP1:-1}
export SGLANG_SM70_HC_COMBINE_NORM=${SGLANG_SM70_HC_COMBINE_NORM:-1}
export SGLANG_SM70_AR_PUSH16=${SGLANG_SM70_AR_PUSH16:-0}

exec bash "$q38_profile_dir/serve_qwen38_flash_next_nvfp4_v100_mtp.sh" "$q38_model" \
    --max-running-requests 16 \
    --cuda-graph-bs 1 2 3 4 5 6 7 8 12 16 \
    --mem-fraction-static 0.88 \
    --max-total-tokens 277280 \
    --max-mamba-cache-size 80 \
    --prefill-max-requests 8 \
    --mm-attention-backend fa2_v100 \
    "$@"
