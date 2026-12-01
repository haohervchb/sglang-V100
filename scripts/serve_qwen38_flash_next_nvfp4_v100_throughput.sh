#!/usr/bin/env bash
# Validated TP4 V100 v5.4-opt profile: 262K FP16 KV, MTP-3/4, up to 16 concurrent agents.
#   - Prefill: Volta hmma.884 grouped NVFP4 MoE + grouped Page4 QSA + SP-HC (7,426 tok/s, 21.97s 160K)
#   - Decode:  Pair-chunked NVFP4 MoE + Volta hmma.884 dense GEMM + HC combine+norm
#   - Opt-in:  SGLANG_SM70_W8A16_DENSE=1 (+1.22 GB/GPU VRAM, +8-12% C16/Code-Edit; OCR 11/12)
#              --ep-size 4 (Zero-Dispatch TP4-Attn + EP4-MoE)
set -euo pipefail

q38_profile_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
q38_cache_dir=${XDG_CACHE_HOME:-$HOME/.cache}/sglang-v100/qwen38
q38_model=${1:-RadixArk/Qwen3.8-Flash-Next-NVFP4}
if (( $# )); then shift; fi

export SGLANG_SM70_NVFP4_HMMA_PREFILL=${SGLANG_SM70_NVFP4_HMMA_PREFILL:-1}
export SGLANG_SM70_W8A16_DENSE=${SGLANG_SM70_W8A16_DENSE:-0}
export SGLANG_SM70_W8A16_BUILD_DIR=${SGLANG_SM70_W8A16_BUILD_DIR:-$q38_cache_dir/w8a16}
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
