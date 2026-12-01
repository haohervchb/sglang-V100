#!/usr/bin/env bash
# Validated TP4 V100 v5.3-opt high-concurrency profile: Target-Only, FP16 KV, up to 64 requests (1,302 tok/s agg / 1,452 tok/s dec).
set -euo pipefail

q38_profile_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
q38_repo_dir=$(cd -- "$q38_profile_dir/.." && pwd)
q38_cache_dir=${XDG_CACHE_HOME:-$HOME/.cache}/sglang-v100/qwen38
q38_model=${1:-RadixArk/Qwen3.8-Flash-Next-NVFP4}
if (( $# )); then shift; fi
q38_revision=7b719225242aacd3dbd3f9407468c2ee9a9d2594

export PORT=${PORT:-8082}
export KV_CACHE_DTYPE=${KV_CACHE_DTYPE:-auto}
export PYTHONPATH="$q38_repo_dir/python"
export TORCH_CUDA_ARCH_LIST=7.0
export MAX_JOBS=${MAX_JOBS:-2}
export SGLANG_SM70_TURBOMIND_OPS_PATH=${SGLANG_SM70_TURBOMIND_OPS_PATH:-$q38_repo_dir/python/sglang/jit_kernel/_sm70_turbomind_v100.so}
export SGLANG_V100_DECODE_CUDA_BUILD_DIR=${SGLANG_V100_DECODE_CUDA_BUILD_DIR:-$q38_cache_dir/attention}
export SGLANG_V100_NVFP4_MOE_BUILD_DIR=${SGLANG_V100_NVFP4_MOE_BUILD_DIR:-$q38_cache_dir/moe}
export SGLANG_SM70_BATCHED_MOE=${SGLANG_SM70_BATCHED_MOE:-1}
export SGLANG_SM70_BATCHED_MOE32=${SGLANG_SM70_BATCHED_MOE32:-1}
export SGLANG_SM70_BATCHED_FUSIONS=${SGLANG_SM70_BATCHED_FUSIONS:-1}
export SGLANG_SM70_MOE_PAIRED_MIN_ROWS=${SGLANG_SM70_MOE_PAIRED_MIN_ROWS:-16}
export SGLANG_SM70_MOE_PREFILL_2K=${SGLANG_SM70_MOE_PREFILL_2K:-1}
export SGLANG_SM70_QSA_GROUPED_PREFILL=${SGLANG_SM70_QSA_GROUPED_PREFILL:-1}
export SGLANG_SM70_QSA_HMMA=${SGLANG_SM70_QSA_HMMA:-1}
export SGLANG_SM70_SP_HC=${SGLANG_SM70_SP_HC:-1}
export SGLANG_SM70_HC_COMBINE_NORM=${SGLANG_SM70_HC_COMBINE_NORM:-1}
export SGLANG_SM70_AR_PUSH16=${SGLANG_SM70_AR_PUSH16:-0}
export SGLANG_CHUNKED_PREFILL_CACHE_ALIGN=${SGLANG_CHUNKED_PREFILL_CACHE_ALIGN:-2048}

mkdir -p "$SGLANG_V100_DECODE_CUDA_BUILD_DIR" "$SGLANG_V100_NVFP4_MOE_BUILD_DIR"

exec bash "$q38_profile_dir/serve_qwen38_flash_next_nvfp4_v100.sh" "$q38_model" \
    --revision "$q38_revision" \
    --chunked-prefill-size 4096 \
    --max-prefill-tokens 4096 \
    --mem-fraction-static 0.88 \
    --max-running-requests 64 \
    --max-mamba-cache-size 196 \
    --disable-radix-cache \
    --cuda-graph-bs 1 2 4 8 16 24 32 48 64 \
    --prefill-max-requests 16 \
    "$@"
