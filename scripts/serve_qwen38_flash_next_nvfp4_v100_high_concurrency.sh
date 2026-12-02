#!/usr/bin/env bash
# Validated TP4 V100 v5.6-opt high-concurrency profile (Target-Only):
#   - .v100w instant boot (~82s), 8K macro-chunks + fused MoE-RS + Branch-HC M<=512
#   - Default (FP16 KV, C64): 1,302+ tok/s agg / 1,452+ tok/s dec, 0 retractions
#   - C128 mode (FP8 E5M2 KV + W8A16 Dense):
#       KV_CACHE_DTYPE=fp8_e5m2 SGLANG_SM70_W8A16_DENSE=1 \
#       bash scripts/serve_qwen38_flash_next_nvfp4_v100_high_concurrency.sh \
#         RadixArk/Qwen3.8-Flash-Next-NVFP4 \
#         --mem-fraction-static 0.85 --max-running-requests 128 \
#         --max-mamba-cache-size 384 --max-total-tokens 294912 \
#         --cuda-graph-bs 1 2 4 8 16 24 32 48 64 96 128
#     -> 1,441 tok/s agg / 1,579 median dec / 1,796 peak server dec tok/s @ C128!
set -euo pipefail

q38_profile_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
q38_repo_dir=$(cd -- "$q38_profile_dir/.." && pwd)
q38_cache_dir=${SGLANG_V100_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/sglang-v100/qwen38-v56}
q38_model=${1:-RadixArk/Qwen3.8-Flash-Next-NVFP4}
if (( $# )); then shift; fi
q38_revision=7b719225242aacd3dbd3f9407468c2ee9a9d2594

if [[ -d /usr/local/cuda-12.8 ]]; then
    export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
    case ":$PATH:" in
        *":/usr/local/cuda-12.8/bin:"*) ;;
        *) export PATH="/usr/local/cuda-12.8/bin:$PATH" ;;
    esac
fi

export PORT=${PORT:-8082}
export KV_CACHE_DTYPE=${KV_CACHE_DTYPE:-auto}
export PYTHONPATH="$q38_repo_dir/python"
export TORCH_CUDA_ARCH_LIST=7.0
export MAX_JOBS=${MAX_JOBS:-2}
export SGLANG_SM70_TURBOMIND_OPS_PATH=${SGLANG_SM70_TURBOMIND_OPS_PATH:-$q38_repo_dir/python/sglang/jit_kernel/_sm70_turbomind_v100.so}
export SGLANG_V100_DECODE_CUDA_BUILD_DIR=${SGLANG_V100_DECODE_CUDA_BUILD_DIR:-$q38_cache_dir/attention}
export SGLANG_V100_NVFP4_MOE_BUILD_DIR=${SGLANG_V100_NVFP4_MOE_BUILD_DIR:-$q38_cache_dir/moe}
export SGLANG_SM70_FAST_PACK=${SGLANG_SM70_FAST_PACK:-1}
export SGLANG_SM70_FAST_PACK_DIR=${SGLANG_SM70_FAST_PACK_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/sglang-v100/qwen38-v56-packs}
export SGLANG_SM70_V100W_BUILD_DIR=${SGLANG_SM70_V100W_BUILD_DIR:-$q38_cache_dir/v100w}
export SGLANG_SM70_V100W_THREADS=${SGLANG_SM70_V100W_THREADS:-4}
export SGLANG_SM70_W8A16_BUILD_DIR=${SGLANG_SM70_W8A16_BUILD_DIR:-$q38_cache_dir/w8a16}
export SGLANG_SM70_W8A16_DENSE=${SGLANG_SM70_W8A16_DENSE:-0}
export SGLANG_SM70_NV2_P2P=${SGLANG_SM70_NV2_P2P:-1}
export SGLANG_SM70_NV2_FUSED_MOE_RS=${SGLANG_SM70_NV2_FUSED_MOE_RS:-1}
export SGLANG_SM70_NV2_BUILD_DIR=${SGLANG_SM70_NV2_BUILD_DIR:-$q38_cache_dir/nv2}
export SGLANG_SM70_BRANCH_HC=${SGLANG_SM70_BRANCH_HC:-1}
export SGLANG_SM70_BRANCH_HC_MAX_M=${SGLANG_SM70_BRANCH_HC_MAX_M:-512}
export SGLANG_SM70_NV2_WEIGHT_ARENA=${SGLANG_SM70_NV2_WEIGHT_ARENA:-1}
export SGLANG_SM70_CUDA_GDN_DECODE=${SGLANG_SM70_CUDA_GDN_DECODE:-1}
export SGLANG_SM70_GDN_BUILD_DIR=${SGLANG_SM70_GDN_BUILD_DIR:-$q38_cache_dir/gdn}
export SGLANG_SM70_NVFP4_HMMA_PREFILL=${SGLANG_SM70_NVFP4_HMMA_PREFILL:-1}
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

mkdir -p "$SGLANG_V100_DECODE_CUDA_BUILD_DIR" "$SGLANG_V100_NVFP4_MOE_BUILD_DIR" \
    "$SGLANG_SM70_W8A16_BUILD_DIR" "$SGLANG_SM70_NV2_BUILD_DIR" \
    "$SGLANG_SM70_GDN_BUILD_DIR" "$SGLANG_SM70_V100W_BUILD_DIR" "$SGLANG_SM70_FAST_PACK_DIR"

exec bash "$q38_profile_dir/serve_qwen38_flash_next_nvfp4_v100.sh" "$q38_model" \
    --revision "$q38_revision" \
    --chunked-prefill-size 8192 \
    --max-prefill-tokens 8192 \
    --mem-fraction-static 0.88 \
    --max-running-requests 64 \
    --max-mamba-cache-size 196 \
    --disable-radix-cache \
    --cuda-graph-bs 1 2 4 8 16 24 32 48 64 \
    --prefill-max-requests 16 \
    "$@"
