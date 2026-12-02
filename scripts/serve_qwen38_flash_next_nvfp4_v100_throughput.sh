#!/usr/bin/env bash
# Validated TP4 V100 v5.6-opt profile: 262K FP16 KV, MTP-3/4, up to 16 concurrent agents.
#   - .v100w instant pre-packed rank loader (GIL-free 4-thread pread + double-buffered H2D +
#     in-place pinned PLE): 321s -> ~92s full server boot (3.5x faster), +606 MiB/GPU draft VRAM saved
#   - 8K macro-chunks + fused MoE top-k sum + shared-expert add + posted-write 3-peer NV2 ReduceScatter
#     + zero-pad per-request PLE _short_conv: 7,503-8,092 tok/s prefill (peak 8,568 tok/s),
#     20.21s @ 160K (+73.2% vs v5.2), 262K full-context needle PASS
#   - NV2 300 GB/s full-mesh direct P2P collectives + Branch-Sharded FP16 HC (M <= 512) + CUDA GDN decode
#   - Live 288-token rolling C8/C16: Prose 484/725 tok/s, Code 545/800+ tok/s (2x vs v5.2 263-295 tok/s)
#   - MTP-3/4 Prose 1K/1024: C1 133-150 | C4 399-423 | C8 636/701 dec | C16 875/938 dec tok/s
#   - Opt-in: SGLANG_SM70_W8A16_DENSE=1, --ep-size 4, SGLANG_SM70_FAST_PACK=0
set -euo pipefail

q38_profile_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
q38_cache_dir=${SGLANG_V100_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/sglang-v100/qwen38-v56}
q38_model=${1:-RadixArk/Qwen3.8-Flash-Next-NVFP4}
if (( $# )); then shift; fi

export SGLANG_SM70_FAST_PACK=${SGLANG_SM70_FAST_PACK:-1}
export SGLANG_SM70_FAST_PACK_DIR=${SGLANG_SM70_FAST_PACK_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/sglang-v100/qwen38-v56-packs}
export SGLANG_SM70_V100W_BUILD_DIR=${SGLANG_SM70_V100W_BUILD_DIR:-$q38_cache_dir/v100w}
export SGLANG_SM70_V100W_THREADS=${SGLANG_SM70_V100W_THREADS:-4}
export SGLANG_SM70_NVFP4_HMMA_PREFILL=${SGLANG_SM70_NVFP4_HMMA_PREFILL:-1}
export SGLANG_SM70_W8A16_DENSE=${SGLANG_SM70_W8A16_DENSE:-0}
export SGLANG_SM70_W8A16_BUILD_DIR=${SGLANG_SM70_W8A16_BUILD_DIR:-$q38_cache_dir/w8a16}
export SGLANG_SM70_NV2_P2P=${SGLANG_SM70_NV2_P2P:-1}
export SGLANG_SM70_NV2_FUSED_MOE_RS=${SGLANG_SM70_NV2_FUSED_MOE_RS:-1}
export SGLANG_SM70_NV2_BUILD_DIR=${SGLANG_SM70_NV2_BUILD_DIR:-$q38_cache_dir/nv2}
export SGLANG_SM70_BRANCH_HC=${SGLANG_SM70_BRANCH_HC:-1}
export SGLANG_SM70_BRANCH_HC_MAX_M=${SGLANG_SM70_BRANCH_HC_MAX_M:-512}
export SGLANG_SM70_NV2_WEIGHT_ARENA=${SGLANG_SM70_NV2_WEIGHT_ARENA:-1}
export SGLANG_SM70_CUDA_GDN_DECODE=${SGLANG_SM70_CUDA_GDN_DECODE:-1}
export SGLANG_SM70_GDN_BUILD_DIR=${SGLANG_SM70_GDN_BUILD_DIR:-$q38_cache_dir/gdn}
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

mkdir -p "$SGLANG_SM70_NV2_BUILD_DIR" "$SGLANG_SM70_GDN_BUILD_DIR" \
    "$SGLANG_SM70_V100W_BUILD_DIR" "$SGLANG_SM70_FAST_PACK_DIR"

exec bash "$q38_profile_dir/serve_qwen38_flash_next_nvfp4_v100_mtp.sh" "$q38_model" \
    --max-running-requests 16 \
    --cuda-graph-bs 1 2 3 4 5 6 7 8 12 16 \
    --mem-fraction-static 0.88 \
    --max-total-tokens 277280 \
    --max-mamba-cache-size 80 \
    --prefill-max-requests 8 \
    --mm-attention-backend fa2_v100 \
    "$@"
