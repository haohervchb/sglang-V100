#!/usr/bin/env bash
# Validated TP4 V100 v5.5-opt profile: 262K FP16 KV, MTP-3/4, up to 16 concurrent agents.
#   - NV2 300 GB/s full-mesh direct P2P collectives (RS/AG/2-Shot AR) + static Branch-HC weight arena
#   - Branch-Sharded FP16 HyperConnection (95 post-PLE blocks): -950 MB/GPU lossless VRAM,
#     fused GEMV/HMMA + Lamport 1-shot Push AR + combine + GemmaRMSNorm
#   - Hybrid 2x128+1x64 Volta hmma.884 NVFP4 MoE prefill + grouped Page4 QSA + SP-HC:
#     7,492-7,579 tok/s prefill, 21.36s @ 160K (-39% vs v5.2)
#   - MTP-3/4 Prose 1K/1024: C1 150.4 | C4 423.3 | C8 636.0 | C16 863.3 agg / 1,008.7 dec tok/s
#   - Code-Edit 8K/512: C1 144.1 / 218.8 dec | C4 274.8 / 597.7 dec tok/s
#   - Opt-in: SGLANG_SM70_W8A16_DENSE=1, --ep-size 4
set -euo pipefail

q38_profile_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
q38_cache_dir=${XDG_CACHE_HOME:-$HOME/.cache}/sglang-v100/qwen38
q38_model=${1:-RadixArk/Qwen3.8-Flash-Next-NVFP4}
if (( $# )); then shift; fi

export SGLANG_SM70_NVFP4_HMMA_PREFILL=${SGLANG_SM70_NVFP4_HMMA_PREFILL:-1}
export SGLANG_SM70_W8A16_DENSE=${SGLANG_SM70_W8A16_DENSE:-0}
export SGLANG_SM70_W8A16_BUILD_DIR=${SGLANG_SM70_W8A16_BUILD_DIR:-$q38_cache_dir/w8a16}
export SGLANG_SM70_NV2_P2P=${SGLANG_SM70_NV2_P2P:-1}
export SGLANG_SM70_NV2_BUILD_DIR=${SGLANG_SM70_NV2_BUILD_DIR:-$q38_cache_dir/nv2}
export SGLANG_SM70_BRANCH_HC=${SGLANG_SM70_BRANCH_HC:-1}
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

mkdir -p "$SGLANG_SM70_NV2_BUILD_DIR" "$SGLANG_SM70_GDN_BUILD_DIR"

exec bash "$q38_profile_dir/serve_qwen38_flash_next_nvfp4_v100_mtp.sh" "$q38_model" \
    --max-running-requests 16 \
    --cuda-graph-bs 1 2 3 4 5 6 7 8 12 16 \
    --mem-fraction-static 0.88 \
    --max-total-tokens 277280 \
    --max-mamba-cache-size 80 \
    --prefill-max-requests 8 \
    --mm-attention-backend fa2_v100 \
    "$@"
