#!/usr/bin/env bash
# Host / container-inner server launcher for meta-models/Muse-Glimmer-1.5-30B on 4x Tesla V100.
# License: MITNC-1.0
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-meta-models/Muse-Glimmer-1.5-30B}"
DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:-meta-models/Muse-Glimmer-1.5-30B-assistant}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-muse-glimmer-1.5-30b}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8082}"
TP_SIZE="${TP_SIZE:-4}"
MUSE_MODE="${MUSE_MODE:-w8a16}"   # w8a16 (default) | fp16 (exact FP16 weights)
MUSE_SPEC="${MUSE_SPEC:-dflash}"  # dflash (default, DFlash-2) | none (high-concurrency C=8..64)
CONTEXT_LENGTH="${CONTEXT_LENGTH:-1048576}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-128}"
ENABLE_MULTIMODAL="${ENABLE_MULTIMODAL:-1}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ "$MUSE_SPEC" == "dflash" ]]; then
    SWA_FULL_TOKENS_RATIO="${SWA_FULL_TOKENS_RATIO:-0.11}"
    CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-8192}"
    CUDA_GRAPH_BS=(1 2 4 8 12 16 24 32 48 64)
    export SGLANG_DFLASH_MAX_BS="${SGLANG_DFLASH_MAX_BS:-16}"
    export SGLANG_DFLASH_TIERED="${SGLANG_DFLASH_TIERED:-1}"
elif [[ "$MUSE_SPEC" == "none" ]]; then
    SWA_FULL_TOKENS_RATIO="${SWA_FULL_TOKENS_RATIO:-0.14}"
    CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-8192}"
    CUDA_GRAPH_BS=(1 2 4 8 12 16 24 32 48 64)
else
    echo "Unsupported MUSE_SPEC=$MUSE_SPEC (expected dflash or none)" >&2
    exit 2
fi

if [[ "$MUSE_MODE" == "w8a16" ]]; then
    export SGLANG_SM70_W8A16_DENSE="${SGLANG_SM70_W8A16_DENSE:-1}"
    export SGLANG_SM70_W8A16_LM_HEAD="${SGLANG_SM70_W8A16_LM_HEAD:-1}"
    if [[ "$MUSE_SPEC" == "dflash" ]]; then
        MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.72}"
    else
        MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.85}"
    fi
    export SGLANG_SM70_JIT_HEADROOM_GB="${SGLANG_SM70_JIT_HEADROOM_GB:-2.5}"
elif [[ "$MUSE_MODE" == "fp16" ]]; then
    export SGLANG_SM70_W8A16_DENSE="${SGLANG_SM70_W8A16_DENSE:-0}"
    export SGLANG_SM70_W8A16_LM_HEAD="${SGLANG_SM70_W8A16_LM_HEAD:-0}"
    if [[ "$MUSE_SPEC" == "dflash" ]]; then
        MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.62}"
    else
        MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.88}"
    fi
    export SGLANG_SM70_JIT_HEADROOM_GB="${SGLANG_SM70_JIT_HEADROOM_GB:-1.5}"
else
    echo "Unsupported MUSE_MODE=$MUSE_MODE (expected w8a16 or fp16)" >&2
    exit 2
fi

export SGLANG_MUSE_SM70_FAST="${SGLANG_MUSE_SM70_FAST:-1}"
export SGLANG_SM70_NV2_P2P="${SGLANG_SM70_NV2_P2P:-1}"
export SGLANG_SM70_FAST_PACK="${SGLANG_SM70_FAST_PACK:-1}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"

ARGS=(
    -m sglang.launch_server
    --model-path "$MODEL_PATH"
    --served-model-name "$SERVED_MODEL_NAME"
    --host "$HOST"
    --port "$PORT"
    --tp "$TP_SIZE"
    --dtype float16
    --attention-backend triton
    --context-length "$CONTEXT_LENGTH"
    --max-running-requests "$MAX_RUNNING_REQUESTS"
    --swa-full-tokens-ratio "$SWA_FULL_TOKENS_RATIO"
    --chunked-prefill-size "$CHUNKED_PREFILL_SIZE"
    --mem-fraction-static "$MEM_FRACTION_STATIC"
    --disable-piecewise-cuda-graph
    --cuda-graph-bs "${CUDA_GRAPH_BS[@]}"
    --reasoning-parser muse
    --tool-call-parser muse
)

if [[ "$MUSE_SPEC" == "dflash" ]]; then
    ARGS+=(
        --speculative-algorithm DFLASH
        --speculative-draft-model-path "$DRAFT_MODEL_PATH"
        --speculative-draft-attention-backend triton
    )
fi

if [[ "$ENABLE_MULTIMODAL" == "1" ]]; then
    ARGS+=(--enable-multimodal)
fi

exec "$PYTHON_BIN" "${ARGS[@]}" "$@"
