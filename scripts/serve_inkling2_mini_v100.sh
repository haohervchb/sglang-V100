#!/usr/bin/env bash
# Production SM70 (Tesla V100) launcher for thinkingmachines/Inkling-2-Mini (26B-A5.4B).
# Supports all 7 V100 hardware topologies:
#   NVLink: nvlink-4x32 | nvlink-2x32 | 1x32 | nvlink-4x16 | nvlink-2x16
#   PCIe:   pcie-2x32   | pcie-2x16
set -euo pipefail

if [[ -d /usr/local/cuda-12.8 ]]; then
    export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
    case ":$PATH:" in
        *":/usr/local/cuda-12.8/bin:"*) ;;
        *) export PATH="/usr/local/cuda-12.8/bin:$PATH" ;;
    esac
elif [[ -d /usr/local/cuda ]]; then
    export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
    case ":$PATH:" in
        *":/usr/local/cuda/bin:"*) ;;
        *) export PATH="/usr/local/cuda/bin:$PATH" ;;
    esac
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PROFILE="${INKLING2_PROFILE:-nvlink-4x32}"
SPEC_MODE="${INKLING2_SPEC:-dspark}"   # dspark | none
PORT="${PORT:-8082}"
HOST="${HOST:-0.0.0.0}"
MODEL_PATH="${MODEL_PATH:-thinkingmachines/Inkling-2-Mini}"

EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --profile)
            PROFILE="$2"
            shift 2
            ;;
        --no-spec)
            SPEC_MODE="none"
            shift
            ;;
        --spec)
            SPEC_MODE="dspark"
            shift
            ;;
        --port)
            PORT="$2"
            shift 2
            ;;
        --host)
            HOST="$2"
            shift 2
            ;;
        --model-path)
            MODEL_PATH="$2"
            shift 2
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

# Resolve offline HF snapshot automatically when HF_HUB_OFFLINE=1
if [[ "${HF_HUB_OFFLINE:-0}" == "1" && "${MODEL_PATH}" == "thinkingmachines/Inkling-2-Mini" ]]; then
    HF_CACHE_BASE="${HF_HOME:-${HOME}/.cache/huggingface}/hub/models--thinkingmachines--Inkling-2-Mini"
    if [[ -f "${HF_CACHE_BASE}/refs/main" ]]; then
        SNAP_REV="$(cat "${HF_CACHE_BASE}/refs/main")"
        if [[ -d "${HF_CACHE_BASE}/snapshots/${SNAP_REV}" ]]; then
            MODEL_PATH="${HF_CACHE_BASE}/snapshots/${SNAP_REV}"
        fi
    fi
fi

# Defaults shared across profiles
KV_DTYPE="${KV_CACHE_DTYPE:-auto}"
CONTEXT_LEN="${CONTEXT_LENGTH:-65536}"
CHUNKED_PREFILL="${CHUNKED_PREFILL_SIZE:-8192}"
MAX_REQS="${MAX_RUNNING_REQUESTS:-16}"
MAX_TOTAL_TOKS=""
PCIE_FLAGS=()
GRAPH_BS=(1 2 3 4 6 8 12 16)
MEM_FRAC="${MEM_FRACTION_STATIC:-0.82}"
JIT_HEADROOM="${SGLANG_SM70_JIT_HEADROOM_GB:-5.5}"

case "${PROFILE}" in
    nvlink-4x32|4x32)
        TP_SIZE=4
        export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
        export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"
        export SGLANG_SM70_NV2_P2P=1
        CONTEXT_LEN="${CONTEXT_LENGTH:-131072}"
        MAX_TOTAL_TOKS="${MAX_TOTAL_TOKENS:-262144}"
        MAX_REQS="${MAX_RUNNING_REQUESTS:-24}"
        GRAPH_BS=(1 2 3 4 6 8 12 16)
        MEM_FRAC="${MEM_FRACTION_STATIC:-0.82}"
        JIT_HEADROOM="${SGLANG_SM70_JIT_HEADROOM_GB:-6.0}"
        ;;
    nvlink-2x32|2x32)
        TP_SIZE=2
        export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
        export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"
        export SGLANG_SM70_NV2_P2P=1
        CONTEXT_LEN="${CONTEXT_LENGTH:-131072}"
        MAX_TOTAL_TOKS="${MAX_TOTAL_TOKENS:-163840}"
        MAX_REQS="${MAX_RUNNING_REQUESTS:-24}"
        GRAPH_BS=(1 2 3 4 6 8 12 16)
        MEM_FRAC="${MEM_FRACTION_STATIC:-0.82}"
        JIT_HEADROOM="${SGLANG_SM70_JIT_HEADROOM_GB:-6.0}"
        ;;
    1x32|nvlink-1x32|pcie-1x32)
        TP_SIZE=1
        export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
        CONTEXT_LEN="${CONTEXT_LENGTH:-65536}"
        MAX_TOTAL_TOKS="${MAX_TOTAL_TOKENS:-45056}"
        CHUNKED_PREFILL="${CHUNKED_PREFILL_SIZE:-4096}"
        MAX_REQS="${MAX_RUNNING_REQUESTS:-16}"
        GRAPH_BS=(1 2 4 8 12 16)
        MEM_FRAC="${MEM_FRACTION_STATIC:-0.82}"
        JIT_HEADROOM="${SGLANG_SM70_JIT_HEADROOM_GB:-4.8}"
        ;;
    nvlink-4x16|4x16)
        TP_SIZE=4
        export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
        export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"
        export SGLANG_SM70_NV2_P2P=1
        export SGLANG_V100_VRAM_CAP_GIB="${SGLANG_V100_VRAM_CAP_GIB:-15.75}"
        CONTEXT_LEN="${CONTEXT_LENGTH:-65536}"
        MAX_TOTAL_TOKS="${MAX_TOTAL_TOKENS:-98304}"
        CHUNKED_PREFILL="${CHUNKED_PREFILL_SIZE:-4096}"
        MAX_REQS="${MAX_RUNNING_REQUESTS:-16}"
        GRAPH_BS=(1 2 4 8 12 16)
        MEM_FRAC="${MEM_FRACTION_STATIC:-0.78}"
        JIT_HEADROOM="${SGLANG_SM70_JIT_HEADROOM_GB:-4.2}"
        ;;
    nvlink-2x16|2x16)
        TP_SIZE=2
        export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
        export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"
        export SGLANG_SM70_NV2_P2P=1
        export SGLANG_V100_VRAM_CAP_GIB="${SGLANG_V100_VRAM_CAP_GIB:-15.75}"
        KV_DTYPE="${KV_CACHE_DTYPE:-fp8_e5m2}"
        CONTEXT_LEN="${CONTEXT_LENGTH:-32768}"
        MAX_TOTAL_TOKS="${MAX_TOTAL_TOKENS:-32768}"
        CHUNKED_PREFILL="${CHUNKED_PREFILL_SIZE:-4096}"
        MAX_REQS="${MAX_RUNNING_REQUESTS:-16}"
        GRAPH_BS=(1 2 4 8 12 16)
        MEM_FRAC="${MEM_FRACTION_STATIC:-0.82}"
        JIT_HEADROOM="${SGLANG_SM70_JIT_HEADROOM_GB:-3.0}"
        ;;
    pcie-2x32)
        TP_SIZE=2
        export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
        export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-PXB}"
        export SGLANG_SM70_NV2_P2P=0
        PCIE_FLAGS=(--disable-custom-all-reduce)
        CONTEXT_LEN="${CONTEXT_LENGTH:-131072}"
        MAX_TOTAL_TOKS="${MAX_TOTAL_TOKENS:-163840}"
        MAX_REQS="${MAX_RUNNING_REQUESTS:-24}"
        GRAPH_BS=(1 2 3 4 6 8 12 16)
        MEM_FRAC="${MEM_FRACTION_STATIC:-0.82}"
        JIT_HEADROOM="${SGLANG_SM70_JIT_HEADROOM_GB:-6.0}"
        ;;
    pcie-2x16)
        TP_SIZE=2
        export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
        export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-PXB}"
        export SGLANG_SM70_NV2_P2P=0
        PCIE_FLAGS=(--disable-custom-all-reduce)
        export SGLANG_V100_VRAM_CAP_GIB="${SGLANG_V100_VRAM_CAP_GIB:-15.75}"
        KV_DTYPE="${KV_CACHE_DTYPE:-fp8_e5m2}"
        CONTEXT_LEN="${CONTEXT_LENGTH:-32768}"
        MAX_TOTAL_TOKS="${MAX_TOTAL_TOKENS:-32768}"
        CHUNKED_PREFILL="${CHUNKED_PREFILL_SIZE:-4096}"
        MAX_REQS="${MAX_RUNNING_REQUESTS:-16}"
        GRAPH_BS=(1 2 4 8 12 16)
        MEM_FRAC="${MEM_FRACTION_STATIC:-0.82}"
        JIT_HEADROOM="${SGLANG_SM70_JIT_HEADROOM_GB:-3.0}"
        ;;
    *)
        echo "Unknown profile: ${PROFILE}" >&2
        echo "Valid profiles: nvlink-4x32 | nvlink-2x32 | 1x32 | nvlink-4x16 | nvlink-2x16 | pcie-2x32 | pcie-2x16" >&2
        exit 1
        ;;
esac

export PYTHONPATH="${REPO_ROOT}/python:${PYTHONPATH:-}"
export FLASHINFER_DISABLE_VERSION_CHECK="${FLASHINFER_DISABLE_VERSION_CHECK:-1}"
export SGLANG_CUSTOM_ALLREDUCE_ALGO="${SGLANG_CUSTOM_ALLREDUCE_ALGO:-1stage}"
export SGLANG_SM70_FORCE_FP16="${SGLANG_SM70_FORCE_FP16:-1}"
export SGLANG_SM70_DENSE_GEMV="${SGLANG_SM70_DENSE_GEMV:-1}"
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION="${SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION:-0}"
export SGLANG_SM70_FAST_PACK="${SGLANG_SM70_FAST_PACK:-1}"
export SGLANG_SM70_INKLING2_W8A16="${SGLANG_SM70_INKLING2_W8A16:-1}"
export SGLANG_SM70_INKLING2_FP16_BLOCKS="${SGLANG_SM70_INKLING2_FP16_BLOCKS:-1}"
export SGLANG_SM70_JIT_HEADROOM_GB="${JIT_HEADROOM}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

PYTHON_BIN="${SGLANG_PYTHON:-${PYTHON_BIN:-python3}}"
if [[ -x "/home/rah/miniconda3/envs/sglang-v100/bin/python" && "${PYTHON_BIN}" == "python3" ]]; then
    PYTHON_BIN="/home/rah/miniconda3/envs/sglang-v100/bin/python"
fi

SPEC_FLAGS=()
if [[ "${SPEC_MODE}" == "dspark" ]]; then
    SPEC_FLAGS=(
        --speculative-algorithm DSPARK
        --speculative-dspark-block-size 7
        --speculative-num-draft-tokens 8
    )
fi

TOK_FLAGS=()
if [[ -n "${MAX_TOTAL_TOKS}" ]]; then
    TOK_FLAGS=(--max-total-tokens "${MAX_TOTAL_TOKS}")
fi

echo "=== Launching Inkling-2-Mini on V100 [profile=${PROFILE}, tp=${TP_SIZE}, spec=${SPEC_MODE}, kv=${KV_DTYPE}, port=${PORT}] ==="
exec "${PYTHON_BIN}" -m sglang.launch_server \
    --model-path "${MODEL_PATH}" \
    --served-model-name "thinkingmachines/Inkling-2-Mini" \
    --tp-size "${TP_SIZE}" \
    --dtype float16 \
    --kv-cache-dtype "${KV_DTYPE}" \
    --attention-backend triton \
    --sampling-backend pytorch \
    --page-size 64 \
    --context-length "${CONTEXT_LEN}" \
    --chunked-prefill-size "${CHUNKED_PREFILL}" \
    --max-running-requests "${MAX_REQS}" \
    --cuda-graph-bs "${GRAPH_BS[@]}" \
    --mem-fraction-static "${MEM_FRAC}" \
    --reasoning-parser inkling \
    --tool-call-parser inkling2 \
    --host "${HOST}" \
    --port "${PORT}" \
    "${PCIE_FLAGS[@]}" \
    "${TOK_FLAGS[@]}" \
    "${SPEC_FLAGS[@]}" \
    "${EXTRA_ARGS[@]}"
