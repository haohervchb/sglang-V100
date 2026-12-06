#!/usr/bin/env bash
# Standalone Docker & host launcher for Qwen/Qwen4-35B-A3B-FP8 and Qwen/Qwen4-35B-A3B on Tesla V100.
# Works 100% repo-free with only Docker + this script (or directly via `docker run ... serve-qwen4`).
#
# Zero-config defaults:
#   - Auto-detects 4x32, 4x16, or 2x32 GPUs AND NVLink vs PCIe automatically
#     (full 300 GB/s NV2 P2P + Branch-HC on NVLink; safe NCCL fallback on PCIe cards)
#   - Variant: fp8 (Qwen/Qwen4-35B-A3B-FP8; set --variant bf16 or QWEN4_VARIANT=bf16 for full weights)
#   - Spec:    dflash2 (RadixArk/Qwen4-35B-A3B-Dflash2 block-4; set DFLASH_BLOCK_SIZE=8 for pure math or --spec none|mtp)
#   - Context: 1,048,576 (1M native context) + HiCache pinned Host RAM KV/Mamba/PLE/DFlash2 offload ON
#   - Parsers: --reasoning-parser qwen4, --tool-call-parser qwen4, --enable-multimodal DEFAULT ON
#   - Startup: .v100w instant pre-packed rank weight loader DEFAULT ON (~4s warm load)
#   - Weights: Auto-downloads from HuggingFace Hub if not found in $HF_HOME/hub
set -euo pipefail

q4_script_path=$(readlink -f -- "${BASH_SOURCE[0]}")
q4_script_dir=$(dirname -- "$q4_script_path")
q4_repo_dir=$(cd -- "$q4_script_dir/.." && pwd)

q4_image=${QWEN4_IMAGE:-geesegeesegeese/sglang-v100:v5.7}
q4_container=${QWEN4_CONTAINER:-qwen4-35b}
q4_cache=${HF_HOME:-$HOME/.cache/huggingface}
q4_jit_volume=${QWEN4_JIT_VOLUME:-qwen4-v100-jit}
q4_port=${PORT:-8082}
q4_variant=${QWEN4_VARIANT:-fp8}
q4_profile=${QWEN4_PROFILE:-auto}
q4_spec=${QWEN4_SPEC:-dflash2}
q4_label=org.sglang.qwen4.managed

usage() {
    cat <<'USAGE'
Usage:
  bash qwen4_35b.sh [PORT] [--port PORT | -p PORT] [extra flags...]
  bash qwen4_35b.sh [start|logs|status|stop|restart|recreate|pull|build|host] [--port PORT | PORT] [extra flags...]

Actions:
  start     Start Docker in the background (default).
  logs      Follow startup and request logs.
  status    Show container and readiness status.
  stop      Stop Docker, preserving its container and caches.
  restart   Restart the existing container.
  recreate  Replace the container with the selected image/settings; preserve caches.
  pull      Download the selected release image.
  build     Build the Docker image (requires the source checkout).
  host      Serve in this terminal (requires a prepared source checkout).

Common Flags:
  --port PORT, -p PORT, or positional PORT   HTTP API port (default: 8082)
  --profile PROFILE                          auto (default) | 4x32 | 4x16 | 2x32 | nvlink-* | pcie-*
  --variant VARIANT                          fp8 (default) | bf16
  --spec SPEC                                dflash2 (default, block-4; DFLASH_BLOCK_SIZE=8 optional) | none | mtp

Zero-config defaults:
  - Auto-detects 4x32, 4x16, or 2x32 GPUs AND NVLink vs PCIe automatically
  - 1M context (1,048,576) + HiCache pinned Host RAM KV/Mamba/PLE/DFlash2 offload ON
  - Reasoning parser (qwen4), tool-call parser (qwen4), multimodal vision, DFlash2-4 ON
  - .v100w instant warm startup ON (saved to $HF_HOME/v100w-packs)
  - Auto-downloads missing weights from HuggingFace Hub into $HF_HOME/hub
  - Set MODELS_DIR=/path/to/models to bind-mount pre-downloaded checkpoints at /models:ro
USAGE
}

# Resolve optional leading action (if first arg is a port or flag, action defaults to start!)
q4_action="start"
if (( $# )); then
    case "$1" in
        start|logs|status|stop|restart|recreate|pull|build|host|help|-h|--help)
            q4_action="$1"
            shift
            ;;
    esac
fi

if [[ "$q4_action" == "help" || "$q4_action" == "-h" || "$q4_action" == "--help" ]]; then
    usage
    exit 0
fi

# Parse launcher flags (--port / -p / positional port, --profile, --variant, --spec); forward the rest!
q4_pass_args=()
while (( $# )); do
    case "$1" in
        -p|--port)
            [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
            q4_port="$2"
            shift 2
            ;;
        --port=*)
            q4_port="${1#*=}"
            shift
            ;;
        -p=*)
            q4_port="${1#*=}"
            shift
            ;;
        --profile)
            [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
            q4_profile="$2"
            shift 2
            ;;
        --profile=*)
            q4_profile="${1#*=}"
            shift
            ;;
        --variant)
            [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
            q4_variant="$2"
            shift 2
            ;;
        --variant=*)
            q4_variant="${1#*=}"
            shift
            ;;
        --spec)
            [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
            q4_spec="$2"
            shift 2
            ;;
        --spec=*)
            q4_spec="${1#*=}"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            if [[ "$1" != -* && "$1" =~ ^[0-9]{1,5}$ ]]; then
                q4_port="$1"
            else
                q4_pass_args+=("$1")
            fi
            shift
            ;;
    esac
done

if [[ "$q4_action" == "host" ]]; then
    if [[ ! -r "$q4_script_dir/serve_qwen4_35b_a3b_v100.sh" ]]; then
        echo "Host serving needs the prepared source checkout. Start Docker with: bash $q4_script_path --port $q4_port" >&2
        exit 1
    fi
    exec env PORT="$q4_port" QWEN4_VARIANT="$q4_variant" QWEN4_PROFILE="$q4_profile" QWEN4_SPEC="$q4_spec" \
        bash "$q4_script_dir/serve_qwen4_35b_a3b_v100.sh" "${q4_pass_args[@]}"
fi

command -v docker >/dev/null || { echo "Docker is required for this command." >&2; exit 1; }
docker info >/dev/null 2>&1 || {
    echo "Cannot talk to the Docker daemon. Ensure Docker is running and your user is in the 'docker' group (or run with sudo)." >&2
    exit 1
}

if [[ $q4_action == start || $q4_action == recreate ]]; then
    if [[ ! $q4_port =~ ^[0-9]{1,5}$ ]] || (( 10#$q4_port < 1 || 10#$q4_port > 65535 )); then
        echo "PORT must be between 1 and 65535 (got: $q4_port)." >&2
        exit 2
    fi
fi

exists() { docker container inspect "$q4_container" >/dev/null 2>&1; }
managed() {
    if ! exists; then
        echo "Container $q4_container does not exist yet. Start it with: bash $q4_script_path --port $q4_port" >&2
        exit 1
    fi
    [[ $(docker inspect --format "{{index .Config.Labels \"$q4_label\"}}" "$q4_container") == true ]] || {
        echo "Container $q4_container was not created by this launcher; leaving it alone." >&2
        exit 1
    }
}

start() {
    if exists; then
        managed
        echo "Using existing container $q4_container. Use 'recreate' to apply a new image, port, or profile."
        docker update --restart=no "$q4_container" >/dev/null
        docker start "$q4_container"
        return
    fi
    if (true <>"/dev/tcp/127.0.0.1/$q4_port") 2>/dev/null; then
        echo "Port $q4_port is in use. Stop the current server or choose another port (e.g. --port $((q4_port + 1)))." >&2
        exit 1
    fi
    mkdir -p "$q4_cache/hub" "$q4_cache/v100w-packs" 2>/dev/null || true
    q4_vols=(
        --volume "$q4_cache:/root/.cache/huggingface"
        --volume "$q4_jit_volume:/root/sglang-v100-jit"
    )
    if [[ -n "${MODELS_DIR:-}" && -d "${MODELS_DIR:-}" ]]; then
        q4_vols+=(--volume "$MODELS_DIR:/models:ro")
    fi
    q4_env=(
        --env "HF_HOME=/root/.cache/huggingface"
    )
    # If caller didn't explicitly set CUDA_VISIBLE_DEVICES, clear the image's default 0,1,2,3
    # so auto-detection sees the exact GPU set exposed to Docker (2x32, 4x16, 4x32, etc.).
    if [[ -v CUDA_VISIBLE_DEVICES ]]; then
        q4_env+=(--env "CUDA_VISIBLE_DEVICES")
    else
        q4_env+=(--env "CUDA_VISIBLE_DEVICES=")
    fi
    for q4_key in \
        HF_TOKEN HF_HUB_OFFLINE HF_ENDPOINT MODEL_PATH DRAFT_MODEL SERVED_MODEL_NAME \
        REASONING_PARSER TOOL_CALL_PARSER MULTIMODAL KV_CACHE_DTYPE \
        CONTEXT_LENGTH MAX_RUNNING_REQUESTS MAX_MAMBA_CACHE_SIZE MEM_FRACTION \
        CHUNKED_PREFILL_SIZE MAX_PREFILL_TOKENS TP_SIZE QWEN4_INTERCONNECT \
        SGLANG_SM70_FAST_PACK SGLANG_SM70_FAST_PACK_DIR DFLASH_BLOCK_SIZE \
        MTP_STEPS MTP_DRAFT_TOKENS HICACHE HICACHE_SIZE HICACHE_RATIO HICACHE_WRITE_POLICY \
        QSA_HOST_KV SGLANG_SM70_QSA_HOST_KV SGLANG_SM70_QSA_HOST_KV_MAX_TOKENS \
        SGLANG_SM70_QSA_GPU_CACHE_TOKENS SGLANG_SM70_DFLASH_GPU_CACHE_TOKENS SGLANG_SM70_QSA_HOST_KV_STAGE_PAGES \
        NCCL_P2P_LEVEL NCCL_P2P_DISABLE SGLANG_V100_VRAM_CAP_GIB SGLANG_SM70_JIT_HEADROOM_GB HOST
    do
        if [[ -v $q4_key ]]; then q4_env+=(--env "$q4_key"); fi
    done
    docker run -d --init --name "$q4_container" --label "$q4_label=true" \
        --restart no --stop-timeout 60 \
        --gpus all --network host --ipc host \
        --ulimit memlock=-1 --ulimit stack=67108864 \
        "${q4_vols[@]}" \
        --env "PORT=$q4_port" \
        --env "QWEN4_VARIANT=$q4_variant" \
        --env "QWEN4_PROFILE=$q4_profile" \
        --env "QWEN4_SPEC=$q4_spec" \
        "${q4_env[@]}" "$q4_image" \
        bash /opt/sglang/scripts/serve_qwen4_35b_a3b_v100.sh --port "$q4_port" "${q4_pass_args[@]}"
    echo "Starting Qwen4-35B-A3B on http://0.0.0.0:$q4_port/v1 (variant=$q4_variant, profile=$q4_profile, spec=$q4_spec, 1M ctx + HiCache + DFlash2 + reasoning/tools/vision + .v100w ON)."
    echo "Follow progress: bash $q4_script_path logs"
}

case "$q4_action" in
    start) start ;;
    logs) managed; exec docker logs --follow --tail 80 "$q4_container" ;;
    status)
        managed
        exec docker inspect --format '{{.Name}}: {{.State.Status}} {{if .State.Health}}({{.State.Health.Status}}){{end}}' "$q4_container"
        ;;
    stop) managed; exec docker stop -t 60 "$q4_container" ;;
    restart)
        managed
        docker update --restart=no "$q4_container" >/dev/null
        exec docker restart -t 60 "$q4_container"
        ;;
    recreate)
        if exists; then
            managed
            docker stop -t 60 "$q4_container"
            docker rm "$q4_container"
        fi
        start
        ;;
    pull) exec docker pull "$q4_image" ;;
    build)
        if [[ ! -f "$q4_repo_dir/docker/v100-qwen38-flash-next-v5.Dockerfile" ]]; then
            echo "Building requires the source checkout. Use pull/start with the standalone launcher." >&2
            exit 1
        fi
        q4_revision=$(git -C "$q4_repo_dir" rev-parse HEAD)
        if [[ -n $(git -C "$q4_repo_dir" status --porcelain) ]]; then q4_revision+=-dirty; fi
        exec docker build --network=host \
            --build-arg "SGLANG_SOURCE_REVISION=$q4_revision" \
            --file "$q4_repo_dir/docker/v100-qwen38-flash-next-v5.Dockerfile" \
            --tag "$q4_image" "$q4_repo_dir"
        ;;
esac
