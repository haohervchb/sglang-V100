#!/usr/bin/env bash
# Standalone Docker & host launcher for thinkingmachines/Inkling-2-Mini on Tesla V100.
# Supports all 7 V100 hardware topologies:
#   NVLink: nvlink-4x32 | nvlink-2x32 | 1x32 | nvlink-4x16 | nvlink-2x16
#   PCIe:   pcie-2x32   | pcie-2x16
set -euo pipefail

ink_script_path=$(readlink -f -- "${BASH_SOURCE[0]}")
ink_script_dir=$(dirname -- "$ink_script_path")
ink_repo_dir=$(cd -- "$ink_script_dir/.." && pwd)
ink_action=${1:-start}
if (( $# )); then shift; fi
ink_image=${INKLING2_IMAGE:-geesegeesegeese/sglang-v100:v5.7}
ink_container=${INKLING2_CONTAINER:-inkling2}
ink_cache=${HF_HOME:-$HOME/.cache/huggingface}
ink_jit_volume=${INKLING2_JIT_VOLUME:-inkling2-v100-jit}
ink_port=${PORT:-8082}
ink_profile=${INKLING2_PROFILE:-nvlink-4x32}
ink_spec=${INKLING2_SPEC:-dspark}
ink_label=org.sglang.inkling2.managed

usage() {
    cat <<'USAGE'
Usage: bash inkling2.sh [start|logs|status|stop|restart|recreate|pull|build|host]

  start     Start Docker in the background (default).
  logs      Follow startup and request logs.
  status    Show container and readiness status.
  stop      Stop Docker, preserving its container and caches.
  restart   Restart the existing container.
  recreate  Replace the container with the selected image/settings; preserve caches.
  pull      Download the selected release image.
  build     Build the Docker image (requires the source checkout).
  host      Serve in this terminal (requires a prepared source checkout).

Profiles (set INKLING2_PROFILE):
  nvlink-4x32 (default) | nvlink-2x32 | 1x32 | nvlink-4x16 | nvlink-2x16
  pcie-2x32             | pcie-2x16

Speculative decoding (set INKLING2_SPEC):
  dspark (default, bundled mtp.safetensors) | none

Defaults: port 8082, model thinkingmachines/Inkling-2-Mini, .v100w instant warm
startup (~71-80s to /health=200 after first pack build; weights load in ~2.3-2.5s).
Set PORT, HF_HOME, INKLING2_PROFILE, INKLING2_SPEC, CUDA_VISIBLE_DEVICES,
SGLANG_SM70_FAST_PACK, INKLING2_CONTAINER, or INKLING2_IMAGE when needed.
Extra arguments after start/recreate/host are passed to serve_inkling2_mini_v100.sh.
USAGE
}

case "$ink_action" in
    help|-h|--help) usage; exit 0 ;;
    host)
        if [[ ! -r "$ink_script_dir/serve_inkling2_mini_v100.sh" ]]; then
            echo "Host serving needs the prepared source checkout. Start Docker with: bash $ink_script_path" >&2
            exit 1
        fi
        exec bash "$ink_script_dir/serve_inkling2_mini_v100.sh" "$@"
        ;;
    start|logs|status|stop|restart|recreate|pull|build) ;;
    *) usage >&2; exit 2 ;;
esac

command -v docker >/dev/null || { echo "Docker is required for this command." >&2; exit 1; }
docker info >/dev/null 2>&1 || {
    echo "Cannot talk to the Docker daemon. Ensure Docker is running and your user is in the 'docker' group (or run with sudo)." >&2
    exit 1
}

if [[ $ink_action == start || $ink_action == recreate ]]; then
    if [[ ! $ink_port =~ ^[0-9]{1,5}$ ]] || (( 10#$ink_port < 1 || 10#$ink_port > 65535 )); then
        echo "PORT must be between 1 and 65535." >&2
        exit 2
    fi
fi

exists() { docker container inspect "$ink_container" >/dev/null 2>&1; }
managed() {
    if ! exists; then
        echo "Container $ink_container does not exist yet. Start it with: bash $ink_script_path" >&2
        exit 1
    fi
    [[ $(docker inspect --format "{{index .Config.Labels \"$ink_label\"}}" "$ink_container") == true ]] || {
        echo "Container $ink_container was not created by this launcher; leaving it alone." >&2
        exit 1
    }
}

start() {
    if exists; then
        managed
        echo "Using existing container $ink_container. Use recreate to apply a new image or profile."
        docker update --restart=no "$ink_container" >/dev/null
        docker start "$ink_container"
        return
    fi
    if (true <>"/dev/tcp/127.0.0.1/$ink_port") 2>/dev/null; then
        echo "Port $ink_port is in use. Stop the current server before starting Docker." >&2
        exit 1
    fi
    mkdir -p "$ink_cache"
    ink_env=()
    for ink_key in \
        HF_TOKEN HF_HUB_OFFLINE SGLANG_SM70_FAST_PACK SGLANG_SM70_FAST_PACK_DIR \
        SGLANG_SM70_INKLING2_W8A16 SGLANG_SM70_INKLING2_FP16_BLOCKS \
        SGLANG_V100_VRAM_CAP_GIB KV_CACHE_DTYPE CONTEXT_LENGTH MAX_TOTAL_TOKENS \
        MAX_RUNNING_REQUESTS CHUNKED_PREFILL_SIZE CUDA_VISIBLE_DEVICES \
        NCCL_P2P_LEVEL NCCL_P2P_DISABLE HOST MODEL_PATH
    do
        if [[ -v $ink_key ]]; then ink_env+=(--env "$ink_key"); fi
    done
    docker run -d --name "$ink_container" --label "$ink_label=true" \
        --restart no --stop-timeout 60 \
        --gpus all --network host --ipc host \
        --ulimit memlock=-1 --ulimit stack=67108864 \
        --volume "$ink_cache:/root/.cache/huggingface" \
        --volume "$ink_jit_volume:/root/sglang-v100-jit" \
        --env "PORT=$ink_port" \
        --env "INKLING2_PROFILE=$ink_profile" \
        --env "INKLING2_SPEC=$ink_spec" \
        "${ink_env[@]}" "$ink_image" \
        bash /opt/sglang/scripts/serve_inkling2_mini_v100.sh "$@"
    echo "Starting on http://0.0.0.0:$ink_port/v1 (model: thinkingmachines/Inkling-2-Mini, profile: $ink_profile, spec: $ink_spec)."
    echo "Follow progress: bash $ink_script_path logs"
}

case "$ink_action" in
    start) start "$@" ;;
    logs) managed; exec docker logs --follow --tail 80 "$ink_container" ;;
    status)
        managed
        exec docker inspect --format '{{.Name}}: {{.State.Status}} {{if .State.Health}}({{.State.Health.Status}}){{end}}' "$ink_container"
        ;;
    stop) managed; exec docker stop -t 60 "$ink_container" ;;
    restart)
        managed
        docker update --restart=no "$ink_container" >/dev/null
        exec docker restart -t 60 "$ink_container"
        ;;
    recreate)
        if exists; then
            managed
            docker stop -t 60 "$ink_container"
            docker rm "$ink_container"
        fi
        start "$@"
        ;;
    pull) exec docker pull "$ink_image" ;;
    build)
        if [[ ! -f "$ink_repo_dir/docker/v100-qwen38-flash-next-v5.Dockerfile" ]]; then
            echo "Building requires the source checkout. Use pull/start with the standalone launcher." >&2
            exit 1
        fi
        ink_revision=$(git -C "$ink_repo_dir" rev-parse HEAD)
        if [[ -n $(git -C "$ink_repo_dir" status --porcelain) ]]; then ink_revision+=-dirty; fi
        exec docker build --network=host \
            --build-arg "SGLANG_SOURCE_REVISION=$ink_revision" \
            --file "$ink_repo_dir/docker/v100-qwen38-flash-next-v5.Dockerfile" \
            --tag "$ink_image" "$ink_repo_dir"
        ;;
esac
