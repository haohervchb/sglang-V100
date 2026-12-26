#!/usr/bin/env bash
# One-command Docker & host launcher for meta-models/Muse-Glimmer-1.5-30B on 4x Tesla V100.
# License: MITNC-1.0
set -euo pipefail

mg_script_path=$(readlink -f -- "${BASH_SOURCE[0]}")
mg_script_dir=$(dirname -- "$mg_script_path")
mg_repo_dir=$(cd -- "$mg_script_dir/.." && pwd)

mg_image=${MUSE_IMAGE:-geesegeesegeese/sglang-v100:v7}
mg_container=${MUSE_CONTAINER:-muse-glimmer-v100}
mg_cache=${HF_HOME:-$HOME/.cache/huggingface}
mg_jit_dir=${MUSE_JIT_DIR:-$HOME/.cache/sglang-v100-jit}
mg_build_dir=${MUSE_BUILD_DIR:-$HOME/.cache/sglang-v100-muse-build}
mg_port=${PORT:-8082}
mg_mode=${MUSE_MODE:-w8a16}
mg_spec=${MUSE_SPEC:-dflash}
mg_label=org.sglang.muse_glimmer.managed

usage() {
    cat <<USAGE
Usage:
  bash scripts/muse_glimmer.sh [start|logs|status|stop|restart|recreate|host] [options...] [-- extra sglang flags]

Actions:
  start     Start Docker in the background (default).
  logs      Follow startup and request logs.
  status    Show container and /health readiness.
  stop      Stop Docker, preserving downloaded weights and .v100w/JIT caches.
  restart   Restart the existing container.
  recreate  Replace the container with current settings; preserve caches.
  host      Serve directly on the host (requires prepared Python environment).

Options:
  --port PORT, -p PORT   HTTP API port (default: 8082)
  --spec dflash|none     Speculative decoding:
                           dflash (default): DFlash-2 (Muse-Glimmer-1.5-30B-assistant),
                             265-510 t/s C=1, 454 t/s C=4, 1.07M+ FP16 KV in HBM2.
                           none: target-only for high concurrency C=8..64,
                             89.9 t/s C=1, 629 t/s C=8, 1,136 t/s C=16, 2,189 t/s C=64, 2.04M FP16 KV.
  --mode w8a16|fp16      Weight precision:
                           w8a16 (default): lossless-class online W8A16 (.v100w warm load 3.6s + 1.1s draft)
                           fp16: exact FP16 weights (54.5 t/s C=1, 338.6 t/s C=8, 1,836.5 t/s C=64)

Defaults: port 8082, TP=4, 1M native context in pure HBM2, reasoning+ATEM tool parsers, multimodal vision ON.
Environment overrides: PORT, MUSE_MODE, MUSE_SPEC, MODEL_PATH, DRAFT_MODEL_PATH, HF_HOME, HF_TOKEN, HF_HUB_OFFLINE.
USAGE
}

mg_action="start"
if (( $# )); then
    case "$1" in
        start|logs|status|stop|restart|recreate|host|help|-h|--help)
            mg_action="$1"; shift ;;
    esac
fi

MG_EXTRA_ARGS=()
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        -p|--port) mg_port="$2"; shift 2 ;;
        --port=*) mg_port="${1#*=}"; shift ;;
        --mode) mg_mode="$2"; shift 2 ;;
        --mode=*) mg_mode="${1#*=}"; shift ;;
        --spec) mg_spec="$2"; shift 2 ;;
        --spec=*) mg_spec="${1#*=}"; shift ;;
        --) shift; MG_EXTRA_ARGS+=("$@"); break ;;
        *)
            if [[ "$1" =~ ^[0-9]+$ ]] && (( ${#MG_EXTRA_ARGS[@]} == 0 )); then
                mg_port="$1"; shift
            else
                MG_EXTRA_ARGS+=("$1"); shift
            fi
            ;;
    esac
done

case "$mg_action" in
    help|-h|--help) usage; exit 0 ;;
    host)
        PORT="$mg_port" MUSE_MODE="$mg_mode" MUSE_SPEC="$mg_spec" \
            exec bash "$mg_script_dir/serve_muse_glimmer_v100.sh" "${MG_EXTRA_ARGS[@]}"
        ;;
esac

command -v docker >/dev/null || { echo "Docker is required." >&2; exit 1; }
exists() { docker container inspect "$mg_container" >/dev/null 2>&1; }

start() {
    if exists; then
        docker start "$mg_container"
        return
    fi
    mkdir -p "$mg_cache" "$mg_jit_dir" "$mg_build_dir"
    mg_env=()
    for k in HF_TOKEN HF_HUB_OFFLINE MODEL_PATH DRAFT_MODEL_PATH SERVED_MODEL_NAME CONTEXT_LENGTH \
             MAX_RUNNING_REQUESTS SWA_FULL_TOKENS_RATIO CHUNKED_PREFILL_SIZE \
             MEM_FRACTION_STATIC ENABLE_MULTIMODAL CUDA_VISIBLE_DEVICES \
             SGLANG_DFLASH_MAX_BS SGLANG_DFLASH_TIERED SGLANG_SM70_FAST_PACK SGLANG_SM70_FAST_PACK_DIR \
             SGLANG_SM70_W8A16_DENSE SGLANG_SM70_W8A16_LM_HEAD SGLANG_SM70_NV2_P2P; do
        if [[ -v $k ]]; then mg_env+=(--env "$k"); fi
    done
    docker run -d --name "$mg_container" --label "$mg_label=true" \
        --restart no --stop-timeout 60 \
        --gpus all --ipc=host --shm-size=32g -p "${mg_port}:${mg_port}" \
        --entrypoint /bin/bash \
        -v "$mg_repo_dir:/sgl-workspace/sglang" \
        -v "$mg_cache:/root/.cache/huggingface" \
        -v "$mg_jit_dir:/root/sglang-v100-jit" \
        -v "$mg_build_dir:/tmp/muse-build" \
        -e PYTHONPATH=/sgl-workspace/sglang/python \
        -e PYTHON_BIN=/opt/venv/bin/python3 \
        -e SGLANG_SM70_MUSE_BUILD_DIR=/tmp/muse-build/muse \
        -e SGLANG_SM70_NV2_BUILD_DIR=/tmp/muse-build/nv2 \
        -e SGLANG_SM70_V100W_BUILD_DIR=/tmp/muse-build/v100w \
        -e "PORT=$mg_port" \
        -e "MUSE_MODE=$mg_mode" \
        -e "MUSE_SPEC=$mg_spec" \
        "${mg_env[@]}" "$mg_image" \
        /sgl-workspace/sglang/scripts/serve_muse_glimmer_v100.sh "${MG_EXTRA_ARGS[@]}"
    echo "Starting Muse-Glimmer-1.5-30B on http://0.0.0.0:${mg_port}/v1 (mode=${mg_mode}, spec=${mg_spec})."
    echo "Follow logs: bash $mg_script_path logs"
}

case "$mg_action" in
    start) start ;;
    logs) exec docker logs --follow --tail 80 "$mg_container" ;;
    status)
        docker ps -a --filter "name=^/${mg_container}$" --format {{.Names}}: {{.Status}}
        curl -sf "http://127.0.0.1:${mg_port}/health" >/dev/null 2>&1 && echo "Health: OK (http://127.0.0.1:${mg_port}/health)" || echo "Health: not ready"
        ;;
    stop) exec docker stop -t 60 "$mg_container" ;;
    restart) exec docker restart -t 60 "$mg_container" ;;
    recreate)
        docker rm -f "$mg_container" 2>/dev/null || true
        start
        ;;
esac
