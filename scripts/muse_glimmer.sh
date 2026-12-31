#!/usr/bin/env bash
# One-command repo-free Docker & host launcher for meta-models/Muse-Glimmer-1.5-30B on 4x Tesla V100.
#
# Pull-and-play (no repo clone needed):
#   docker pull geesegeesegeese/sglang-v100:v8.1
#   docker run --rm --entrypoint cat geesegeesegeese/sglang-v100:v8.1 /usr/local/bin/muse_glimmer.sh > muse_glimmer.sh
#   bash muse_glimmer.sh --port 8082
#
# License: MITNC-1.0
set -euo pipefail

mg_script_path=$(readlink -f -- "${BASH_SOURCE[0]}")
mg_script_dir=$(dirname -- "$mg_script_path")

mg_image=${MUSE_IMAGE:-geesegeesegeese/sglang-v100:v8.1}
mg_container=${MUSE_CONTAINER:-muse-glimmer-v100}
mg_port=${PORT:-8082}
mg_cache=${HF_HOME:-$HOME/.cache/huggingface}
mg_jit_dir=${MUSE_JIT_DIR:-$HOME/.cache/sglang-v100-jit}
mg_mode=${MUSE_MODE:-w8a16}
mg_spec=${MUSE_SPEC:-dflash}
mg_dev_repo=${MUSE_DEV_REPO:-}
mg_label=org.sglang.muse_glimmer.managed

usage() {
    cat <<USAGE
Usage:
  bash muse_glimmer.sh [start|logs|status|stop|restart|recreate|host] [options...] [-- extra sglang flags]

Actions:
  start     Start Docker in the background (default; no repo checkout needed).
  logs      Follow startup and request logs.
  status    Show container and /health readiness.
  stop      Stop Docker, preserving downloaded weights and .v100w/JIT caches.
  restart   Restart the existing container.
  recreate  Replace the container with current settings; preserve caches.
  host      Serve directly on the host (requires prepared Python environment & repo).

Options:
  --port PORT, -p PORT   HTTP API port (default: 8082)
  --spec dflash|none     Speculative decoding:
                           dflash (default): 4-tier DFlash-2 (Muse-Glimmer-1.5-30B-assistant),
                             171-687 t/s C=1 (157-424 t/s t=1.0), 1,635-2,009 t/s C=16,
                             2,060 t/s C=32, 2,890 t/s C=64, 1.07M+ FP16 KV in HBM2.
                           none: target-only max-KV mode (2.04M FP16 KV in HBM2),
                             89.9 t/s C=1, 629 t/s C=8, 1,136 t/s C=16, 2,189 t/s C=64.
  --mode w8a16|fp16      Weight precision:
                           w8a16 (default): online W8A16 (.v100w warm load 3.6s + 1.1s draft)
                           fp16: exact FP16 weights (54.5 t/s C=1, 338.6 t/s C=8, 1,836.5 t/s C=64)

Defaults: image=${mg_image}, port 8082, TP=4, 1M native context in pure HBM2,
          reasoning + ATEM tool parsers, multimodal vision ON.
Environment overrides: MUSE_IMAGE, MUSE_CONTAINER, PORT, MUSE_MODE, MUSE_SPEC, MODEL_PATH,
                       DRAFT_MODEL_PATH, HF_HOME, HF_TOKEN, HF_HUB_OFFLINE, MUSE_DEV_REPO.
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
    mkdir -p "$mg_cache/hub" "$mg_cache/v100w-packs" "$mg_jit_dir"
    mg_env=(-e HF_HOME=/root/.cache/huggingface)
    for k in HF_TOKEN HF_HUB_OFFLINE MODEL_PATH DRAFT_MODEL_PATH SERVED_MODEL_NAME CONTEXT_LENGTH \
             MAX_RUNNING_REQUESTS SWA_FULL_TOKENS_RATIO CHUNKED_PREFILL_SIZE \
             MEM_FRACTION_STATIC ENABLE_MULTIMODAL CUDA_VISIBLE_DEVICES \
             SGLANG_DFLASH_MAX_BS SGLANG_DFLASH_TIERED SGLANG_DFLASH_ADAPTIVE_C1 \
             SGLANG_DFLASH_BYPASS_STOCHASTIC_BS SGLANG_SM70_FAST_PACK SGLANG_SM70_FAST_PACK_DIR \
             SGLANG_SM70_W8A16_DENSE SGLANG_SM70_W8A16_LM_HEAD SGLANG_SM70_NV2_P2P; do
        if [[ -v $k ]]; then mg_env+=(--env "$k"); fi
    done

    mg_mounts=(
        -v "$mg_cache:/root/.cache/huggingface"
        -v "$mg_jit_dir:/root/sglang-v100-jit"
    )
    mg_inner_script="/opt/sglang/scripts/serve_muse_glimmer_v100.sh"
    if [[ -n "$mg_dev_repo" ]]; then
        mg_mounts+=(-v "$mg_dev_repo:/sgl-workspace/sglang")
        mg_env+=(-e PYTHONPATH=/sgl-workspace/sglang/python)
        mg_inner_script="/sgl-workspace/sglang/scripts/serve_muse_glimmer_v100.sh"
    fi

    docker run -d --name "$mg_container" --label "$mg_label=true" \
        --restart no --stop-timeout 60 \
        --gpus all --ipc=host --shm-size=32g -p "${mg_port}:${mg_port}" \
        --entrypoint /bin/bash \
        "${mg_mounts[@]}" \
        -e PYTHON_BIN=/opt/venv/bin/python3 \
        -e "PORT=$mg_port" \
        -e "MUSE_MODE=$mg_mode" \
        -e "MUSE_SPEC=$mg_spec" \
        "${mg_env[@]}" "$mg_image" \
        "$mg_inner_script" "${MG_EXTRA_ARGS[@]}"
    echo "Starting Muse-Glimmer-1.5-30B (${mg_image}) on http://0.0.0.0:${mg_port}/v1 (mode=${mg_mode}, spec=${mg_spec})."
    echo "Follow logs: bash $mg_script_path logs"
}

case "$mg_action" in
    start) start ;;
    logs) exec docker logs --follow --tail 80 "$mg_container" ;;
    status)
        docker ps -a --filter "name=^/${mg_container}$" --format "{{.Names}}: {{.Status}}"
        curl -sf "http://127.0.0.1:${mg_port}/health" >/dev/null 2>&1 && echo "Health: OK (http://127.0.0.1:${mg_port}/health)" || echo "Health: not ready"
        ;;
    stop) exec docker stop -t 60 "$mg_container" ;;
    restart) exec docker restart -t 60 "$mg_container" ;;
    recreate)
        docker rm -f "$mg_container" 2>/dev/null || true
        start
        ;;
esac
