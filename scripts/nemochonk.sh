#!/usr/bin/env bash
# Standalone 100% repo-free Docker launcher for mistralai/NemoChonk-Nano-95B-A7B-Preview
# on 4x NVIDIA V100-SXM2-32GB (NVLink NV2, TP4).
#
# Pull and run (zero repo checkout needed):
#   docker pull geesegeesegeese/sglang-v100:v8.1
#   docker run --rm --entrypoint cat geesegeesegeese/sglang-v100:v8.1 /usr/local/bin/nemochonk.sh > nemochonk.sh
#   bash nemochonk.sh --port 8082
#
# Defaults:
#   - Backend: cpp (pre-compiled zero-Python C++20/CUDA SM70 engine, 100% STACK:0 LOCAL:0, ~18s boot!)
#              Pass --backend sglang to use SGLang Python runtime with prebuilt SM70 kernels instead.
#   - Context: 1,048,576 (2.09M hot HBM2 KV + 100 GiB RAM KV offload + 90 GiB prefix cache + 1M CUDA Graphs)
#   - Spec:    Adaptive MTP-3 up to B=16 (<=4K ctx) / B=8 (>4K ctx)
#   - Vision:  Pixtral-30L TP4 FP16 + Tekken v15 reasoning & tool-call parsers ON
#   - Weights: Auto-downloads mistralai/NemoChonk-Nano-95B-A7B-Preview into $HF_HOME/hub if missing
# License: MITNC-1.0
set -euo pipefail

nc_script_path=$(readlink -f -- "${BASH_SOURCE[0]}")
nc_image=${NEMOCHONK_IMAGE:-geesegeesegeese/sglang-v100:v8.1}
nc_container=${NEMOCHONK_CONTAINER:-nemochonk-95b}
nc_hf_home=${HF_HOME:-$HOME/.cache/huggingface}
nc_jit_volume=${NEMOCHONK_JIT_VOLUME:-nemochonk-v100-jit}
nc_host=${HOST:-0.0.0.0}
nc_port=${PORT:-8082}
nc_backend=${NEMOCHONK_BACKEND:-cpp}
nc_model=${NEMOCHONK_MODEL:-mistralai/NemoChonk-Nano-95B-A7B-Preview}
nc_served_name=${NEMOCHONK_SERVED_NAME:-}
nc_spec=${NEMOCHONK_SPEC:-mtp}
nc_mtp_max_batch=${NEMOCHONK_MTP_MAX_BATCH:-16}
nc_max_kv=${NEMOCHONK_MAX_KV_TOKENS:-2097152}
nc_max_reqs=${NEMOCHONK_MAX_REQS:-128}
nc_max_total_reqs=${NEMOCHONK_MAX_TOTAL_REQS:-256}
nc_prefix_gib=${NEMOCHONK_PREFIX_CACHE_GIB:-90}
nc_offload_gib=${NEMOCHONK_KV_OFFLOAD_GIB:-100}
nc_vision_cache=${NEMOCHONK_VISION_CACHE:-64}
nc_prefill_chunk=${NEMOCHONK_PREFILL_CHUNK:-12288}
nc_gpus=${CUDA_VISIBLE_DEVICES:-all}
nc_models_dir=${MODELS_DIR:-}
nc_label=org.sglang.nemochonk.managed

usage() {
    cat <<'USAGE'
Usage:
  bash nemochonk.sh [PORT] [--port PORT | -p PORT] [options...]
  bash nemochonk.sh [start|logs|status|stop|restart|recreate|pull] [--port PORT | PORT] [options...]

Actions:
  start     Start Docker container in the background (default).
  logs      Follow container startup and request logs.
  status    Show container state and /health readiness.
  stop      Stop container while preserving downloaded weights and caches.
  restart   Restart existing container.
  recreate  Replace container with updated image/flags; preserve caches.
  pull      Pull the Docker image.

Common Flags:
  --port PORT, -p PORT, or positional PORT   HTTP API port (default: 8082)
  --host HOST                                Bind host (default: 0.0.0.0)
  --backend cpp|sglang                       cpp (default, standalone C++20/CUDA, fastest) | sglang (Python)
  --mtp-max-batch N                          Adaptive MTP-3 max batch for ctx<=4K (default: 16; cpp backend)
  --spec mtp|none                            Enable/disable built-in MTP-3 (default: mtp)
  --model PATH_OR_REPO                       HF repo ID or path inside /models or /root/.cache/huggingface

Environment overrides:
  HF_HOME, HF_TOKEN, HF_HUB_OFFLINE, MODELS_DIR, NEMOCHONK_IMAGE, NEMOCHONK_BACKEND,
  NEMOCHONK_PREFIX_CACHE_GIB (90), NEMOCHONK_KV_OFFLOAD_GIB (100), NEMOCHONK_MAX_KV_TOKENS (2097152)
USAGE
}

nc_action="start"
if (( $# )); then
    case "$1" in
        start|logs|status|stop|restart|recreate|pull|help|-h|--help)
            nc_action="$1"; shift ;;
    esac
fi

NC_EXTRA_ARGS=()
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        -p|--port) nc_port="$2"; shift 2 ;;
        --port=*) nc_port="${1#*=}"; shift ;;
        --host) nc_host="$2"; shift 2 ;;
        --host=*) nc_host="${1#*=}"; shift ;;
        --backend) nc_backend="$2"; shift 2 ;;
        --backend=*) nc_backend="${1#*=}"; shift ;;
        --spec) nc_spec="$2"; shift 2 ;;
        --spec=*) nc_spec="${1#*=}"; shift ;;
        --mtp-max-batch) nc_mtp_max_batch="$2"; shift 2 ;;
        --model|--model-path) nc_model="$2"; shift 2 ;;
        *)
            if [[ "$1" =~ ^[0-9]+$ ]] && (( ${#NC_EXTRA_ARGS[@]} == 0 )); then
                nc_port="$1"; shift
            else
                NC_EXTRA_ARGS+=("$1"); shift
            fi
            ;;
    esac
done

: "${nc_served_name:=${nc_model}}"

case "$nc_action" in
    help|-h|--help) usage; exit 0 ;;
esac

command -v docker >/dev/null || { echo "Docker is required." >&2; exit 1; }
exists() { docker container inspect "$nc_container" >/dev/null 2>&1; }

case "$nc_action" in
    pull)
        exec docker pull "$nc_image"
        ;;
    logs)
        exec docker logs -f "$nc_container"
        ;;
    stop)
        if exists; then docker stop "$nc_container"; else echo "Container $nc_container not found."; fi
        exit 0
        ;;
    restart)
        docker restart "$nc_container"
        exit 0
        ;;
    status)
        if ! exists; then
            echo "Container $nc_container: NOT CREATED"
            exit 1
        fi
        state=$(docker inspect -f '{{.State.Status}}' "$nc_container")
        echo "Container $nc_container: $state"
        if [[ "$state" == "running" ]]; then
            if curl -fsS "http://127.0.0.1:${nc_port}/health" >/dev/null 2>&1; then
                echo "Health: READY (http://127.0.0.1:${nc_port}/v1)"
                curl -fsS "http://127.0.0.1:${nc_port}/health" || true
                echo ""
            else
                echo "Health: STARTING (check: bash $nc_script_path logs)"
            fi
        fi
        exit 0
        ;;
    start|recreate)
        if [[ "$nc_action" == "recreate" ]] && exists; then
            docker rm -f "$nc_container" >/dev/null
        elif exists; then
            state=$(docker inspect -f '{{.State.Status}}' "$nc_container")
            if [[ "$state" == "running" ]]; then
                echo "Container $nc_container is already running on port $nc_port."
                exit 0
            fi
            docker start "$nc_container"
            exit 0
        fi

        mkdir -p "$nc_hf_home"
        if ! docker image inspect "$nc_image" >/dev/null 2>&1; then
            echo "Pulling Docker image $nc_image ..."
            docker pull "$nc_image"
        fi

        gpu_flag=(--gpus all)
        if [[ "$nc_gpus" != "all" ]]; then
            gpu_flag=(--gpus "\"device=${nc_gpus}\"")
        fi

        extra_flags=()
        if [[ -n "$nc_models_dir" ]]; then
            extra_flags+=(-v "${nc_models_dir}:/models:ro")
        fi
        if [[ -n "${HF_TOKEN:-}" ]]; then
            extra_flags+=(-e "HF_TOKEN=${HF_TOKEN}")
        fi
        if [[ -n "${HF_HUB_OFFLINE:-}" ]]; then
            extra_flags+=(-e "HF_HUB_OFFLINE=${HF_HUB_OFFLINE}")
        fi

        if [[ "$nc_backend" == "cpp" ]]; then
            spec_flag=()
            if [[ "$nc_spec" == "none" ]]; then
                spec_flag+=(--disable-mtp)
            fi
            docker run -d \
                --name "$nc_container" \
                --label "${nc_label}=1" \
                --restart unless-stopped \
                "${gpu_flag[@]}" \
                --ipc=host \
                --network=host \
                -v "${nc_hf_home}:/root/.cache/huggingface" \
                "${extra_flags[@]}" \
                --entrypoint bash \
                "$nc_image" \
                -lc '
                    set -euo pipefail
                    MODEL_ARG="$1"; shift
                    resolve_snap() {
                        if [[ -f "$MODEL_ARG/tekken.json" ]]; then echo "$MODEL_ARG"; return 0; fi
                        if [[ -f "/models/tekken.json" ]]; then echo "/models"; return 0; fi
                        local slug="${MODEL_ARG//\//--}"
                        local root="/root/.cache/huggingface/hub/models--${slug}/snapshots"
                        if [[ -d "$root" ]]; then
                            for d in $(ls -1dt "$root"/* 2>/dev/null || true); do
                                [[ -f "$d/tekken.json" ]] && { echo "$d"; return 0; }
                            done
                        fi
                        echo ""
                    }
                    SNAP="$(resolve_snap)"
                    if [[ -z "$SNAP" ]]; then
                        if [[ "${HF_HUB_OFFLINE:-0}" == "1" ]]; then
                            echo "ERROR: HF_HUB_OFFLINE=1 and NemoChonk weights not found in /root/.cache/huggingface." >&2
                            exit 1
                        fi
                        echo "[Download] Fetching $MODEL_ARG into /root/.cache/huggingface ..."
                        /opt/venv/bin/python -c "from huggingface_hub import snapshot_download; import sys; snapshot_download(sys.argv[1])" "$MODEL_ARG"
                        SNAP="$(resolve_snap)"
                    fi
                    exec /opt/nemochonk/nemochonk_server --model "$SNAP" "$@"
                ' _ "$nc_model" \
                --served-model-name "$nc_served_name" \
                --host "$nc_host" \
                --port "$nc_port" \
                --max-kv-tokens "$nc_max_kv" \
                --max-reqs "$nc_max_reqs" \
                --max-total-reqs "$nc_max_total_reqs" \
                --prefix-cache-gib "$nc_prefix_gib" \
                --kv-offload-gib "$nc_offload_gib" \
                --vision-cache-images "$nc_vision_cache" \
                --prefill-chunk "$nc_prefill_chunk" \
                --mtp-max-batch "$nc_mtp_max_batch" \
                "${spec_flag[@]}" \
                "${NC_EXTRA_ARGS[@]}"
        elif [[ "$nc_backend" == "sglang" ]]; then
            sgl_model="$nc_model"
            if [[ ! -d "$sgl_model" && "$sgl_model" == */* ]]; then
                _slug="${sgl_model//\//--}"
                _snap_host=$(ls -1dt "${nc_hf_home}/hub/models--${_slug}/snapshots"/* 2>/dev/null | head -n1 || true)
                if [[ -n "$_snap_host" && -f "$_snap_host/tekken.json" ]]; then
                    sgl_model="/root/.cache/huggingface${_snap_host#${nc_hf_home}}"
                fi
            fi
            sgl_spec=()
            if [[ "$nc_spec" == "mtp" ]]; then
                sgl_spec+=(--speculative-algorithm EAGLE --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4)
            fi
            docker run -d \
                --name "$nc_container" \
                --label "${nc_label}=1" \
                --restart unless-stopped \
                "${gpu_flag[@]}" \
                --ipc=host \
                --network=host \
                -v "${nc_hf_home}:/root/.cache/huggingface" \
                -v "${nc_jit_volume}:/root/sglang-v100-jit" \
                "${extra_flags[@]}" \
                -e "PYTHONPATH=/opt/extra-py:/opt/sglang/python" \
                -e "SGLANG_SM70_QSA_HOST_KV=1" \
                -e "SGLANG_SM70_QSA_HOST_KV_MAX_TOKENS=1064960" \
                -e "SGLANG_SM70_QSA_GPU_CACHE_TOKENS=131072" \
                -e "SGLANG_SM70_QSA_DENSE_PREFILL_MAX_TOKENS=12288" \
                -e "SGLANG_SM70_SPEC_MAX_BS=1" \
                -e "SGLANG_SM70_SPEC_MIN_ACC=1.45" \
                -e "SGLANG_SM70_NV2_P2P=1" \
                -e "SGLANG_SM70_W8A16_DENSE=1" \
                -e "SGLANG_SM70_DRAFT_W8A16_LM_HEAD=1" \
                -e "SGLANG_SM70_MTP_LOCAL_TOP1=1" \
                -e "SGLANG_SM70_DENSE_GEMV=1" \
                -e "SGLANG_SM70_FAST_PACK=0" \
                -e "SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1" \
                -e "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0" \
                -e "SGLANG_SM70_FORCE_FP16=1" \
                -e "FLASHINFER_DISABLE_VERSION_CHECK=1" \
                -e "PYTORCH_ALLOC_CONF=expandable_segments:True" \
                "$nc_image" \
                /opt/venv/bin/python -m sglang.launch_server \
                    --model-path "$sgl_model" \
                    --served-model-name "$nc_served_name" \
                    --host "$nc_host" \
                    --port "$nc_port" \
                    --tp-size 4 \
                    --dtype float16 \
                    --attention-backend triton \
                    --kv-cache-dtype fp8_e5m2 \
                    --page-size 64 \
                    --mamba-scheduler-strategy extra_buffer \
                    --context-length 1048576 \
                    --mem-fraction-static 0.78 \
                    --max-running-requests 64 \
                    --max-mamba-cache-size 200 \
                    --chunked-prefill-size 12288 \
                    --reasoning-parser mistral \
                    --tool-call-parser mistral \
                    --disable-piecewise-cuda-graph \
                    --cuda-graph-bs 1 2 4 8 16 24 32 \
                    "${sgl_spec[@]}" \
                    "${NC_EXTRA_ARGS[@]}"
        else
            echo "Unsupported --backend '$nc_backend' (expected cpp or sglang)" >&2
            exit 2
        fi

        echo "Started $nc_container (backend=${nc_backend}, image=${nc_image}) on http://${nc_host}:${nc_port}/v1"
        echo "Follow startup: bash $nc_script_path logs"
        echo "Check health  : bash $nc_script_path status"
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac
