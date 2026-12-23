#!/usr/bin/env bash
# Production Docker & host launcher for mistralai/NemoChonk-Nano-95B-A7B-Preview
# on 4x Tesla V100-SXM2-32GB (NVLink NV2, TP4, native MXFP4 + W8A16 + built-in MTP-3).
set -euo pipefail

nc_script_path=$(readlink -f -- "${BASH_SOURCE[0]}")
nc_script_dir=$(dirname -- "$nc_script_path")
nc_repo_dir=$(cd -- "$nc_script_dir/.." && pwd)
nc_action=start
if (( $# )); then
    case "$1" in
        start|logs|status|stop|restart|recreate|host|help|-h|--help)
            nc_action="$1"; shift ;;
    esac
fi

nc_image=${NEMOCHONK_IMAGE:-geesegeesegeese/sglang-v100:v7}
nc_container=${NEMOCHONK_CONTAINER:-nemochonk-95b}
nc_hf_home=${HF_HOME:-$HOME/.cache/huggingface}
nc_jit_dir=${NEMOCHONK_JIT_DIR:-$HOME/v100-jit-cache}
nc_extra_py=${NEMOCHONK_EXTRA_PY:-$HOME/v100-extra-py}
nc_host=${HOST:-0.0.0.0}
nc_port=${PORT:-8082}
nc_model=${NEMOCHONK_MODEL:-mistralai/NemoChonk-Nano-95B-A7B-Preview}
nc_served_name=${NEMOCHONK_SERVED_NAME:-mistralai/NemoChonk-Nano-95B-A7B-Preview}
nc_spec=${NEMOCHONK_SPEC:-mtp}
nc_ctx=${NEMOCHONK_CONTEXT_LENGTH:-1048576}
nc_mem_frac=${NEMOCHONK_MEM_FRACTION:-0.78}
nc_cg_bs=${NEMOCHONK_CUDA_GRAPH_BS:-"1 2 4 8 16 24 32"}
nc_max_reqs=${NEMOCHONK_MAX_RUNNING_REQUESTS:-64}
nc_max_mamba=${NEMOCHONK_MAX_MAMBA_CACHE_SIZE:-200}
nc_chunk_prefill=${NEMOCHONK_CHUNKED_PREFILL_SIZE:-12288}
nc_dense_prefill=${NEMOCHONK_DENSE_PREFILL_MAX_TOKENS:-12288}
nc_host_kv=${NEMOCHONK_HOST_KV:-1}
nc_host_kv_max_tok=${NEMOCHONK_HOST_KV_MAX_TOKENS:-1064960}
nc_gpu_cache_tok=${NEMOCHONK_GPU_CACHE_TOKENS:-131072}
nc_spec_max_bs=${NEMOCHONK_SPEC_MAX_BS:-1}
nc_spec_min_acc=${NEMOCHONK_SPEC_MIN_ACC:-1.45}
nc_w8a16=${NEMOCHONK_W8A16_DENSE:-1}
nc_draft_w8_head=${NEMOCHONK_DRAFT_W8A16_LM_HEAD:-$nc_w8a16}
nc_nv2=${NEMOCHONK_NV2_P2P:-1}
nc_fast_pack=${SGLANG_SM70_FAST_PACK:-0}
nc_offline_env=${HF_HUB_OFFLINE:-auto}
nc_gpus=${CUDA_VISIBLE_DEVICES:-all}
nc_label=org.sglang.nemochonk.managed

NC_EXTRA_ARGS=()
while (( $# )); do
    case "$1" in
        -p|--port) nc_port="$2"; shift 2 ;;
        --port=*) nc_port="${1#*=}"; shift ;;
        --host) nc_host="$2"; shift 2 ;;
        --host=*) nc_host="${1#*=}"; shift ;;
        --spec) nc_spec="$2"; shift 2 ;;
        --spec=*) nc_spec="${1#*=}"; shift ;;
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

usage() {
    cat <<'USAGE'
Usage: bash scripts/nemochonk_95b.sh [start|logs|status|stop|restart|recreate|host] [extra sglang args...]

  start     Start Docker container in background (default).
  logs      Follow container logs.
  status    Show container state and /health readiness.
  stop      Stop container while preserving JIT caches.
  restart   Restart existing container.
  recreate  Replace container with updated environment/args; preserve caches.
  host      Run directly in current Python environment (no Docker).

Environment overrides:
  PORT                         HTTP port (default: 8082; --port / positional port also accepted)
  HOST                         Bind host (default: 0.0.0.0)
  NEMOCHONK_MODEL              HF repo ID or local snapshot path
  NEMOCHONK_SERVED_NAME        OpenAI model name (default: mistralai/NemoChonk-Nano-95B-A7B-Preview)
  NEMOCHONK_SPEC               mtp (default, built-in MTP-3) | none
  NEMOCHONK_CONTEXT_LENGTH     Max context length (default: 1048576 via Host-RAM KV offload)
  NEMOCHONK_HOST_KV            1 (default, pinned Host-RAM KV + 128K GPU HBM2 hot cache) | 0 (GPU KV)
  NEMOCHONK_SPEC_MAX_BS        Max batch size for MTP-3 before zero-overhead MTP-0 (default: 1)
  NEMOCHONK_SPEC_MIN_ACC       Min C=1 EMA acceptance before auto-MTP-0 fallback (default: 1.45)
  NEMOCHONK_CHUNKED_PREFILL_SIZE Chunked prefill token size (default: 12288)
  NEMOCHONK_MEM_FRACTION       Static GPU memory fraction (default: 0.78)
  NEMOCHONK_CUDA_GRAPH_BS      Space-separated CUDA graph batch sizes (default: "1 2 4 8 16 24 32")
  NEMOCHONK_MAX_RUNNING_REQUESTS Max concurrent requests (default: 64)
  NEMOCHONK_W8A16_DENSE        1 (default, fast SM70 W8A16 dense) | 0 (FP16 dense)
  NEMOCHONK_NV2_P2P            1 (default, fused NVLink NV2 collectives) | 0
  NEMOCHONK_JIT_DIR            Host persistent JIT cache dir (default: ~/v100-jit-cache)
  NEMOCHONK_EXTRA_PY           Host mistral-common>=2.0.0rc1 overlay dir (default: ~/v100-extra-py)
  SGLANG_SM70_FAST_PACK        0 (default, disk-safe) | 1 (creates ~60GB .v100w cache)
USAGE
}

resolve_model_path() {
    local m="$1"
    local base_hf="$2"
    local container_hf="$3"
    if [[ -d "$m" ]]; then
        echo "$m"
        return
    fi
    if [[ "$m" == "mistralai/NemoChonk-Nano-95B-A7B-Preview" ]]; then
        local snap_host
        snap_host=$(ls -1dt "$base_hf"/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/* 2>/dev/null | head -n1 || true)
        if [[ -n "$snap_host" && -d "$snap_host" ]]; then
            local rel="${snap_host#$base_hf}"
            echo "${container_hf}${rel}"
            return
        fi
    fi
    echo "$m"
}

build_sglang_args() {
    local resolved_model="$1"
    SGLANG_ARGS=(
        --model-path "$resolved_model"
        --served-model-name "$nc_served_name"
        --host "$nc_host"
        --port "$nc_port"
        --tp-size 4
        --dtype float16
        --attention-backend triton
        --kv-cache-dtype fp8_e5m2
        --page-size 64
        --mamba-scheduler-strategy extra_buffer
        --context-length "$nc_ctx"
        --mem-fraction-static "$nc_mem_frac"
        --max-running-requests "$nc_max_reqs"
        --max-mamba-cache-size "$nc_max_mamba"
        --chunked-prefill-size "$nc_chunk_prefill"
        --reasoning-parser mistral
        --tool-call-parser mistral
        --disable-piecewise-cuda-graph
        --cuda-graph-bs
    )
    read -r -a _bs_arr <<< "$nc_cg_bs"
    SGLANG_ARGS+=("${_bs_arr[@]}")
    if [[ "$nc_spec" == "mtp" ]]; then
        SGLANG_ARGS+=(
            --speculative-algorithm EAGLE
            --speculative-num-steps 3
            --speculative-eagle-topk 1
            --speculative-num-draft-tokens 4
        )
    elif [[ "$nc_spec" != "none" ]]; then
        echo "Unsupported NEMOCHONK_SPEC='$nc_spec' (expected 'mtp' or 'none')" >&2
        exit 2
    fi
}

case "$nc_action" in
    help|-h|--help) usage; exit 0 ;;
    host)
        mkdir -p "$nc_jit_dir"/{sm70_nv2_p2p,sm70_nemochonk_ops,sm70_mxfp4_moe,sm70_gdn_decode,sm70_longctx_decode,sm70_qsa_host_kv,sm70_w8a16_dense,triton,inductor}
        export PYTHONPATH="${nc_extra_py}:${nc_repo_dir}/python${PYTHONPATH:+:$PYTHONPATH}"
        export SGLANG_JIT_CACHE_DIR="$nc_jit_dir"
        export SGLANG_SM70_NV2_BUILD_DIR="$nc_jit_dir/sm70_nv2_p2p"
        export SGLANG_SM70_NEMOCHONK_BUILD_DIR="$nc_jit_dir/sm70_nemochonk_ops"
        export SGLANG_SM70_MXFP4_MOE_BUILD_DIR="$nc_jit_dir/sm70_mxfp4_moe"
        export SGLANG_SM70_GDN_BUILD_DIR="$nc_jit_dir/sm70_gdn_decode"
        export SGLANG_V100_DECODE_CUDA_BUILD_DIR="$nc_jit_dir/sm70_longctx_decode"
        export SGLANG_SM70_QSA_HOST_KV_BUILD_DIR="$nc_jit_dir/sm70_qsa_host_kv"
        export SGLANG_SM70_W8A16_BUILD_DIR="$nc_jit_dir/sm70_w8a16_dense"
        export SGLANG_SM70_QSA_HOST_KV="$nc_host_kv"
        export SGLANG_SM70_QSA_HOST_KV_MAX_TOKENS="$nc_host_kv_max_tok"
        export SGLANG_SM70_QSA_GPU_CACHE_TOKENS="$nc_gpu_cache_tok"
        export SGLANG_SM70_QSA_DENSE_PREFILL_MAX_TOKENS="$nc_dense_prefill"
        export SGLANG_SM70_SPEC_MAX_BS="$nc_spec_max_bs"
        export SGLANG_SM70_SPEC_MIN_ACC="$nc_spec_min_acc"
        export TRITON_CACHE_DIR="$nc_jit_dir/triton"
        export TORCHINDUCTOR_CACHE_DIR="$nc_jit_dir/inductor"
        export SGLANG_SM70_NV2_P2P="$nc_nv2"
        export SGLANG_SM70_W8A16_DENSE="$nc_w8a16"
        export SGLANG_SM70_DRAFT_W8A16_LM_HEAD="$nc_draft_w8_head"
        export SGLANG_SM70_MTP_LOCAL_TOP1=1
        export SGLANG_SM70_DENSE_GEMV=1
        export NCCL_P2P_LEVEL=NVL
        export SGLANG_SM70_FAST_PACK="$nc_fast_pack"
        export FLASHINFER_DISABLE_VERSION_CHECK=1
        export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
        export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0
        export SGLANG_SM70_FORCE_FP16=1
        resolved=$(resolve_model_path "$nc_model" "$nc_hf_home" "$nc_hf_home")
        if [[ "$nc_offline_env" == "auto" ]]; then
            [[ -d "$resolved" ]] && nc_offline=1 || nc_offline=0
        else
            nc_offline="$nc_offline_env"
        fi
        export HF_HUB_OFFLINE="$nc_offline"
        build_sglang_args "$resolved"
        exec python3 -m sglang.launch_server "${SGLANG_ARGS[@]}" "${NC_EXTRA_ARGS[@]}"
        ;;
    start|logs|status|stop|restart|recreate) ;;
    *) usage >&2; exit 2 ;;
esac

command -v docker >/dev/null || { echo "Docker is required." >&2; exit 1; }
exists() { docker container inspect "$nc_container" >/dev/null 2>&1; }

case "$nc_action" in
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
        mkdir -p "$nc_hf_home" "$nc_jit_dir"/{sm70_nv2_p2p,sm70_nemochonk_ops,sm70_mxfp4_moe,sm70_gdn_decode,sm70_longctx_decode,sm70_qsa_host_kv,sm70_w8a16_dense,flashinfer,tvm-ffi,triton,inductor}
        if ! docker image inspect "$nc_image" >/dev/null 2>&1; then
            echo "Pulling Docker image $nc_image ..."
            docker pull "$nc_image"
        fi
        # Auto-bootstrap mistral-common>=2.0.0rc1 (Tekken v15) overlay on first run (~2s, --no-deps)
        if [[ ! -d "$nc_extra_py/mistral_common" ]]; then
            mkdir -p "$nc_extra_py"
            echo "Installing one-time mistral-common>=2.0.0rc1 overlay into $nc_extra_py ..."
            docker run --rm -v "${nc_extra_py}:/opt/extra-py" "$nc_image" \
                /opt/venv/bin/pip install --no-cache-dir --no-deps --target /opt/extra-py "mistral-common>=2.0.0rc1"
        fi
        resolved=$(resolve_model_path "$nc_model" "$nc_hf_home" "/root/.cache/huggingface")
        if [[ "$nc_offline_env" == "auto" ]]; then
            [[ "$resolved" == /root/.cache/huggingface/* || -d "$resolved" ]] && nc_offline=1 || nc_offline=0
        else
            nc_offline="$nc_offline_env"
        fi
        build_sglang_args "$resolved"

        gpu_flag=(--gpus all)
        if [[ "$nc_gpus" != "all" ]]; then
            gpu_flag=(--gpus "\"device=${nc_gpus}\"")
        fi

        extra_mounts=(-v "${nc_extra_py}:/opt/extra-py")
        py_path="/opt/extra-py:/opt/sglang/python"
        if [[ -n "${HF_TOKEN:-}" ]]; then
            extra_mounts+=(-e "HF_TOKEN=${HF_TOKEN}")
        fi

        docker run -d \
            --name "$nc_container" \
            --label "${nc_label}=1" \
            --restart unless-stopped \
            "${gpu_flag[@]}" \
            --ipc=host \
            --network=host \
            -v "${nc_repo_dir}:/opt/sglang" \
            -v "${nc_hf_home}:/root/.cache/huggingface" \
            -v "${nc_jit_dir}:/root/.cache/sglang-v100" \
            -v "${nc_jit_dir}/flashinfer:/root/sglang-v100-jit/.cache/flashinfer" \
            -v "${nc_jit_dir}/tvm-ffi:/root/sglang-v100-jit/tvm-ffi" \
            -v "${nc_jit_dir}/triton:/root/.triton" \
            -v "${nc_jit_dir}/inductor:/tmp/torchinductor_root" \
            "${extra_mounts[@]}" \
            -e "PYTHONPATH=${py_path}" \
            -e "SGLANG_JIT_CACHE_DIR=/root/.cache/sglang-v100" \
            -e "SGLANG_SM70_NV2_BUILD_DIR=/root/.cache/sglang-v100/sm70_nv2_p2p" \
            -e "SGLANG_SM70_NEMOCHONK_BUILD_DIR=/root/.cache/sglang-v100/sm70_nemochonk_ops" \
            -e "SGLANG_SM70_MXFP4_MOE_BUILD_DIR=/root/.cache/sglang-v100/sm70_mxfp4_moe" \
            -e "SGLANG_SM70_GDN_BUILD_DIR=/root/.cache/sglang-v100/sm70_gdn_decode" \
            -e "SGLANG_V100_DECODE_CUDA_BUILD_DIR=/root/.cache/sglang-v100/sm70_longctx_decode" \
            -e "SGLANG_SM70_QSA_HOST_KV_BUILD_DIR=/root/.cache/sglang-v100/sm70_qsa_host_kv" \
            -e "SGLANG_SM70_W8A16_BUILD_DIR=/root/.cache/sglang-v100/sm70_w8a16_dense" \
            -e "SGLANG_SM70_QSA_HOST_KV=${nc_host_kv}" \
            -e "SGLANG_SM70_QSA_HOST_KV_MAX_TOKENS=${nc_host_kv_max_tok}" \
            -e "SGLANG_SM70_QSA_GPU_CACHE_TOKENS=${nc_gpu_cache_tok}" \
            -e "SGLANG_SM70_QSA_DENSE_PREFILL_MAX_TOKENS=${nc_dense_prefill}" \
            -e "SGLANG_SM70_SPEC_MAX_BS=${nc_spec_max_bs}" \
            -e "SGLANG_SM70_SPEC_MIN_ACC=${nc_spec_min_acc}" \
            -e "TRITON_CACHE_DIR=/root/.cache/sglang-v100/triton" \
            -e "TORCHINDUCTOR_CACHE_DIR=/root/.cache/sglang-v100/inductor" \
            -e "SGLANG_SM70_NV2_P2P=${nc_nv2}" \
            -e "SGLANG_SM70_W8A16_DENSE=${nc_w8a16}" \
            -e "SGLANG_SM70_DRAFT_W8A16_LM_HEAD=${nc_draft_w8_head}" \
            -e "SGLANG_SM70_MTP_LOCAL_TOP1=1" \
            -e "SGLANG_SM70_DENSE_GEMV=1" \
            -e "NCCL_P2P_LEVEL=NVL" \
            -e "SGLANG_SM70_FAST_PACK=${nc_fast_pack}" \
            -e "FLASHINFER_DISABLE_VERSION_CHECK=1" \
            -e "FLASHINFER_WORKSPACE_BASE=/root/sglang-v100-jit/.cache/flashinfer" \
            -e "TVM_FFI_CACHE_DIR=/root/sglang-v100-jit/tvm-ffi" \
            -e "SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1" \
            -e "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0" \
            -e "SGLANG_SM70_FORCE_FP16=1" \
            -e "PYTORCH_ALLOC_CONF=expandable_segments:True" \
            -e "HF_HUB_OFFLINE=${nc_offline}" \
            "$nc_image" \
            /opt/venv/bin/python -m sglang.launch_server "${SGLANG_ARGS[@]}" "${NC_EXTRA_ARGS[@]}"

        echo "Started $nc_container on http://${nc_host}:${nc_port}/v1 (spec=${nc_spec}, ctx=${nc_ctx})."
        echo "Follow logs: bash $nc_script_path logs"
        ;;
esac
