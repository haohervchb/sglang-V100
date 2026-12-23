#!/usr/bin/env bash
# Standalone Zero-Python C++20/CUDA launcher for mistralai/NemoChonk-Nano-95B-A7B-Preview
# on 4x NVIDIA V100-SXM2-32GB (NVLink NV2, TP4, MXFP4 MoE + W8A16 Dense + Adaptive MTP-3/16 + 1M RAM-KV + Pixtral Vision).
# License: MITNC-1.0 (see repository root LICENSE).
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
ENGINE_DIR="$REPO_DIR/engines/nemochonk_v100"
BUILD_DIR="${NEMOCHONK_BUILD_DIR:-$ENGINE_DIR/build}"
BIN="$BUILD_DIR/nemochonk_server"
RUN_DIR="${NEMOCHONK_RUN_DIR:-$ENGINE_DIR/run}"
PID_FILE="$RUN_DIR/nemochonk_server.pid"
LOG_FILE="$RUN_DIR/nemochonk_server.log"

ACTION="${1:-start}"
case "$ACTION" in
  start|foreground|run|stop|status|logs|build|test|restart) shift ;;
  -h|--help)
    cat <<'USAGE'
Usage: bash scripts/nemochonk_cpp.sh [start|foreground|stop|status|logs|build|test|restart] [extra nemochonk_server args...]

  start       Build if needed and launch nemochonk_server in background (default).
  foreground  Build if needed and run nemochonk_server in foreground.
  stop        Gracefully stop background nemochonk_server.
  status      Show process status and /health summary.
  logs        Tail server log.
  build       Configure and compile C++20/CUDA nemochonk_server + libtekken.so + unit tests.
  test        Build and run offline C++ unit tests (PrefixCache, KvSwap, RepBreaker, GuidedDecoder).
  restart     Stop and start nemochonk_server.

Environment overrides:
  HOST                        Bind host (default: 0.0.0.0)
  PORT                        HTTP OpenAI API port (default: 8082)
  NEMOCHONK_MODEL             Local HF snapshot directory (auto-discovered from $HF_HOME if unset)
  NEMOCHONK_SERVED_NAME       Served OpenAI model ID (default: mistralai/NemoChonk-Nano-95B-A7B-Preview)
  NEMOCHONK_MAX_KV_TOKENS     Hot HBM2 KV tokens across 4 GPUs (default: 2097152)
  NEMOCHONK_MAX_REQS          Max HBM2-resident concurrent requests (default: 128)
  NEMOCHONK_MAX_TOTAL_REQS    Max total requests including RAM KV offload (default: 256)
  NEMOCHONK_PREFIX_CACHE_GIB  Volatile host-RAM hybrid prefix cache GiB (default: 90)
  NEMOCHONK_KV_OFFLOAD_GIB    Volatile host-RAM active KV swap pool GiB (default: 100)
  NEMOCHONK_VISION_CACHE      Volatile host-RAM Pixtral vision LRU slots (default: 64)
  NEMOCHONK_PREFILL_CHUNK     Chunked prefill tokens (default: 12288)
  NEMOCHONK_MTP_MAX_BATCH     Adaptive MTP-3 max batch size for ctx<=4K (default: 16)
USAGE
    exit 0
    ;;
  *)
    ACTION="start"
    ;;
esac

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8082}"
SERVED_NAME="${NEMOCHONK_SERVED_NAME:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
MAX_KV_TOKENS="${NEMOCHONK_MAX_KV_TOKENS:-2097152}"
MAX_REQS="${NEMOCHONK_MAX_REQS:-128}"
MAX_TOTAL_REQS="${NEMOCHONK_MAX_TOTAL_REQS:-256}"
PREFIX_CACHE_GIB="${NEMOCHONK_PREFIX_CACHE_GIB:-90}"
KV_OFFLOAD_GIB="${NEMOCHONK_KV_OFFLOAD_GIB:-100}"
VISION_CACHE="${NEMOCHONK_VISION_CACHE:-64}"
PREFILL_CHUNK="${NEMOCHONK_PREFILL_CHUNK:-12288}"
MTP_MAX_BATCH="${NEMOCHONK_MTP_MAX_BATCH:-16}"

resolve_model_dir() {
  if [[ -n "${NEMOCHONK_MODEL:-}" && -f "$NEMOCHONK_MODEL/tekken.json" ]]; then
    echo "$NEMOCHONK_MODEL"
    return 0
  fi
  local hf_root="${HF_HOME:-$HOME/.cache/huggingface}/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots"
  if [[ -d "$hf_root" ]]; then
    local d
    for d in "$hf_root"/*; do
      if [[ -f "$d/tekken.json" ]]; then
        echo "$d"
        return 0
      fi
    done
  fi
  echo ""
}

do_build() {
  echo "[Build] Configuring & compiling pure C++20/CUDA nemochonk_server (sm_70)..."
  local cuda_args=()
  if [[ -z "${CUDACXX:-}" && -x /usr/local/cuda/bin/nvcc ]]; then
    cuda_args+=(-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc)
  fi
  cmake -S "$ENGINE_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release "${cuda_args[@]}"
  cmake --build "$BUILD_DIR" -j"$(nproc)"
}

do_stop() {
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      echo "[Stop] Sending SIGTERM to nemochonk_server (PID $pid)..."
      kill -TERM "$pid" 2>/dev/null || true
      for _ in $(seq 1 30); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.5
      done
      kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null || true
    fi
    rm -f "$PID_FILE"
  else
    echo "[Stop] No PID file at $PID_FILE."
  fi
}

case "$ACTION" in
  build)
    do_build
    exit 0
    ;;
  test)
    do_build
    MODEL_DIR="$(resolve_model_dir)"
    if [[ -n "$MODEL_DIR" ]]; then
      "$BUILD_DIR/test_guided_and_guards" "$MODEL_DIR/tekken.json"
    else
      "$BUILD_DIR/test_guided_and_guards"
    fi
    exit 0
    ;;
  stop)
    do_stop
    exit 0
    ;;
  logs)
    exec tail -f "$LOG_FILE"
    ;;
  status)
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "nemochonk_server RUNNING (PID $(cat "$PID_FILE"))"
      curl -fsS "http://127.0.0.1:${PORT}/health" 2>/dev/null || echo "(health endpoint not ready yet)"
      echo ""
    else
      echo "nemochonk_server STOPPED"
      exit 1
    fi
    exit 0
    ;;
  restart)
    do_stop
    ;;
esac

if [[ ! -x "$BIN" ]]; then
  do_build
fi

MODEL_DIR="$(resolve_model_dir)"
if [[ -z "$MODEL_DIR" ]]; then
  echo "ERROR: NemoChonk-Nano-95B-A7B-Preview snapshot not found under \${HF_HOME:-~/.cache/huggingface}." >&2
  echo "Download with: huggingface-cli download mistralai/NemoChonk-Nano-95B-A7B-Preview" >&2
  echo "Or pass NEMOCHONK_MODEL=/path/to/snapshot" >&2
  exit 1
fi

ARGS=(
  --model "$MODEL_DIR"
  --served-model-name "$SERVED_NAME"
  --host "$HOST"
  --port "$PORT"
  --max-kv-tokens "$MAX_KV_TOKENS"
  --max-reqs "$MAX_REQS"
  --max-total-reqs "$MAX_TOTAL_REQS"
  --prefix-cache-gib "$PREFIX_CACHE_GIB"
  --kv-offload-gib "$KV_OFFLOAD_GIB"
  --vision-cache-images "$VISION_CACHE"
  --prefill-chunk "$PREFILL_CHUNK"
  --mtp-max-batch "$MTP_MAX_BATCH"
  "$@"
)

if [[ "$ACTION" == "foreground" || "$ACTION" == "run" ]]; then
  exec "$BIN" "${ARGS[@]}"
fi

mkdir -p "$RUN_DIR"
do_stop >/dev/null 2>&1 || true
echo "[Start] Launching pure C++20/CUDA nemochonk_server on http://${HOST}:${PORT}/v1 ..."
nohup "$BIN" "${ARGS[@]}" >"$LOG_FILE" 2>&1 &
echo $! >"$PID_FILE"

for _ in $(seq 1 120); do
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "[Ready] nemochonk_server ONLINE (PID $(cat "$PID_FILE")) -> http://${HOST}:${PORT}/v1"
    exit 0
  fi
  if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "[Error] nemochonk_server exited early. Last 30 log lines:" >&2
    tail -n 30 "$LOG_FILE" >&2 || true
    exit 1
  fi
  sleep 1
done

echo "[Warn] Timed out waiting for /health after 120s. Check: bash scripts/nemochonk_cpp.sh logs" >&2
exit 1
