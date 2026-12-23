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

usage() {
  cat <<'USAGE'
Usage: bash scripts/nemochonk_cpp.sh [start|foreground|stop|status|logs|build|test|restart] [options...]

Quick start (auto-builds sm_70 binary + auto-downloads checkpoint + boots in ~18s):
  bash scripts/nemochonk_cpp.sh --port 8082
  bash scripts/nemochonk_cpp.sh 8082

Actions:
  start       Build if needed, download weights if missing, and launch in background (default).
  foreground  Build if needed and run nemochonk_server in foreground (Ctrl-C stops).
  stop        Gracefully stop background nemochonk_server.
  status      Show process status and /health summary.
  logs        Tail server log.
  build       Configure and compile C++20/CUDA nemochonk_server + libtekken.so + unit tests.
  test        Build and run offline C++ unit tests (PrefixCache, KvSwap, RepBreaker, GuidedDecoder).
  restart     Stop and start nemochonk_server.

Options:
  --port, -p <port>           HTTP OpenAI API port (default: 8082; positional port also accepted)
  --host <ip>                 Bind host (default: 0.0.0.0)
  --model <dir>               Local HuggingFace snapshot dir (auto-discovered/downloaded if omitted)
  --mtp-max-batch <N>         Adaptive MTP-3 max batch size for ctx<=4K (default: 16)
  (Any other flags are passed directly to nemochonk_server.)

Environment overrides:
  PORT, HOST, HF_HOME, HF_TOKEN, HF_HUB_OFFLINE, NEMOCHONK_MODEL, NEMOCHONK_SERVED_NAME,
  NEMOCHONK_MAX_KV_TOKENS (2097152), NEMOCHONK_MAX_REQS (128), NEMOCHONK_MAX_TOTAL_REQS (256),
  NEMOCHONK_PREFIX_CACHE_GIB (90), NEMOCHONK_KV_OFFLOAD_GIB (100), NEMOCHONK_VISION_CACHE (64),
  NEMOCHONK_PREFILL_CHUNK (12288), NEMOCHONK_MTP_MAX_BATCH (16)
USAGE
}

ACTION="start"
if (( $# )); then
  case "$1" in
    start|foreground|run|stop|status|logs|build|test|restart)
      ACTION="$1"; shift ;;
    -h|--help|help)
      usage; exit 0 ;;
  esac
fi

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8082}"
MODEL_OVERRIDE="${NEMOCHONK_MODEL:-}"
SERVED_NAME="${NEMOCHONK_SERVED_NAME:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
MAX_KV_TOKENS="${NEMOCHONK_MAX_KV_TOKENS:-2097152}"
MAX_REQS="${NEMOCHONK_MAX_REQS:-128}"
MAX_TOTAL_REQS="${NEMOCHONK_MAX_TOTAL_REQS:-256}"
PREFIX_CACHE_GIB="${NEMOCHONK_PREFIX_CACHE_GIB:-90}"
KV_OFFLOAD_GIB="${NEMOCHONK_KV_OFFLOAD_GIB:-100}"
VISION_CACHE="${NEMOCHONK_VISION_CACHE:-64}"
PREFILL_CHUNK="${NEMOCHONK_PREFILL_CHUNK:-12288}"
MTP_MAX_BATCH="${NEMOCHONK_MTP_MAX_BATCH:-16}"
EXTRA_ARGS=()

while (( $# )); do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    -p|--port) PORT="$2"; shift 2 ;;
    --port=*) PORT="${1#*=}"; shift ;;
    --host) HOST="$2"; shift 2 ;;
    --host=*) HOST="${1#*=}"; shift ;;
    --model) MODEL_OVERRIDE="$2"; shift 2 ;;
    --model=*) MODEL_OVERRIDE="${1#*=}"; shift ;;
    --served-model-name) SERVED_NAME="$2"; shift 2 ;;
    --mtp-max-batch) MTP_MAX_BATCH="$2"; shift 2 ;;
    *)
      if [[ "$1" =~ ^[0-9]+$ ]] && (( ${#EXTRA_ARGS[@]} == 0 )); then
        PORT="$1"; shift
      else
        EXTRA_ARGS+=("$1"); shift
      fi
      ;;
  esac
done

check_build_deps() {
  local missing=()
  command -v cmake >/dev/null 2>&1 || missing+=(cmake)
  command -v g++ >/dev/null 2>&1 || missing+=(g++)
  if [[ -z "${CUDACXX:-}" && ! -x /usr/local/cuda/bin/nvcc ]] && ! command -v nvcc >/dev/null 2>&1; then
    missing+=(nvcc/cuda-toolkit)
  fi
  if ! { /sbin/ldconfig -p 2>/dev/null || ldconfig -p 2>/dev/null || true; } | grep -q "libpcre2-8.so"      && ! compgen -G "/lib/*/libpcre2-8.so*" >/dev/null      && ! compgen -G "/usr/lib/*/libpcre2-8.so*" >/dev/null; then
    missing+=(libpcre2-8-0)
  fi
  if (( ${#missing[@]} )); then
    echo "ERROR: Missing build/runtime dependencies: ${missing[*]}" >&2
    echo "Install on Ubuntu/Debian: sudo apt-get update && sudo apt-get install -y cmake g++ libpcre2-8-0" >&2
    exit 1
  fi
}

resolve_model_dir() {
  if [[ -n "$MODEL_OVERRIDE" && -f "$MODEL_OVERRIDE/tekken.json" ]]; then
    echo "$MODEL_OVERRIDE"
    return 0
  fi
  local hf_root="${HF_HOME:-$HOME/.cache/huggingface}/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots"
  if [[ -d "$hf_root" ]]; then
    local d
    for d in $(ls -1dt "$hf_root"/* 2>/dev/null || true); do
      if [[ -f "$d/tekken.json" ]]; then
        echo "$d"
        return 0
      fi
    done
  fi
  echo ""
}

ensure_model_dir() {
  local d
  d="$(resolve_model_dir)"
  if [[ -n "$d" ]]; then
    echo "$d"
    return 0
  fi
  if [[ "${HF_HUB_OFFLINE:-0}" == "1" ]]; then
    echo "ERROR: HF_HUB_OFFLINE=1 and NemoChonk snapshot not found under \${HF_HOME:-~/.cache/huggingface}." >&2
    exit 1
  fi
  echo "[Download] Fetching mistralai/NemoChonk-Nano-95B-A7B-Preview into \${HF_HOME:-~/.cache/huggingface}..." >&2
  if command -v hf >/dev/null 2>&1; then
    hf download mistralai/NemoChonk-Nano-95B-A7B-Preview >&2
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download mistralai/NemoChonk-Nano-95B-A7B-Preview >&2
  elif command -v python3 >/dev/null 2>&1 && python3 -c "import huggingface_hub" >/dev/null 2>&1; then
    python3 -c "from huggingface_hub import snapshot_download; snapshot_download('mistralai/NemoChonk-Nano-95B-A7B-Preview')" >&2
  else
    echo "ERROR: Checkpoint not found locally and no HuggingFace CLI found." >&2
    echo "Install & download: pip install -U huggingface_hub && huggingface-cli download mistralai/NemoChonk-Nano-95B-A7B-Preview" >&2
    echo "Or pass --model /path/to/local/snapshot" >&2
    exit 1
  fi
  d="$(resolve_model_dir)"
  if [[ -z "$d" ]]; then
    echo "ERROR: Download finished but tekken.json was not found under \${HF_HOME:-~/.cache/huggingface}." >&2
    exit 1
  fi
  echo "$d"
}

do_build() {
  check_build_deps
  if [[ ! -f "$BUILD_DIR/CMakeCache.txt" ]]; then
    echo "[Build] Configuring pure C++20/CUDA nemochonk_server (sm_70)..."
    local cuda_args=()
    if [[ -z "${CUDACXX:-}" && -x /usr/local/cuda/bin/nvcc ]]; then
      cuda_args+=(-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc)
    fi
    cmake -S "$ENGINE_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release "${cuda_args[@]}"
  fi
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

# Always run incremental build (0.2s no-op when already compiled)
do_build
MODEL_DIR="$(ensure_model_dir)"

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
  "${EXTRA_ARGS[@]}"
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
