#!/usr/bin/env bash
# Optimized Volta (SM70) Tesla V100 serving launcher for Qwen/Qwen4-35B-A3B-FP8 and Qwen/Qwen4-35B-A3B.
#
# Defaults (all zero-config, repo-free inside Docker):
#   - Auto-detects GPU topology: 4x32, 4x16, or 2x32 AND NVLink vs PCIe (`nvidia-smi topo -m`)
#     * Full 300 GB/s NV2 P2P + Branch-HC + SP-HC + fused MoE RS + custom allreduce on NVLink
#     * Automatically disables NV2 P2P & custom allreduce on PCIe cards so PCIe never breaks
#   - Variant:  fp8 (Qwen/Qwen4-35B-A3B-FP8; set --variant bf16 or QWEN4_VARIANT=bf16 for BF16->FP16)
#   - Spec:     dflash2 (RadixArk/Qwen4-35B-A3B-Dflash2 block-4 (DFLASH_BLOCK_SIZE=8 for pure math); set --spec none|mtp to override)
#   - Context:  1,048,576 (1M native context) + HiCache pinned Host RAM KV/Mamba/PLE/DFlash2 offload ON
#   - Parsers:  --reasoning-parser qwen4, --tool-call-parser qwen4, --enable-multimodal DEFAULT ON
#   - Startup:  .v100w instant pre-packed rank weight loader DEFAULT ON (~4s warm weight load)
#   - Hub sync: Checks local /models and $HF_HOME/hub; auto-downloads missing checkpoints from HF Hub
#
# Usage:
#   serve-qwen4 [--port PORT | -p PORT | PORT] [--profile auto|4x32|4x16|2x32|nvlink-*|pcie-*]
#               [--variant fp8|bf16] [--spec dflash2|mtp|none] [--model PATH_OR_REPO] [extra sglang flags...]
set -euo pipefail

q4_profile_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
q4_repo_dir=$(cd -- "$q4_profile_dir/.." && pwd)
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
q4_hf_home="$HF_HOME"

q4_variant=${QWEN4_VARIANT:-fp8}
q4_profile=${QWEN4_PROFILE:-auto}
q4_interconnect_override=${QWEN4_INTERCONNECT:-}
q4_host=${HOST:-0.0.0.0}
q4_port=${PORT:-8082}
q4_kv_cache_dtype=${KV_CACHE_DTYPE:-auto}
q4_multimodal=${MULTIMODAL:-1}
q4_reasoning_parser=${REASONING_PARSER:-qwen4}
q4_tool_call_parser=${TOOL_CALL_PARSER:-qwen4}
q4_model_arg=""
q4_extra_args=()

# Resolve speculative mode (QWEN4_SPEC takes precedence; honor legacy DFLASH/MTP env vars too)
if [[ -n "${QWEN4_SPEC:-}" ]]; then
  q4_spec="$QWEN4_SPEC"
elif [[ "${DFLASH:-}" == "1" ]]; then
  q4_spec="dflash2"
elif [[ "${MTP:-}" == "1" ]]; then
  q4_spec="mtp"
elif [[ "${MTP:-}" == "0" ]]; then
  q4_spec="none"
else
  q4_spec="dflash2"
fi

# Parse CLI flags cleanly (supports --port 8085, -p 8085, positional 8085, --profile, --variant, --spec, --model)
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
    --host)
      [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
      q4_host="$2"
      shift 2
      ;;
    --host=*)
      q4_host="${1#*=}"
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
    --model|--model-path)
      [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
      q4_model_arg="$2"
      shift 2
      ;;
    --model=*|--model-path=*)
      q4_model_arg="${1#*=}"
      shift
      ;;
    -h|--help)
      cat <<'USAGE'
Usage: serve-qwen4 [PORT] [--port PORT | -p PORT] [--profile auto|4x32|4x16|2x32|nvlink-*|pcie-*]
                   [--variant fp8|bf16] [--spec dflash2|mtp|none] [--model PATH_OR_REPO] [extra sglang flags...]

Defaults:
  PORT=8082, QWEN4_PROFILE=auto (auto-detects 4x32/4x16/2x32 + NVLink vs PCIe),
  QWEN4_VARIANT=fp8, QWEN4_SPEC=dflash2 (block-4; DFLASH_BLOCK_SIZE=8 optional), CONTEXT_LENGTH=1048576 (1M),
  HICACHE=1 (pinned Host RAM KV+Mamba+PLE+DFlash2 offload ON),
  REASONING_PARSER=qwen4, TOOL_CALL_PARSER=qwen4, MULTIMODAL=1,
  SGLANG_SM70_FAST_PACK=1 (.v100w instant warm startup ON),
  auto-downloads from HuggingFace Hub if not found in $HF_HOME/hub.
USAGE
      exit 0
      ;;
    *)
      if [[ "$1" != -* && "$1" =~ ^[0-9]{1,5}$ ]]; then
        q4_port="$1"
      elif [[ "$1" != -* && -z "$q4_model_arg" ]]; then
        q4_model_arg="$1"
      else
        q4_extra_args+=("$1")
      fi
      shift
      ;;
  esac
done

if [[ ! "$q4_port" =~ ^[0-9]{1,5}$ ]] || (( 10#$q4_port < 1 || 10#$q4_port > 65535 )); then
  echo "[qwen4] Invalid port: $q4_port (expected 1-65535)" >&2
  exit 2
fi

if [[ -d /usr/local/cuda-12.8 ]]; then
  export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
  case ":$PATH:" in
    *":/usr/local/cuda-12.8/bin:"*) ;;
    *) export PATH="/usr/local/cuda-12.8/bin:$PATH" ;;
  esac
fi

q4_py="${SGLANG_PYTHON:-python}"

# ---------------------------------------------------------------------------
# 1. Auto-detect GPU topology: 4x32, 4x16, or 2x32 AND NVLink vs PCIe
# ---------------------------------------------------------------------------
eval "$("$q4_py" - "$q4_profile" "$q4_interconnect_override" "${TP_SIZE:-}" <<'PY'
import os, re, shlex, subprocess, sys

req_profile = sys.argv[1].strip().lower()
override_ic = sys.argv[2].strip().lower()
req_tp_str = sys.argv[3].strip()

def query_gpus():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.total,name", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=15,
        )
    except Exception:
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit():
            try:
                mb = int(float(parts[1]))
            except ValueError:
                mb = 0
            name = parts[2] if len(parts) >= 3 else "GPU"
            gpus.append((int(parts[0]), mb, name))
    return gpus

def parse_topo():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "topo", "-m"],
            text=True, stderr=subprocess.DEVNULL, timeout=15,
        )
    except Exception:
        return {}
    # Strip ANSI escape sequences
    out = re.sub(r"\x1b\[[0-9;]*m", "", out)
    lines = [l for l in out.splitlines() if l.strip()]
    col_gpus = []
    matrix = {}
    for line in lines:
        toks = line.split()
        if not col_gpus and toks and all(re.match(r"^GPU\d+$", t) for t in toks[:2]):
            for t in toks:
                if re.match(r"^GPU\d+$", t):
                    col_gpus.append(int(t[3:]))
            continue
        if col_gpus and toks and re.match(r"^GPU\d+$", toks[0]):
            r = int(toks[0][3:])
            for idx, c in enumerate(col_gpus):
                if idx + 1 < len(toks):
                    matrix[(r, c)] = toks[idx + 1]
    return matrix

all_gpus = query_gpus()
all_by_idx = {g[0]: g for g in all_gpus}

# Intersect CUDA_VISIBLE_DEVICES with actual nvidia-smi GPUs (handles Dockerfile default 0,1,2,3 on 2-GPU hosts!)
cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
if cvd and all(p.strip().isdigit() for p in cvd.split(",") if p.strip()):
    req_ids = [int(p.strip()) for p in cvd.split(",") if p.strip()]
    vis_gpus = [all_by_idx[i] for i in req_ids if i in all_by_idx]
    if not vis_gpus:
        vis_gpus = all_gpus
else:
    vis_gpus = all_gpus

if not vis_gpus:
    sys.stderr.write("[qwen4] ERROR: No NVIDIA GPUs detected via nvidia-smi.\n")
    sys.exit(1)

# Determine target topology size (4x32, 4x16, 2x32)
forced_ic = override_ic if override_ic in ("nvlink", "pcie") else ""
base_prof = req_profile
if base_prof.startswith("nvlink-"):
    forced_ic = forced_ic or "nvlink"
    base_prof = base_prof[len("nvlink-"):]
elif base_prof.startswith("pcie-"):
    forced_ic = forced_ic or "pcie"
    base_prof = base_prof[len("pcie-"):]

if base_prof == "auto" or not base_prof:
    ngpu = len(vis_gpus)
    if req_tp_str.isdigit():
        req_tp = int(req_tp_str)
        sel = vis_gpus[:req_tp]
    elif ngpu >= 4:
        sel = vis_gpus[:4]
    elif ngpu >= 2:
        sel = vis_gpus[:2]
    else:
        sel = vis_gpus
    min_mb = min(g[1] for g in sel)
    if len(sel) >= 4 and min_mb >= 24000:
        base_prof = "4x32"
        sel = sel[:4]
    elif len(sel) >= 4:
        base_prof = "4x16"
        sel = sel[:4]
    elif len(sel) >= 2 and min_mb >= 24000:
        base_prof = "2x32"
        sel = sel[:2]
    else:
        sys.stderr.write(
            f"[qwen4] ERROR: Detected {len(sel)}x GPU (min {min_mb} MiB/GPU). "
            "Qwen4-35B-A3B-FP8 requires at least 4x16GB, 2x32GB, or 4x32GB GPUs.\n"
        )
        sys.exit(1)
elif base_prof in ("4x32", "4x16"):
    sel = vis_gpus[:4]
elif base_prof == "2x32":
    sel = vis_gpus[:2]
else:
    sys.stderr.write(
        f"[qwen4] ERROR: Unknown QWEN4_PROFILE={req_profile!r} "
        "(expected auto | 4x32 | 4x16 | 2x32 | nvlink-4x32 | nvlink-4x16 | nvlink-2x32 | pcie-4x32 | pcie-4x16 | pcie-2x32)\n"
    )
    sys.exit(2)

sel_ids = [g[0] for g in sel]
min_mb = min(g[1] for g in sel)
gpu_name = sel[0][2]

# Check NVLink full-mesh connectivity among ALL selected GPUs
topo = parse_topo()
pair_links = []
all_nvlink = len(sel_ids) >= 2 and bool(topo)
for i in sel_ids:
    for j in sel_ids:
        if i < j:
            link = topo.get((i, j), "UNKNOWN")
            pair_links.append(link)
            if not re.match(r"^NV\d+$", link):
                all_nvlink = False

detected_ic = "nvlink" if all_nvlink else "pcie"
final_ic = forced_ic if forced_ic else detected_ic
final_profile = f"{final_ic}-{base_prof}"
tp = 4 if base_prof in ("4x32", "4x16") else 2
links_summary = ",".join(sorted(set(pair_links))) if pair_links else "none"

print(f"q4_base_profile={shlex.quote(base_prof)}")
print(f"q4_interconnect={shlex.quote(final_ic)}")
print(f"q4_detected_interconnect={shlex.quote(detected_ic)}")
print(f"q4_profile={shlex.quote(final_profile)}")
print(f"q4_tp={tp}")
print(f"q4_selected_gpus={shlex.quote(','.join(str(i) for i in sel_ids))}")
print(f"q4_min_vram_mb={min_mb}")
print(f"q4_gpu_name={shlex.quote(gpu_name)}")
print(f"q4_topo_links={shlex.quote(links_summary)}")
PY
)"

# Pin CUDA_VISIBLE_DEVICES to the exact selected GPUs (safe on 2-GPU hosts despite Dockerfile default 0,1,2,3)
export CUDA_VISIBLE_DEVICES="$q4_selected_gpus"
if [[ -n "${TP_SIZE:-}" ]]; then
  q4_tp="$TP_SIZE"
fi

echo "[qwen4] Hardware: ${q4_tp}x ${q4_gpu_name} (${q4_min_vram_mb} MiB/GPU, links=${q4_topo_links}, detected=${q4_detected_interconnect}) -> profile=${q4_profile}"

# ---------------------------------------------------------------------------
# 2. Resolve profile parameters (1M context + HiCache ON by default for ALL)
# ---------------------------------------------------------------------------
case "$q4_base_profile" in
  4x32)
    q4_mem_fraction=${MEM_FRACTION:-0.86}
    q4_context_len=${CONTEXT_LENGTH:-1048576}
    q4_max_reqs=${MAX_RUNNING_REQUESTS:-16}
    q4_max_mamba=${MAX_MAMBA_CACHE_SIZE:-96}
    q4_graph_bs=(1 2 4 8 12 16)
    ;;
  4x16)
    q4_mem_fraction=${MEM_FRACTION:-0.80}
    q4_context_len=${CONTEXT_LENGTH:-1048576}
    q4_max_reqs=${MAX_RUNNING_REQUESTS:-12}
    q4_max_mamba=${MAX_MAMBA_CACHE_SIZE:-64}
    q4_graph_bs=(1 2 4 8 12)
    ;;
  2x32)
    q4_mem_fraction=${MEM_FRACTION:-0.86}
    q4_context_len=${CONTEXT_LENGTH:-1048576}
    q4_max_reqs=${MAX_RUNNING_REQUESTS:-12}
    q4_max_mamba=${MAX_MAMBA_CACHE_SIZE:-64}
    q4_graph_bs=(1 2 4 8 12)
    ;;
esac

# ---------------------------------------------------------------------------
# 3. Resolve & auto-download target + DFlash2 checkpoints from HF Hub if absent
# ---------------------------------------------------------------------------
if [[ -n "$q4_model_arg" ]]; then
  q4_model_spec="$q4_model_arg"
elif [[ -n "${MODEL_PATH:-}" ]]; then
  q4_model_spec="$MODEL_PATH"
elif [[ "$q4_variant" == "bf16" ]]; then
  q4_model_spec="Qwen/Qwen4-35B-A3B"
else
  q4_model_spec="Qwen/Qwen4-35B-A3B-FP8"
fi

if [[ -n "${DRAFT_MODEL:-}" ]]; then
  q4_draft_spec="$DRAFT_MODEL"
else
  q4_draft_spec="RadixArk/Qwen4-35B-A3B-Dflash2"
fi

if [[ -n "${SERVED_MODEL_NAME:-}" ]]; then
  q4_served_name="$SERVED_MODEL_NAME"
elif [[ "$q4_model_spec" == *FP8* || "$q4_model_spec" == *fp8* || "$q4_variant" == "fp8" ]]; then
  q4_served_name="Qwen/Qwen4-35B-A3B-FP8"
else
  q4_served_name="Qwen/Qwen4-35B-A3B"
fi

_resolve_or_download_model() {
  local spec="$1"
  local label="$2"
  "$q4_py" - "$spec" "$label" "$q4_hf_home" <<'PY'
import os, sys
from pathlib import Path

spec, label, hf_home = sys.argv[1], sys.argv[2], sys.argv[3]

def is_ready_dir(d: Path) -> bool:
    if not d.is_dir():
        return False
    if not (d / "config.json").is_file():
        return False
    has_weights = any(d.glob("*.safetensors")) or (d / "model.safetensors.index.json").is_file()
    return has_weights

# 1. Explicit existing local path
p = Path(spec)
if is_ready_dir(p):
    sys.stderr.write(f"[qwen4] {label}: using local checkpoint {p}\n")
    print(str(p))
    sys.exit(0)

# 2. Local convenience mounts (/models/<repo_name> or $HF_HOME/<repo_name>)
short_name = spec.split("/")[-1]
for cand in (Path("/models") / short_name, Path(hf_home) / short_name):
    if is_ready_dir(cand):
        sys.stderr.write(f"[qwen4] {label}: found local checkpoint {cand}\n")
        print(str(cand))
        sys.exit(0)

# 3. Check standard HuggingFace Hub cache ($HF_HOME/hub/models--org--repo)
os.environ.setdefault("HF_HOME", hf_home)
hub_dir = Path(os.environ.get("HF_HUB_CACHE", str(Path(hf_home) / "hub")))
offline = os.environ.get("HF_HUB_OFFLINE", "0") == "1"

try:
    from huggingface_hub import snapshot_download
except ImportError:
    # Fallback: let SGLang resolve the repo ID itself
    print(spec)
    sys.exit(0)

try:
    cached = snapshot_download(repo_id=spec, local_files_only=True)
    if is_ready_dir(Path(cached)):
        sys.stderr.write(f"[qwen4] {label}: found cached checkpoint in {hub_dir} -> {cached}\n")
        print(cached)
        sys.exit(0)
except Exception:
    pass

if offline:
    sys.stderr.write(
        f"[qwen4] ERROR: {label} ({spec}) not found in /models or {hub_dir}, and HF_HUB_OFFLINE=1.\n"
    )
    sys.exit(1)

# 4. Not found locally or in $HF_HOME/hub -> download automatically!
sys.stderr.write(
    f"[qwen4] {label}: not found in {hub_dir}; downloading {spec} automatically from HuggingFace Hub...\n"
)
sys.stderr.flush()
downloaded = snapshot_download(repo_id=spec)
sys.stderr.write(f"[qwen4] {label}: download ready -> {downloaded}\n")
print(downloaded)
PY
}

q4_model=$(_resolve_or_download_model "$q4_model_spec" "Target model")
if [[ "$q4_spec" == "dflash2" || "$q4_spec" == "dflash" ]]; then
  q4_draft_model=$(_resolve_or_download_model "$q4_draft_spec" "DFlash2 draft model")
else
  q4_draft_model="$q4_draft_spec"
fi

# ---------------------------------------------------------------------------
# 4. Guaranteed-writable caches & prebuilt SM70 extension resolution
# ---------------------------------------------------------------------------
_pick_writable_dir() {
  local d
  for d in "$@"; do
    [[ -n "$d" ]] || continue
    if mkdir -p "$d" 2>/dev/null && [[ -w "$d" ]]; then
      echo "$d"
      return 0
    fi
  done
  echo "/tmp/sglang-v100-cache"
  mkdir -p "/tmp/sglang-v100-cache"
}

q4_cache_dir=$(_pick_writable_dir \
  "${SGLANG_V100_CACHE_DIR:-}" \
  "${XDG_CACHE_HOME:-$HOME/.cache}/sglang-v100/qwen4-35b-a3b" \
  "/tmp/sglang-v100-cache/qwen4-35b-a3b")

if [[ -d /root/sglang-v100-jit && -w /root/sglang-v100-jit ]]; then
  q4_jit_dir="/root/sglang-v100-jit"
else
  q4_jit_dir="$q4_cache_dir/jit"
  mkdir -p "$q4_jit_dir"
fi
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$q4_jit_dir/triton}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$q4_jit_dir/inductor}
export TVM_FFI_CACHE_DIR=${TVM_FFI_CACHE_DIR:-$q4_jit_dir/tvm-ffi}
export FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-$q4_jit_dir/flashinfer}
export TILELANG_CACHE_DIR=${TILELANG_CACHE_DIR:-$q4_jit_dir/tilelang}
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TVM_FFI_CACHE_DIR" \
         "$FLASHINFER_WORKSPACE_BASE" "$TILELANG_CACHE_DIR" 2>/dev/null || true

_resolve_ext_dir() {
  local env_val=$1 prebuilt=$2 fallback=$3
  if [[ -n "$env_val" ]]; then
    echo "$env_val"
  elif [[ -d "$prebuilt" ]]; then
    echo "$prebuilt"
  else
    mkdir -p "$fallback" 2>/dev/null || true
    echo "$fallback"
  fi
}

export SGLANG_SM70_FP16_MOE_BUILD_DIR=$(_resolve_ext_dir "${SGLANG_SM70_FP16_MOE_BUILD_DIR:-}" /opt/sglang-v100-prebuilt/fp16_moe "$q4_cache_dir/fp16_moe")
export SGLANG_SM70_FP8_MOE_BUILD_DIR=$(_resolve_ext_dir "${SGLANG_SM70_FP8_MOE_BUILD_DIR:-}" /opt/sglang-v100-prebuilt/fp8_moe "$q4_cache_dir/fp8_moe")
export SGLANG_SM70_NV2_BUILD_DIR=$(_resolve_ext_dir "${SGLANG_SM70_NV2_BUILD_DIR:-}" /opt/sglang-v100-prebuilt/nv2 "$q4_cache_dir/nv2")
export SGLANG_SM70_GDN_BUILD_DIR=$(_resolve_ext_dir "${SGLANG_SM70_GDN_BUILD_DIR:-}" /opt/sglang-v100-prebuilt/gdn "$q4_cache_dir/gdn")
export SGLANG_V100_DECODE_CUDA_BUILD_DIR=$(_resolve_ext_dir "${SGLANG_V100_DECODE_CUDA_BUILD_DIR:-}" /opt/sglang-v100-prebuilt/longctx_decode "$q4_cache_dir/attention")
export SGLANG_SM70_V100W_BUILD_DIR=$(_resolve_ext_dir "${SGLANG_SM70_V100W_BUILD_DIR:-}" /opt/sglang-v100-prebuilt/v100w "$q4_cache_dir/v100w")
export SGLANG_SM70_GROUPED_QSA_HMMA_BUILD_DIR=$(_resolve_ext_dir "${SGLANG_SM70_GROUPED_QSA_HMMA_BUILD_DIR:-}" /opt/sglang-v100-prebuilt/grouped_qsa_hmma "$q4_cache_dir/grouped_qsa_hmma")

if [[ -d "$q4_repo_dir/python/sglang" ]]; then
  export PYTHONPATH="${PYTHONPATH:-$q4_repo_dir/python}"
fi
export TORCH_CUDA_ARCH_LIST=7.0
export MAX_JOBS=${MAX_JOBS:-4}
export FLASHINFER_DISABLE_VERSION_CHECK=${FLASHINFER_DISABLE_VERSION_CHECK:-1}
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=${SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION:-0}

# Force FP16 activations/states on SM70 (Volta has no native BF16 tensor cores)
export SGLANG_SM70_FORCE_FP16=${SGLANG_SM70_FORCE_FP16:-1}
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=${SGLANG_ENABLE_OVERLAP_PLAN_STREAM:-1}
export SGLANG_MAMBA_CONV_DTYPE=${SGLANG_MAMBA_CONV_DTYPE:-float16}
export SGLANG_MAMBA_SSM_DTYPE=${SGLANG_MAMBA_SSM_DTYPE:-float16}
export SGLANG_MM_PREPROCESS_ON_CPU=${SGLANG_MM_PREPROCESS_ON_CPU:-1}

# Single-GPU Volta SM70 super-kernels (always ON for both NVLink and PCIe)
export SGLANG_SM70_FP8_MOE=${SGLANG_SM70_FP8_MOE:-1}
export SGLANG_SM70_FP16_MOE_NATIVE=${SGLANG_SM70_FP16_MOE_NATIVE:-1}
export SGLANG_SM70_DENSE_GEMV=${SGLANG_SM70_DENSE_GEMV:-1}
export SGLANG_SM70_QWEN_FUSIONS=${SGLANG_SM70_QWEN_FUSIONS:-1}
export SGLANG_SM70_MTP_SHARED_GATE=${SGLANG_SM70_MTP_SHARED_GATE:-1}
export SGLANG_SM70_BATCHED_FUSIONS=${SGLANG_SM70_BATCHED_FUSIONS:-1}
export SGLANG_SM70_HC_COMBINE_NORM=${SGLANG_SM70_HC_COMBINE_NORM:-1}
export SGLANG_SM70_AR_PUSH16=${SGLANG_SM70_AR_PUSH16:-0}
export SGLANG_SM70_CUDA_GDN_DECODE=${SGLANG_SM70_CUDA_GDN_DECODE:-1}
export SGLANG_SM70_QSA_DENSE_PREFILL_MAX_TOKENS=${SGLANG_SM70_QSA_DENSE_PREFILL_MAX_TOKENS:-8192}
export SGLANG_SM70_QSA_GROUPED_PREFILL=${SGLANG_SM70_QSA_GROUPED_PREFILL:-1}
export SGLANG_SM70_QSA_HMMA=${SGLANG_SM70_QSA_HMMA:-1}
export SGLANG_SM70_QSA_COMBINE=${SGLANG_SM70_QSA_COMBINE:-1}
export SGLANG_SM70_QSA_FUSED_GRAPH_METADATA=0
export SGLANG_QWEN4_KV_FP4_FAKE_QUANT=${SGLANG_QWEN4_KV_FP4_FAKE_QUANT:-1}
export SGLANG_SM70_MTP_LOCAL_TOP1=${SGLANG_SM70_MTP_LOCAL_TOP1:-1}
export SGLANG_SM70_MTP_TAIL_PRUNE=${SGLANG_SM70_MTP_TAIL_PRUNE:-1}
export SGLANG_SM70_PROMPT_LOOKUP=0
export SGLANG_CHUNKED_PREFILL_CACHE_ALIGN=${SGLANG_CHUNKED_PREFILL_CACHE_ALIGN:-2048}

# ---------------------------------------------------------------------------
# 5. Interconnect fast path: Full NVLink 300 GB/s vs PCIe-safe NCCL fallback
# ---------------------------------------------------------------------------
q4_pcie_flags=()
if [[ "$q4_interconnect" == "nvlink" ]]; then
  echo "[qwen4] Interconnect: NVLink active -> enabling full 300 GB/s NV2 P2P, Branch-HC, fused MoE RS & custom all-reduce."
  export NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-NVL}
  export SGLANG_CUSTOM_ALLREDUCE_ALGO=${SGLANG_CUSTOM_ALLREDUCE_ALGO:-1stage}
  export SGLANG_SM70_NV2_P2P=${SGLANG_SM70_NV2_P2P:-1}
  export SGLANG_SM70_NV2_FUSED_MOE_RS=${SGLANG_SM70_NV2_FUSED_MOE_RS:-1}
  export SGLANG_SM70_BRANCH_HC=${SGLANG_SM70_BRANCH_HC:-1}
  export SGLANG_SM70_BRANCH_HC_MAX_M=${SGLANG_SM70_BRANCH_HC_MAX_M:-512}
  export SGLANG_SM70_NV2_WEIGHT_ARENA=${SGLANG_SM70_NV2_WEIGHT_ARENA:-1}
  export SGLANG_SM70_SP_HC=${SGLANG_SM70_SP_HC:-1}
else
  echo "[qwen4] Interconnect: PCIe (no full NVLink mesh) -> using PCIe-safe NCCL collectives (NV2 P2P & custom all-reduce disabled)."
  export SGLANG_SM70_NV2_P2P=0
  export SGLANG_SM70_NV2_FUSED_MOE_RS=0
  export SGLANG_SM70_BRANCH_HC=0
  export SGLANG_SM70_NV2_WEIGHT_ARENA=0
  export SGLANG_SM70_SP_HC=0
  q4_pcie_flags+=(--disable-custom-all-reduce)
fi

# ---------------------------------------------------------------------------
# 6. .v100w instant pre-packed rank weight loader (DEFAULT ON)
# ---------------------------------------------------------------------------
export SGLANG_SM70_FAST_PACK=${SGLANG_SM70_FAST_PACK:-1}
export SGLANG_SM70_V100W_THREADS=${SGLANG_SM70_V100W_THREADS:-4}
if [[ "$SGLANG_SM70_FAST_PACK" == "1" ]]; then
  q4_pack_dir=$(_pick_writable_dir \
    "${SGLANG_SM70_FAST_PACK_DIR:-}" \
    "$q4_hf_home/v100w-packs" \
    "$q4_cache_dir/v100w-packs")
  export SGLANG_SM70_FAST_PACK_DIR="$q4_pack_dir"
fi
unset SGLANG_SPEC_PROBE_DIR SGLANG_SPEC_PROBE_ON_PROFILE SGLANG_SPEC_PROBE_ROUNDS

cmd=(
  "$q4_py" -m sglang.launch_server
  --trust-remote-code
  --model-path "$q4_model"
  --served-model-name "$q4_served_name"
  --dtype float16
  --attention-backend tilelang_fa_v100
  --linear-attn-prefill-backend tilelang
  --linear-attn-decode-backend triton
  --kv-cache-dtype "$q4_kv_cache_dtype"
  --tensor-parallel-size "$q4_tp"
  --host "$q4_host"
  --port "$q4_port"
  --mem-fraction-static "$q4_mem_fraction"
  --context-length "$q4_context_len"
  --max-running-requests "$q4_max_reqs"
  --max-mamba-cache-size "$q4_max_mamba"
  --chunked-prefill-size "${CHUNKED_PREFILL_SIZE:-8192}"
  --max-prefill-tokens "${MAX_PREFILL_TOKENS:-8192}"
  --cuda-graph-bs "${q4_graph_bs[@]}"
  --mamba-scheduler-strategy extra_buffer
  --mamba-full-memory-ratio 0.2
)

if (( ${#q4_pcie_flags[@]} )); then
  cmd+=("${q4_pcie_flags[@]}")
fi

if [[ "$q4_reasoning_parser" != "none" && "$q4_reasoning_parser" != "0" ]]; then
  cmd+=(--reasoning-parser "$q4_reasoning_parser")
fi
if [[ "$q4_tool_call_parser" != "none" && "$q4_tool_call_parser" != "0" ]]; then
  cmd+=(--tool-call-parser "$q4_tool_call_parser")
fi
if [[ "$q4_multimodal" == "1" ]]; then
  cmd+=(--enable-multimodal --mm-attention-backend fa2_v100)
fi

# ---------------------------------------------------------------------------
# 7. Hierarchical pinned Host RAM KV + Mamba + PLE + DFlash2 offload
#    DEFAULT ON for ALL profiles (giving 1M+ KV capacity everywhere!),
#    auto-sized safely from /proc/meminfo so it never OOMs or fails host>gpu check.
# ---------------------------------------------------------------------------
q4_hicache=${HICACHE:-1}
if [[ "$q4_hicache" == "1" ]]; then
  q4_hc_size=${HICACHE_SIZE:-}
  if [[ -z "$q4_hc_size" ]]; then
    q4_avail_gb=$(awk '/MemAvailable:/ {printf "%d", $2/1048576}' /proc/meminfo 2>/dev/null || echo 0)
    # Reserve OS + pinned PLE table (4.77 GiB/rank): 16 + 5*tp GiB
    q4_reserve_gb=$(( 16 + 5 * q4_tp ))
    q4_budget_gb=$(( q4_avail_gb - q4_reserve_gb ))
    # Target KV = 1.0x H, Mamba host pool = 1.0x H, DFlash2 draft KV = 0.25x H -> 2.35x with DFlash2, 2.10x without
    if [[ "$q4_spec" == "dflash2" || "$q4_spec" == "dflash" ]]; then
      q4_hc_mult=235
    else
      q4_hc_mult=210
    fi
    # Minimum H so host_kv_tokens > device_kv_tokens (required by SGLang HiCache protocol)
    q4_target_hc=16
    if [[ "$q4_base_profile" == "4x32" && "$q4_variant" == "fp8" && ( "$q4_spec" == "none" || "$q4_spec" == "0" ) ]]; then
      q4_min_hc=18
      q4_target_hc=20
    elif [[ "$q4_base_profile" == "4x32" && "$q4_variant" == "fp8" ]]; then
      q4_min_hc=12
    elif [[ "$q4_base_profile" == "4x32" ]]; then
      q4_min_hc=10
    elif [[ "$q4_base_profile" == "2x32" ]]; then
      q4_min_hc=6
    else
      q4_min_hc=4
    fi
    q4_per_rank=$(( q4_budget_gb * 100 / (q4_tp * q4_hc_mult) ))
    if (( q4_per_rank >= q4_target_hc )); then
      q4_hc_size=$q4_target_hc
    elif (( q4_per_rank >= q4_min_hc )); then
      q4_hc_size=$q4_per_rank
    else
      q4_hc_size=0
      echo "[qwen4] WARNING: Host RAM free (${q4_avail_gb} GiB) cannot exceed GPU KV pool (need >=${q4_min_hc} GiB/rank); disabling HiCache automatically." >&2
    fi
  fi
  if (( q4_hc_size > 0 )); then
    echo "[qwen4] HiCache pinned Host RAM offload ON: --hicache-size ${q4_hc_size} GiB/rank (~$(( q4_hc_size * 97656 )) host KV tokens, ${HICACHE_WRITE_POLICY:-write_back})"
    cmd+=(
      --enable-hierarchical-cache
      --hicache-size "$q4_hc_size"
      --hicache-write-policy "${HICACHE_WRITE_POLICY:-write_back}"
    )
  fi
fi

case "$q4_spec" in
  dflash2|dflash)
    cmd+=(
      --speculative-algorithm DFLASH
      --speculative-draft-model-path "$q4_draft_model"
      --speculative-dflash-block-size "${DFLASH_BLOCK_SIZE:-4}"
    )
    ;;
  mtp|eagle)
    cmd+=(
      --speculative-algorithm EAGLE
      --speculative-draft-model-path "$q4_model"
      --speculative-num-steps "${MTP_STEPS:-3}"
      --speculative-eagle-topk 1
      --speculative-num-draft-tokens "${MTP_DRAFT_TOKENS:-4}"
    )
    ;;
  none|0)
    ;;
  *)
    echo "Unknown QWEN4_SPEC: $q4_spec (expected dflash2 | mtp | none)" >&2
    exit 2
    ;;
esac

if (( ${#q4_extra_args[@]} )); then
  cmd+=("${q4_extra_args[@]}")
fi

echo "[qwen4] Launching ${q4_served_name} on http://${q4_host}:${q4_port}/v1 (spec=${q4_spec}, ctx=${q4_context_len}, reasoning=${q4_reasoning_parser}, tools=${q4_tool_call_parser}, mm=${q4_multimodal}, v100w=${SGLANG_SM70_FAST_PACK})"
exec "${cmd[@]}"
