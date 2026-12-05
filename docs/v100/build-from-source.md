# Building SGLang-V100 (SM70) From Source

This guide covers building the full `sglang-V100` (`v5.7`) SM70 stack from source on Linux — either **natively on the host** (no Docker) or by **building the Docker image yourself**.

If you just want to run models immediately without compiling anything, use the pre-compiled Docker image in the [Quick Start](../../README.md#quick-start--pull-the-docker-image-and-play-no-repo-needed) instead.

---

## Hardware & Software Prerequisites

| Requirement | Details |
| :--- | :--- |
| **GPUs** | NVIDIA Tesla V100 (SM70, Volta) — `4×32 GB`, `2×32 GB`, `4×16 GB`, `2×16 GB`, or `1×32 GB` (NVLink or PCIe) |
| **OS** | Ubuntu 22.04 / 24.04 x86_64 (or equivalent Linux distro with `g++-12`) |
| **NVIDIA Driver** | Driver supporting **CUDA 12.8** (`>= 535` with compat or `>= 570` native) |
| **CUDA Toolkit** | **CUDA 12.8** (`/usr/local/cuda-12.8`, installed automatically by `install_v100.sh` on Ubuntu) |
| **Host Compilers** | `g++-12`, `cmake`, `ninja-build`, `protobuf-compiler`, and **Rust (`cargo` / `rustc`)** for `rust/sglang-grpc` |
| **Python** | Python **3.12** (PyTorch `2.9.1+cu128`, `transformers==5.8.1`, `tilelang==0.1.8`) |
| **RAM / Disk** | `>= 32 GB` RAM recommended for parallel CUDA builds (`MAX_JOBS` scales safely); `~30 GB` build scratch + `~65–125 GB` for model weights & optional `.v100w` packs |

---

## Option A: Native Host Build (Bare Metal / Conda, No Docker)

### 1. Clone the repository

```bash
git clone https://github.com/haohervchb/sglang-V100.git "$HOME/sglang-V100"
cd "$HOME/sglang-V100"
```

### 2. Install system packages and Rust

`python/pyproject.toml` builds the in-tree `sglang-grpc` Rust extension via `setuptools-rust`, and `install_v100.sh` needs `g++-12`, `cmake`, `ninja`, and `protoc`:

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential ca-certificates cmake curl ffmpeg git g++-12 \
  libnuma-dev ninja-build patch pkg-config protobuf-compiler wget

# Install Rust (needed for rust/sglang-grpc)
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal
  source "$HOME/.cargo/env"
fi
```

### 3. Run the core SM70 installer (`scripts/install_v100.sh`)

```bash
bash "$HOME/sglang-V100/scripts/install_v100.sh"
conda activate sglang-v100
```

What `install_v100.sh` builds automatically (all pinned to validated revisions):
1. Installs **CUDA Toolkit 12.8** (`/usr/local/cuda-12.8`) if missing, and creates the `sglang-v100` Conda environment (`python=3.12`).
2. Installs **PyTorch `2.9.1+cu128`**, `torchvision==0.24.1`, `torchaudio==0.24.1`, `tilelang==0.1.8`, `cuda-tile==1.5.0`, `grpcio==1.81.1`, `protobuf==6.33.6`, and editable `sglang` (`python[diffusion-v100]`, including `transformers==5.8.1`).
3. Clones and applies `patches/flashinfer-sm70.patch` to **FlashInfer SM70** (`haohervchb/flashinfer@c3c40a7b`) and installs it editable.
4. Builds the **SM70 TurboMind adapter** (`scripts/build_sm70_turbomind.py`) against sparse `1CatAI/1Cat-vLLM@6ada86ed` + `NVIDIA/cutlass@da5e086d`.
5. Builds lean SM70-only **`sglang-kernel`** (`-DSGL_KERNEL_V100_ONLY=ON`) and pins **`nvidia-nccl-cu12==2.27.5`** (preventing `nvidia-nccl-cu13` conflicts with PyTorch 2.9.1).
6. Builds **V100 Marlin GPTQ/AWQ** dense & MoE kernels (`scripts/setup_v100_marlin.sh` against `zhinianqin/marlin_v100@6d72a499` + `NVIDIA/cutlass@v4.2.1`).
7. Runs `scripts/smoke_v100.sh` to verify SM70 kernels and precompile first-chat sampling.

> **RAM tip:** `install_v100.sh` automatically caps `MAX_JOBS` from `/proc/meminfo` so parallel `nvcc` processes do not OOM. On tight-RAM hosts you can override explicitly:
> ```bash
> MAX_JOBS=2 NVCC_THREADS=1 bash "$HOME/sglang-V100/scripts/install_v100.sh"
> ```

### 4. Build the two `v5.7` native attention extensions (Grouped-QSA + Vision)

These two native SM70 libraries are required for full `v5.7` speed on **Qwen4-35B-A3B**, **Inkling-2-Mini**, and **Qwen3.8 Flash Next** (multimodal vision):

```bash
conda activate sglang-v100
cd "$HOME/sglang-V100"
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export CUDAHOSTCXX=/usr/bin/g++-12
export TORCH_CUDA_ARCH_LIST=7.0
DEPS_ROOT="${SGLANG_V100_DEPS_DIR:-$HOME/.cache/sglang-v100-sources}"

# 4a. Grouped Page4 QSA + Volta hmma.884 (_sm70_grouped_qsa_v100.so)
git clone --filter=blob:none --sparse --no-checkout \
  https://github.com/1CatAI/1Cat-vLLM.git "$DEPS_ROOT/qwen38-grouped-qsa"
git -C "$DEPS_ROOT/qwen38-grouped-qsa" sparse-checkout set flash-attention-v100
git -C "$DEPS_ROOT/qwen38-grouped-qsa" checkout --detach d8f42b391af06410ab01bb71657ededf7dce7799
python scripts/setup_v100_grouped_qsa.py \
  --source "$DEPS_ROOT/qwen38-grouped-qsa/flash-attention-v100" \
  --build-dir "$DEPS_ROOT/qwen38-grouped-qsa-build"

# 4b. Bidirectional Vision FlashAttention (flash_attn_v100 for --mm-attention-backend fa2_v100)
# Optional if you only run text-only (MULTIMODAL=0) or Triton vision (--mm-attention-backend triton_attn).
git clone https://github.com/ai-bond/flash-attention-v100.git "$DEPS_ROOT/qwen38-vision"
git -C "$DEPS_ROOT/qwen38-vision" checkout --detach d89800edf608d85744f3ab6188be5fd0736acf39
git -C "$DEPS_ROOT/qwen38-vision" apply \
  "$PWD/python/sglang/jit_kernel/third_party/flash_v100/vision_host_compat.patch"
MAX_JOBS=2 NVCC_THREADS=2 python -m pip install --no-deps --no-build-isolation \
  "$DEPS_ROOT/qwen38-vision"
```

*(Building on a headless/GPU-less build machine? Also apply `python/sglang/jit_kernel/third_party/flash_v100/vision_container_build.patch` before `pip install` so `setup.py` does not require a live GPU at compile time.)*

### 5. Pre-compile the 12 in-tree SM70 CUDA/C++ extensions (optional but recommended)

The host serving scripts automatically JIT-compile the in-tree SM70 C++/CUDA extensions on first startup and cache them under `~/.cache/sglang-v100/<model>/`. If you want them all compiled and verified up front (shared across every model launcher via `/opt/sglang-v100-prebuilt`):

```bash
sudo mkdir -p /opt/sglang-v100-prebuilt && sudo chown -R "$USER:$USER" /opt/sglang-v100-prebuilt

SGLANG_SM70_PREBUILD=1 MAX_JOBS=4 NVCC_THREADS=2 \
SGLANG_SM70_V100W_BUILD_DIR=/opt/sglang-v100-prebuilt/v100w \
SGLANG_SM70_NV2_BUILD_DIR=/opt/sglang-v100-prebuilt/nv2 \
SGLANG_SM70_GDN_BUILD_DIR=/opt/sglang-v100-prebuilt/gdn \
SGLANG_SM70_W8A16_BUILD_DIR=/opt/sglang-v100-prebuilt/w8a16 \
SGLANG_SM70_FP16_MOE_BUILD_DIR=/opt/sglang-v100-prebuilt/fp16_moe \
SGLANG_SM70_FP8_MOE_BUILD_DIR=/opt/sglang-v100-prebuilt/fp8_moe \
SGLANG_SM70_GROUPED_QSA_HMMA_BUILD_DIR=/opt/sglang-v100-prebuilt/grouped_qsa_hmma \
SGLANG_V100_NVFP4_MOE_BUILD_DIR=/opt/sglang-v100-prebuilt/nvfp4_moe \
SGLANG_SM70_INKLING2_BUILD_DIR=/opt/sglang-v100-prebuilt/inkling2 \
SGLANG_SM70_INKLING2_MOE_BUILD_DIR=/opt/sglang-v100-prebuilt/inkling2_moe \
SGLANG_V100_DECODE_CUDA_BUILD_DIR=/opt/sglang-v100-prebuilt/longctx_decode \
python - <<PY
import torch, flash_attn_v100
from sglang.srt.layers.attention.tilelang_fa_v100._grouped_qsa import load_grouped_qsa_ops
ops = load_grouped_qsa_ops()
assert ops.sglang_masked_sparse_kv and getattr(ops, "sglang_sm70_hmma_page4", False)

from sglang.jit_kernel import (
    sm70_v100w_loader, sm70_nv2_p2p, sm70_gdn_decode, sm70_w8a16_dense,
    sm70_fp16_moe_v100, sm70_fp8_moe, sm70_grouped_qsa_hmma,
    sm70_nvfp4_moe_decode, sm70_nvfp4_moe_prefill,
    sm70_inkling2_ops, sm70_inkling2_moe,
)
from sglang.srt.layers.attention.tilelang_fa_v100 import _decode_cuda

for label, fn in [
    ("v100w_loader", sm70_v100w_loader._load_ext),
    ("nv2_p2p", sm70_nv2_p2p._load_ext),
    ("gdn_decode", sm70_gdn_decode._load_ext),
    ("w8a16_dense", sm70_w8a16_dense._load_ext),
    ("fp16_moe_v100", sm70_fp16_moe_v100._load_ext),
    ("fp8_moe", sm70_fp8_moe.load_fp8_moe_ext),
    ("grouped_qsa_hmma", sm70_grouped_qsa_hmma.load_ext),
    ("nvfp4_moe_decode", sm70_nvfp4_moe_decode._load_sm70_nvfp4_moe_decode_ops),
    ("nvfp4_moe_prefill", sm70_nvfp4_moe_prefill._load_extension),
    ("inkling2_ops", sm70_inkling2_ops._load_ext),
    ("inkling2_moe", sm70_inkling2_moe.load_moe_ext),
    ("longctx_decode", _decode_cuda._load_sm70_cuda_decode_ops),
]:
    print(f"Building {label}...", flush=True)
    assert fn() is not None, f"Failed: {label}"
print("All 12 SM70 C++/CUDA extensions built & verified!")
PY
```

### 6. Enable pinned memory (`memlock`) and launch on the host

For Host RAM HiCache offload on bare metal, make sure your shell allows unlimited locked memory (`ulimit -l` should print `unlimited`; if it prints `8192` or `65536`, add `* soft memlock unlimited` and `* hard memlock unlimited` to `/etc/security/limits.conf` and re-login).

Validate and launch:

```bash
conda activate sglang-v100
cd "$HOME/sglang-V100"

# Sanity-check SM70 kernels
bash scripts/smoke_v100.sh

# Serve Qwen4-35B-A3B-FP8 (auto-detects 4x32/2x32/4x16 + NVLink/PCIe, downloads weights automatically)
bash scripts/serve_qwen4_35b_a3b_v100.sh --port 8082

# Or serve Inkling-2-Mini / Qwen3.8 Flash Next:
# bash scripts/serve_inkling2_mini_v100.sh --profile nvlink-4x32
# bash scripts/serve_qwen38.sh
```

> **Using `venv` / `uv` instead of Conda?** Create a Python 3.12 virtualenv and run the same sequence from `docker/v100.Dockerfile` (lines 43–175): install `torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128`, install `python/pyproject.toml` dependencies (excluding `flashinfer-python` and `sglang-kernel`), build FlashInfer SM70, TurboMind SM70, `sgl-kernel` (`-DSGL_KERNEL_V100_ONLY=ON`), `nvidia-nccl-cu12==2.27.5`, Marlin V100, and editable `python/`, then run Step 4 above.

---

## Option B: Build the Docker Image From Source

**Important:** BuildKit (`DOCKER_BUILDKIT=1`) is **required** (both Dockerfiles use BuildKit cache mounts and heredoc `RUN` blocks).

### 1. Build the base SM70 stack completely from scratch (`nvidia/cuda:12.8.1-devel-ubuntu24.04`)

This compiles PyTorch deps, FlashInfer SM70, TurboMind SM70, `sglang-kernel`, Marlin V100, and Rust `sglang-grpc` from scratch without pulling any prebuilt `sglang-v100` base image:

```bash
cd "$HOME/sglang-V100"
DOCKER_BUILDKIT=1 docker build --network=host \
  -f docker/v100.Dockerfile \
  -t sglang-v100-base:local .
```

### 2. Build the full `v5.7` serving image (with Grouped-QSA, Vision `flash_attn_v100`, and all 12 pre-compiled SM70 extensions)

To build quickly on top of the validated native base layer:

```bash
cd "$HOME/sglang-V100"
DOCKER_BUILDKIT=1 docker build --network=host \
  --build-arg "SGLANG_SOURCE_REVISION=$(git rev-parse --short HEAD)" \
  -f docker/v100-qwen38-flash-next-v5.Dockerfile \
  -t sglang-v100:local .
```

To build **100% from scratch with zero prebuilt `sglang-v100` base image**, replace the `FROM ...` line in `docker/v100-qwen38-flash-next-v5.Dockerfile` with `FROM sglang-v100-base:local` (from Step 1 above) and run the same `DOCKER_BUILDKIT=1 docker build` command.

Then launch your locally built image with the standalone launcher:

```bash
QWEN4_IMAGE=sglang-v100:local bash scripts/qwen4_35b.sh recreate --port 8082
```

---

## Troubleshooting

- **`nvcc` fails with unsupported GCC version:** CUDA 12.8 requires GCC 12 or earlier. Make sure `g++-12` is installed and export `CUDAHOSTCXX=/usr/bin/g++-12` and `CXX=/usr/bin/g++-12`.
- **OOM killed while compiling `sgl-kernel` or `flash_attn_v100`:** Lower parallelism with `MAX_JOBS=2 NVCC_THREADS=1` (each `nvcc` template translation unit can use 3–4 GB of RAM).
- **`ImportError` or NCCL symbol mismatch with PyTorch 2.9.1:** `pip` sometimes pulls `nvidia-nccl-cu13`. Fix with:
  ```bash
  python -m pip uninstall -y nvidia-nccl-cu13
  python -m pip install --force-reinstall --no-deps nvidia-nccl-cu12==2.27.5
  ```
- **Missing `cargo` or `protoc` when installing `python/`:** Install Rust (`rustup`) and `protobuf-compiler`, then re-run `python -m pip install --no-deps --no-build-isolation -e ./python`.
- **`ulimit -l (memlock) too low for pinned HiCache` on bare metal:** Increase `memlock` to `unlimited` in `/etc/security/limits.conf` (in Docker, `qwen4_35b.sh` passes `--ulimit memlock=-1` automatically).
- **Stale `common_ops*.so` after rebuilding `sgl-kernel`:** Delete old binaries from `sgl-kernel/python/sgl_kernel` and `site-packages/sgl_kernel` before re-running `pip install --no-deps --no-build-isolation ./sgl-kernel` (handled automatically by `scripts/install_v100.sh`).
