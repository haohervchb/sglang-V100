# SGLang-V100 v7 Release Image (incremental layer on v6)
# Adds NemoChonk-Nano-95B-A7B:
#   - Pre-compiled standalone zero-Python C++20/CUDA SM70 engine (/opt/nemochonk/nemochonk_server, 100% STACK:0 LOCAL:0)
#   - Pre-compiled SGLang SM70 PyTorch JIT extensions (sm70_mxfp4_moe, sm70_nemochonk_ops, updated nv2/w8a16/longctx/host_kv)
#   - Isolated mistral-common==2.0.0rc1 overlay (/opt/extra-py) preserving existing Qwen4/Inkling2/Qwen3.8 v6 stack 100%
#   - Repo-free Docker launcher at /usr/local/bin/nemochonk.sh
# License: MITNC-1.0 (see /opt/sglang/LICENSE).

ARG BASE_IMAGE=geesegeesegeese/sglang-v100:v6
FROM ${BASE_IMAGE}

ENV SGLANG_SM70_NEMOCHONK_OPS_BUILD_DIR=/opt/sglang-v100-prebuilt/nemochonk_ops \
    SGLANG_SM70_MXFP4_MOE_BUILD_DIR=/opt/sglang-v100-prebuilt/mxfp4_moe

# 1. Sync latest sglang-V100 Python/CUDA sources, standalone C++20/CUDA engine, launchers, docs & MITNC-1.0 LICENSE
COPY LICENSE LICENSE-APACHE README.md /opt/sglang/
COPY python/sglang /opt/sglang/python/sglang
COPY engines/nemochonk_v100 /opt/sglang/engines/nemochonk_v100
COPY scripts/ /opt/sglang/scripts/
COPY docs/v100 /opt/sglang/docs/v100

# 2. Build standalone zero-Python C++20/CUDA NemoChonk-95B engine with CUDA 12.8 (verify 100% STACK:0 LOCAL:0 + unit tests!)
RUN set -eu \
    && mkdir -p /opt/nemochonk \
    && cmake -S /opt/sglang/engines/nemochonk_v100 -B /tmp/nc-build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
        -DCMAKE_CXX_COMPILER=/usr/bin/g++-12 \
    && cmake --build /tmp/nc-build -j"$(nproc)" \
    && if cuobjdump --dump-resource-usage /tmp/nc-build/nemochonk_server | grep -E "STACK:[1-9]|LOCAL:[1-9]" -B1; then \
         echo "ERROR: non-zero spill in nemochonk_server!"; exit 1; \
       fi \
    && /tmp/nc-build/test_guided_and_guards \
    && cp /tmp/nc-build/nemochonk_server /tmp/nc-build/libtekken.so /tmp/nc-build/test_guided_and_guards /opt/nemochonk/ \
    && rm -rf /tmp/nc-build

# 3. Install mistral-common==2.0.0rc1 (--no-deps) into isolated /opt/extra-py for SGLang NemoChonk (leaves /opt/venv untouched!)
RUN mkdir -p /opt/extra-py \
    && /opt/venv/bin/pip install --no-cache-dir --no-deps --target /opt/extra-py "mistral-common==2.0.0rc1"

# 4. Pre-compile new & updated SGLang SM70 PyTorch JIT extensions into /opt/sglang-v100-prebuilt
RUN python -m compileall -q /opt/sglang/python/sglang \
    && SGLANG_SM70_PREBUILD=1 MAX_JOBS=4 NVCC_THREADS=2 python - <<'PY'
from sglang.jit_kernel import (
    sm70_mxfp4_moe,
    sm70_nemochonk_ops,
    sm70_nv2_p2p,
    sm70_w8a16_dense,
    sm70_qsa_host_kv,
)
from sglang.srt.layers.attention.tilelang_fa_v100 import _decode_cuda

for label, fn in [
    ("mxfp4_moe", sm70_mxfp4_moe.load_mxfp4_moe_ext),
    ("nemochonk_ops", sm70_nemochonk_ops.load_nemochonk_ops_ext),
    ("nv2_p2p", sm70_nv2_p2p._load_ext),
    ("w8a16_dense", sm70_w8a16_dense._load_ext),
    ("longctx_decode", _decode_cuda._load_sm70_cuda_decode_ops),
    ("qsa_host_kv", sm70_qsa_host_kv.load_host_kv_ext),
]:
    print(f"Prebuilding {label}...", flush=True)
    ext = fn()
    assert ext is not None, f"Failed to prebuild {label}"
print("All v7 SM70 JIT extensions prebuilt cleanly!", flush=True)
PY

# 5. Expose all launchers & binary in /usr/local/bin for zero-repo Docker extraction
RUN chmod +x /opt/sglang/scripts/*.sh \
    && ln -sf /opt/sglang/scripts/nemochonk.sh /usr/local/bin/nemochonk.sh \
    && ln -sf /opt/sglang/scripts/nemochonk_cpp.sh /usr/local/bin/nemochonk_cpp.sh \
    && ln -sf /opt/sglang/scripts/nemochonk_95b.sh /usr/local/bin/nemochonk_95b.sh \
    && ln -sf /opt/sglang/scripts/qwen4_35b.sh /usr/local/bin/qwen4_35b.sh \
    && ln -sf /opt/sglang/scripts/inkling2.sh /usr/local/bin/inkling2.sh \
    && ln -sf /opt/sglang/scripts/qwen38.sh /usr/local/bin/qwen38.sh \
    && ln -sf /opt/nemochonk/nemochonk_server /usr/local/bin/nemochonk_server
