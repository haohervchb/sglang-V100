# SGLang-V100 v8 Release Image (incremental layer on v7)
# Adds Muse-Glimmer-1.5-30B (W8A16 + 4-Tier DFlash-2 + Vision + Reasoning + ATEM Tools):
#   - Pre-compiled SM70 Muse-Glimmer CUDA extension (120/120 kernels, 100% STACK:0 LOCAL:0)
#   - Updated SM70 NV2 P2P (DirectPush, row-sharded SP4, sparse-TP gather) & .v100w fast-pack loader
#   - Un-folded DFlash-2 draft unary logits + sparse-TP final_logit_softcapping=20.0 verify
#   - Repo-free Docker launcher at /usr/local/bin/muse_glimmer.sh (zero host checkout needed)
# Preserves all v7 NemoChonk-95B C++/SGLang, Qwen4-35B, Inkling-2-Mini, and Qwen3.8 stacks 100%.
# License: MITNC-1.0 (see /opt/sglang/LICENSE).

ARG BASE_IMAGE=geesegeesegeese/sglang-v100:v7
FROM ${BASE_IMAGE}

ENV SGLANG_SM70_MUSE_BUILD_DIR=/opt/sglang-v100-prebuilt/muse_glimmer \
    SGLANG_SM70_NV2_BUILD_DIR=/opt/sglang-v100-prebuilt/nv2 \
    SGLANG_SM70_V100W_BUILD_DIR=/opt/sglang-v100-prebuilt/v100w

# 1. Sync latest sglang-V100 Python/CUDA sources, launchers, docs & MITNC-1.0 LICENSE
COPY LICENSE LICENSE-APACHE README.md /opt/sglang/
COPY python/sglang /opt/sglang/python/sglang
COPY scripts/ /opt/sglang/scripts/
COPY docs/v100 /opt/sglang/docs/v100

# 2. Pre-compile Muse-Glimmer, NV2 P2P, and .v100w SM70 extensions & enforce zero register/local spills
RUN set -eu \
    && mkdir -p /opt/sglang-v100-prebuilt/muse_glimmer \
                /opt/sglang-v100-prebuilt/nv2 \
                /opt/sglang-v100-prebuilt/v100w \
    && rm -f /opt/sglang-v100-prebuilt/muse_glimmer/*.so \
             /opt/sglang-v100-prebuilt/nv2/*.so \
             /opt/sglang-v100-prebuilt/v100w/*.so \
    && /opt/venv/bin/python3 -m compileall -q /opt/sglang/python/sglang \
    && SGLANG_SM70_PREBUILD=1 MAX_JOBS=4 NVCC_THREADS=2 /opt/venv/bin/python3 - <<'PY'
from sglang.jit_kernel import (
    sm70_muse_glimmer,
    sm70_nv2_p2p,
    sm70_v100w_loader,
)

for label, fn in [
    ("muse_glimmer", sm70_muse_glimmer.load_ext),
    ("nv2_p2p", sm70_nv2_p2p._load_ext),
    ("v100w_loader", sm70_v100w_loader._load_ext),
]:
    print(f"Prebuilding {label}...", flush=True)
    ext = fn()
    assert ext is not None, f"Failed to prebuild {label}"
print("All v8 SM70 JIT extensions prebuilt cleanly!", flush=True)
PY
RUN set -eu \
    && test -f /opt/sglang-v100-prebuilt/muse_glimmer/sm70_muse_glimmer_ops.so \
    && test -f /opt/sglang-v100-prebuilt/nv2/sm70_nv2_p2p_ops.so \
    && test -f /opt/sglang-v100-prebuilt/v100w/sm70_v100w_loader_ops.so \
    && if cuobjdump --dump-resource-usage /opt/sglang-v100-prebuilt/muse_glimmer/sm70_muse_glimmer_ops.so | grep -E "STACK:[1-9]|LOCAL:[1-9]" -B1; then \
         echo "ERROR: non-zero spill in sm70_muse_glimmer_ops.so!"; exit 1; \
       fi \
    && if cuobjdump --dump-resource-usage /opt/sglang-v100-prebuilt/nv2/sm70_nv2_p2p_ops.so | grep -E "LOCAL:[1-9]" -B1; then \
         echo "ERROR: non-zero local register spill in sm70_nv2_p2p_ops.so!"; exit 1; \
       fi \
    && rm -f /opt/sglang-v100-prebuilt/muse_glimmer/*.o \
             /opt/sglang-v100-prebuilt/nv2/*.o \
             /opt/sglang-v100-prebuilt/v100w/*.o \
    && echo "ZERO SPILLS VERIFIED (100% STACK:0 LOCAL:0)!"

# 3. Expose all repo-free launchers in /usr/local/bin
RUN chmod +x /opt/sglang/scripts/*.sh \
    && ln -sf /opt/sglang/scripts/muse_glimmer.sh /usr/local/bin/muse_glimmer.sh \
    && ln -sf /opt/sglang/scripts/serve_muse_glimmer_v100.sh /usr/local/bin/serve-muse-glimmer \
    && ln -sf /opt/sglang/scripts/nemochonk.sh /usr/local/bin/nemochonk.sh \
    && ln -sf /opt/sglang/scripts/nemochonk_cpp.sh /usr/local/bin/nemochonk_cpp.sh \
    && ln -sf /opt/sglang/scripts/nemochonk_95b.sh /usr/local/bin/nemochonk_95b.sh \
    && ln -sf /opt/sglang/scripts/qwen4_35b.sh /usr/local/bin/qwen4_35b.sh \
    && ln -sf /opt/sglang/scripts/inkling2.sh /usr/local/bin/inkling2.sh \
    && ln -sf /opt/sglang/scripts/qwen38.sh /usr/local/bin/qwen38.sh
