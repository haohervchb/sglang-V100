# syntax=docker/dockerfile:1.7
# Validated V100 SM70 v6 profile (Qwen4-35B-A3B FP8/BF16 + DFlash2, Inkling-2-Mini, Qwen3.8-Flash-Next), built atop the native SM70 stack from v4.
FROM geesegeesegeese/sglang-v100:v100-qwen38-flash-next-v4@sha256:9aa44672321e21e38e6727a218cd67710e683c195fc2fc713f482e85e2d61735

ENV SGLANG_PYTHON=/opt/venv/bin/python \
    PORT=8082 \
    HOST=0.0.0.0 \
    CUDA_VISIBLE_DEVICES=0,1,2,3 \
    PYTHONUNBUFFERED=1 \
    MAX_JOBS=2 \
    NVCC_THREADS=2 \
    CXX=/usr/bin/g++-12 \
    TORCH_CUDA_ARCH_LIST=7.0 \
    SGLANG_SM70_MTP_LOCAL_TOP1=1 \
    SGLANG_SM70_HC_COMBINE_NORM=1 \
    SGLANG_SM70_AR_PUSH16=0 \
    SGLANG_SM70_FAST_PACK=1 \
    SGLANG_MM_PREPROCESS_ON_CPU=1 \
    TVM_FFI_CACHE_DIR=/root/sglang-v100-jit/tvm-ffi \
    TORCH_EXTENSIONS_DIR=/root/sglang-v100-jit/torch_extensions \
    SGLANG_V100_NVFP4_MOE_BUILD_DIR=/opt/sglang-v100-prebuilt/nvfp4_moe \
    SGLANG_V100_DECODE_CUDA_BUILD_DIR=/opt/sglang-v100-prebuilt/longctx_decode \
    SGLANG_SM70_NV2_BUILD_DIR=/opt/sglang-v100-prebuilt/nv2 \
    SGLANG_SM70_GDN_BUILD_DIR=/opt/sglang-v100-prebuilt/gdn \
    SGLANG_SM70_W8A16_BUILD_DIR=/opt/sglang-v100-prebuilt/w8a16 \
    SGLANG_SM70_V100W_BUILD_DIR=/opt/sglang-v100-prebuilt/v100w \
    SGLANG_SM70_FP16_MOE_BUILD_DIR=/opt/sglang-v100-prebuilt/fp16_moe \
    SGLANG_SM70_FP8_MOE_BUILD_DIR=/opt/sglang-v100-prebuilt/fp8_moe \
    SGLANG_SM70_GROUPED_QSA_HMMA_BUILD_DIR=/opt/sglang-v100-prebuilt/grouped_qsa_hmma \
    SGLANG_SM70_FP8_MOE=1 \
    SGLANG_SM70_FP16_MOE_NATIVE=1 \
    SGLANG_SM70_INKLING2_BUILD_DIR=/opt/sglang-v100-prebuilt/inkling2 \
    SGLANG_SM70_INKLING2_MOE_BUILD_DIR=/opt/sglang-v100-prebuilt/inkling2_moe \
    SGLANG_SM70_QSA_HOST_KV_BUILD_DIR=/opt/sglang-v100-prebuilt/host_kv \
    SGLANG_SM70_INKLING2_W8A16=1 \
    SGLANG_SM70_INKLING2_FP16_BLOCKS=1

# Build the patched grouped-QSA dependency (including Volta hmma.884 Page4 QSA)
# inside the image against its Torch ABI. Host shared libraries are excluded.
COPY scripts/setup_v100_grouped_qsa.py /opt/sglang/scripts/
COPY python/sglang/jit_kernel/csrc/sm70_grouped_qsa_hmma.cu \
     /opt/sglang/python/sglang/jit_kernel/csrc/
COPY python/sglang/jit_kernel/third_party/flash_v100/grouped_masked_kv.patch \
     python/sglang/jit_kernel/third_party/flash_v100/vision_host_compat.patch \
     python/sglang/jit_kernel/third_party/flash_v100/vision_container_build.patch \
     /opt/sglang/python/sglang/jit_kernel/third_party/flash_v100/
RUN git clone --filter=blob:none --sparse --no-checkout \
      https://github.com/1CatAI/1Cat-vLLM.git /opt/deps/qwen38-grouped-qsa \
    && git -C /opt/deps/qwen38-grouped-qsa sparse-checkout set flash-attention-v100 \
    && git -C /opt/deps/qwen38-grouped-qsa checkout --detach d8f42b391af06410ab01bb71657ededf7dce7799 \
    && python /opt/sglang/scripts/setup_v100_grouped_qsa.py \
      --source /opt/deps/qwen38-grouped-qsa/flash-attention-v100 \
      --build-dir /opt/deps/qwen38-grouped-qsa-build

# The same bidirectional vision kernels as the validated host profile. The
# container-build patch removes only the build-time requirement for a live GPU.
RUN git clone https://github.com/ai-bond/flash-attention-v100.git /opt/deps/qwen38-vision \
    && git -C /opt/deps/qwen38-vision checkout --detach d89800edf608d85744f3ab6188be5fd0736acf39 \
    && git -C /opt/deps/qwen38-vision apply \
      /opt/sglang/python/sglang/jit_kernel/third_party/flash_v100/vision_host_compat.patch \
    && git -C /opt/deps/qwen38-vision apply \
      /opt/sglang/python/sglang/jit_kernel/third_party/flash_v100/vision_container_build.patch \
    && MAX_JOBS=4 python -m pip install --no-deps --no-build-isolation /opt/deps/qwen38-vision

# Preserve the native libraries inherited/built above, and remove stale Python
# files before installing the current source tree.
RUN find /opt/sglang/python/sglang -type f ! -name '*.so' -delete
COPY python/sglang /opt/sglang/python/sglang

# Pre-compile all SM70 C++/CUDA extensions (.v100w instant loader, NV2 P2P,
# GDN decode, W8A16 dense, NVFP4 MoE decode/prefill, long-context QSA decode)
# inside the image so repo-free Docker users pay zero nvcc/g++ compile time.
RUN python -m compileall -q /opt/sglang/python/sglang \
    && SGLANG_SM70_PREBUILD=1 MAX_JOBS=4 NVCC_THREADS=2 python - <<'PY'
import torch, flash_attn_v100
from sglang.srt.layers.attention.tilelang_fa_v100._grouped_qsa import load_grouped_qsa_ops
ops = load_grouped_qsa_ops()
assert ops.sglang_masked_sparse_kv and getattr(ops, "sglang_sm70_hmma_page4", False)

from sglang.jit_kernel import (
    sm70_v100w_loader,
    sm70_nv2_p2p,
    sm70_gdn_decode,
    sm70_w8a16_dense,
    sm70_fp16_moe_v100,
    sm70_fp8_moe,
    sm70_grouped_qsa_hmma,
    sm70_qsa_host_kv,
    sm70_nvfp4_moe_decode,
    sm70_nvfp4_moe_prefill,
    sm70_inkling2_ops,
    sm70_inkling2_moe,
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
    ("qsa_host_kv", sm70_qsa_host_kv.load_host_kv_ext),
]:
    print(f"Prebuilding {label}...", flush=True)
    ext = fn()
    assert ext is not None, f"Failed to prebuild {label}"
    if label == "longctx_decode":
        assert hasattr(ext, "sm70_dflash_sliding_verify"), "missing sm70_dflash_sliding_verify"
        assert hasattr(ext, "sm70_fp8_e5m2_cache_write"), "missing sm70_fp8_e5m2_cache_write"
        assert hasattr(ext, "sm70_qsa_indexer_decode_grouped"), "missing sm70_qsa_indexer_decode_grouped"
        assert hasattr(ext, "sm70_qsa_decode_hostkv"), "missing sm70_qsa_decode_hostkv"
        assert hasattr(ext, "sm70_dflash_sliding_verify_hostkv"), "missing sm70_dflash_sliding_verify_hostkv"
    elif label == "nv2_p2p":
        assert hasattr(ext, "nv2_local_top1_f16"), "missing nv2_local_top1_f16"
        assert hasattr(ext, "nv2_branch_mean_f16"), "missing nv2_branch_mean_f16"
        assert hasattr(ext, "nv2_broadcast_rank0_u32"), "missing nv2_broadcast_rank0_u32"
        assert hasattr(ext, "nv2_all_gather_dim1_f16_to_f32"), "missing nv2_all_gather_dim1_f16_to_f32"
        assert hasattr(ext, "nv2_hc_sig_mul_mean_push_ag_f16"), "missing nv2_hc_sig_mul_mean_push_ag_f16"
        assert hasattr(ext, "hc_combine_norm_large_m_f16"), "missing hc_combine_norm_large_m_f16"
        assert hasattr(ext, "nv2_branch_hc_down_up_hmma_push_ar_f16"), "missing nv2_branch_hc_down_up_hmma_push_ar_f16"
    elif label == "gdn_decode":
        assert hasattr(ext, "wmma_prefill"), "missing wmma_prefill"
        assert hasattr(ext, "hmma_prefill"), "missing hmma_prefill"
        assert hasattr(ext, "prepare_packed"), "missing prepare_packed"
        assert hasattr(ext, "causal_conv1d_fwd"), "missing causal_conv1d_fwd"
        assert hasattr(ext, "rmsnorm_gated_strided"), "missing rmsnorm_gated_strided"
        assert hasattr(ext, "qsa_qkv_strided_gemma_rmsnorm"), "missing qsa_qkv_strided_gemma_rmsnorm"
        assert hasattr(ext, "verify_conv_norm_g1"), "missing verify_conv_norm_g1"
        assert hasattr(ext, "verify_conv_mw"), "missing verify_conv_mw"
        assert hasattr(ext, "mamba_state_scatter_all"), "missing mamba_state_scatter_all"
        assert hasattr(ext, "mamba_state_replay_commit_all"), "missing mamba_state_replay_commit_all"
        assert hasattr(ext, "mamba_replay_metadata"), "missing mamba_replay_metadata"
    elif label == "fp8_moe":
        assert hasattr(ext, "topk8_e256_softmax"), "missing topk8_e256_softmax"
        assert hasattr(ext, "topk8_e256_softmax_silu_mul"), "missing topk8_e256_softmax_silu_mul"
        assert hasattr(ext, "topk8_e256_softmax_silu_mul_sort_v4"), "missing topk8_e256_softmax_silu_mul_sort_v4"
        assert hasattr(ext, "shared_gate_add_inplace"), "missing shared_gate_add_inplace"
        assert hasattr(ext, "shared_down_gate_add_inplace"), "missing shared_down_gate_add_inplace"
        assert hasattr(ext, "shared_down_gate_reduce_w2_f16"), "missing shared_down_gate_reduce_w2_f16"
    elif label == "grouped_qsa_hmma":
        assert hasattr(ext, "fwd_g12"), "missing fwd_g12"
        assert hasattr(ext, "plan_g12"), "missing plan_g12"
        assert hasattr(ext, "attn_g12"), "missing attn_g12"
    elif label == "qsa_host_kv":
        assert hasattr(ext, "write"), "missing write"
        assert hasattr(ext, "resolve_qsa"), "missing resolve_qsa"
        assert hasattr(ext, "resolve_window"), "missing resolve_window"
        assert hasattr(ext, "stage_g12"), "missing stage_g12"
        assert hasattr(ext, "stage_g12_plan"), "missing stage_g12_plan"
        assert hasattr(ext, "stage_g12_fetch"), "missing stage_g12_fetch"
print("All 13 SM70 C++/CUDA extensions pre-compiled & verified!", flush=True)
PY
COPY scripts/serve_qwen38_flash_next_nvfp4_v100.sh \
     scripts/serve_qwen38_flash_next_nvfp4_v100_mtp.sh \
     scripts/serve_qwen38_flash_next_nvfp4_v100_throughput.sh \
     scripts/serve_qwen38_flash_next_nvfp4_v100_high_concurrency.sh \
     scripts/serve_qwen38_flash_next_nvfp4_v100_dp2_ep4.sh \
     scripts/serve_qwen38.sh scripts/qwen38.sh \
     scripts/serve_qwen4_35b_a3b_v100.sh scripts/qwen4_35b.sh \
     scripts/serve_inkling2_mini_v100.sh scripts/inkling2.sh \
     scripts/smoke_v100.sh /opt/sglang/scripts/
COPY docker/v100-entrypoint.sh /usr/local/bin/v100-entrypoint

RUN chmod -R a+rwX /opt/sglang-v100-prebuilt \
    && for v100_script in /usr/local/bin/v100-entrypoint /opt/sglang/scripts/*qwen38*.sh /opt/sglang/scripts/*qwen4*.sh /opt/sglang/scripts/*inkling2*.sh; do bash -n "$v100_script" || exit; done \
    && chmod +x /usr/local/bin/v100-entrypoint /opt/sglang/scripts/*qwen38*.sh /opt/sglang/scripts/*qwen4*.sh /opt/sglang/scripts/*inkling2*.sh /opt/sglang/scripts/smoke_v100.sh \
    && ln -sf /opt/sglang/scripts/serve_qwen38.sh /usr/local/bin/serve-qwen38 \
    && ln -sf /opt/sglang/scripts/qwen38.sh /usr/local/bin/qwen38.sh \
    && ln -sf /opt/sglang/scripts/serve_qwen4_35b_a3b_v100.sh /usr/local/bin/serve-qwen4 \
    && ln -sf /opt/sglang/scripts/qwen4_35b.sh /usr/local/bin/qwen4_35b.sh \
    && ln -sf /opt/sglang/scripts/serve_inkling2_mini_v100.sh /usr/local/bin/serve-inkling2 \
    && ln -sf /opt/sglang/scripts/inkling2.sh /usr/local/bin/inkling2.sh

# Revision metadata comes last so it does not invalidate native build layers.
ARG SGLANG_SOURCE_REVISION=unknown
LABEL org.opencontainers.image.title="SGLang for NVIDIA V100" \
      org.opencontainers.image.version="v6" \
      org.opencontainers.image.revision="${SGLANG_SOURCE_REVISION}"

HEALTHCHECK --interval=30s --timeout=5s --start-period=60m --retries=3 \
    CMD python -c 'import os,urllib.request; urllib.request.urlopen("http://127.0.0.1:"+os.environ.get("PORT","8082")+"/health",timeout=3)'

ENTRYPOINT ["/usr/local/bin/v100-entrypoint"]
CMD ["/usr/local/bin/serve-qwen38"]
