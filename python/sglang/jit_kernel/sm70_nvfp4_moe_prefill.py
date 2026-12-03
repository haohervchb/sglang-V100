"""Native Volta (SM70) hmma.884 grouped NVFP4 MoE prefill for Qwen3.8 Flash-Next."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import torch
from torch.utils.cpp_extension import load

logger = logging.getLogger(__name__)


def sm70_nvfp4_moe_prefill_enabled() -> bool:
    return os.environ.get("SGLANG_SM70_NVFP4_HMMA_PREFILL", "1") == "1"


@lru_cache(maxsize=1)
def _load_extension():
    prebuild = os.environ.get("SGLANG_SM70_PREBUILD", "0") == "1"
    if not prebuild:
        if not sm70_nvfp4_moe_prefill_enabled():
            return None
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
            return None
    source = Path(__file__).resolve().parent / "csrc" / "sm70_nvfp4_moe_prefill.cu"
    base_dir = os.environ.get(
        "SGLANG_V100_NVFP4_MOE_BUILD_DIR",
        os.path.expanduser("~/.cache/sglang-v100/moe"),
    )
    build_dir = Path(base_dir) / "prefill"
    build_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.0")
    try:
        return load(
            name="sglang_sm70_nvfp4_moe_prefill",
            sources=[str(source)],
            build_directory=str(build_dir),
            extra_cuda_cflags=[
                "-O3",
                "--use_fast_math",
                "-arch=sm_70",
                "-std=c++17",
            ],
            verbose=False,
        )
    except Exception:
        logger.exception("Failed to build sm70_nvfp4_moe_prefill; retaining Marlin.")
        return None


def sm70_nvfp4_moe_prefill_available() -> bool:
    return _load_extension() is not None


def sm70_nvfp4_moe_prefill_supported(
    hidden_states: torch.Tensor,
    w13_qweight: torch.Tensor,
    w2_qweight: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_scales: torch.Tensor,
    w13_global_scale: Optional[torch.Tensor],
    w2_global_scale: Optional[torch.Tensor],
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> bool:
    if not sm70_nvfp4_moe_prefill_enabled():
        return False
    if (
        hidden_states.dtype != torch.float16
        or hidden_states.ndim != 2
        or not hidden_states.is_cuda
        or not hidden_states.is_contiguous()
    ):
        return False
    m, k = hidden_states.shape
    if m < 16 or k % 16 != 0 or k < 64:
        return False
    if (
        w13_qweight.ndim != 3
        or w2_qweight.ndim != 3
        or w13_scales.dtype != torch.float8_e4m3fn
        or w2_scales.dtype != torch.float8_e4m3fn
        or w13_global_scale is None
        or w2_global_scale is None
        or w13_global_scale.dtype != torch.float32
        or w2_global_scale.dtype != torch.float32
        or topk_weights.dtype != torch.float32
    ):
        return False
    num_experts = w13_qweight.shape[0]
    inter_size = w2_qweight.shape[1] * 16
    if (
        w2_qweight.shape[0] != num_experts
        or w13_qweight.shape[1] * 16 != k
        or w13_qweight.shape[2] != 4 * inter_size
        or w2_qweight.shape[2] != 2 * k
        or (2 * inter_size) % 64 != 0
        or inter_size % 16 != 0
        or k % 64 != 0
    ):
        return False
    if (
        hidden_states.data_ptr() % 16 != 0
        or w13_qweight.data_ptr() % 16 != 0
        or w2_qweight.data_ptr() % 16 != 0
        or w13_scales.data_ptr() % 8 != 0
        or w2_scales.data_ptr() % 8 != 0
    ):
        return False
    return sm70_nvfp4_moe_prefill_available()


def sm70_nvfp4_moe_prefill(
    hidden_states: torch.Tensor,
    w13_qweight: torch.Tensor,
    w2_qweight: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_scales: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    is_ep: bool = False,
) -> torch.Tensor:
    from sglang.jit_kernel.activation import silu_and_mul
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_kernels import moe_sum_reduce_triton

    ext = _load_extension()
    assert ext is not None

    m, k = hidden_states.shape
    num_experts = w13_qweight.shape[0]
    inter_size = w2_qweight.shape[1] * 16
    topk = topk_ids.shape[1]
    device = hidden_states.device

    # Use BM=32 for smaller prefill chunks to cut padding waste, BM=64 for >=2K.
    avg_tokens_per_expert = (m * topk) / (512.0 if is_ep else float(num_experts))
    block_m = 64 if avg_tokens_per_expert >= 28.0 else 32

    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        topk_ids, block_m, num_experts
    )

    gate_up_out = torch.empty(
        (m * topk, 2 * inter_size), dtype=torch.float16, device=device
    )
    ext.gate_up_fwd(
        hidden_states,
        w13_qweight,
        w13_scales,
        w13_global_scale,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        gate_up_out,
        topk,
        block_m,
    )

    activated = torch.empty((m * topk, inter_size), dtype=torch.float16, device=device)
    silu_and_mul(gate_up_out, activated)
    del gate_up_out

    # Under EP4 (~2.5 active routes/token), FP32 atomicAdd directly into [M, K]
    # eliminates both the 210 MB intermediate_cache3 zero/write and sum_reduce.
    # Under TP4 (10 active routes/token), check env override (default atomic_f32=True
    # saves 210 MB VRAM; set SGLANG_SM70_NVFP4_PREFILL_ATOMIC=0 for non-atomic).
    use_atomic = is_ep or (
        os.environ.get("SGLANG_SM70_NVFP4_PREFILL_ATOMIC", "0") == "1"
    )
    if use_atomic:
        out_f32 = torch.zeros((m, k), dtype=torch.float32, device=device)
        ext.down_fwd(
            activated,
            w2_qweight,
            w2_scales,
            w2_global_scale,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            topk_weights.contiguous(),
            out_f32,
            topk,
            block_m,
            True,
        )
        output = torch.empty((m, k), dtype=torch.float16, device=device)
        ext.cast_f32_to_f16(out_f32, output)
        return output
    else:
        down_out = torch.empty((m * topk, k), dtype=torch.float16, device=device)
        ext.down_fwd(
            activated,
            w2_qweight,
            w2_scales,
            w2_global_scale,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            topk_weights.contiguous(),
            down_out,
            topk,
            block_m,
            False,
        )
        del activated
        from sglang.jit_kernel import sm70_nv2_p2p as _nv2

        _rs_active, _rs_shared = _nv2.pop_pending_moe_rs()
        if _rs_active and _nv2.can_moe_sum_add_rs(m, k, down_out.dtype, device):
            return _nv2.moe_sum_add_reduce_scatter_f16(
                down_out.view(m, topk, k), _rs_shared
            )
        output = torch.empty((m, k), dtype=torch.float16, device=device)
        moe_sum_reduce_triton(down_out.view(m, topk, k), output, 1.0)
        return output
