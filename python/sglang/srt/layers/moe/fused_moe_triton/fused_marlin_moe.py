from typing import Optional

import torch
import torch.nn.functional as F

from sglang.srt.utils import is_cuda
from sglang.srt.utils.custom_op import register_custom_op

_is_cuda = is_cuda()

# sgl_kernel's moe_sum_reduce C++ op is excluded from V100 (SGL_KERNEL_V100_ONLY)
# builds, so on SM70 fall back to the triton kernel (mirrors the TRITON runner
# guard in moe_runner/triton_utils/fused_moe.py added in acbb390dc).
_has_sgl_moe_sum_reduce = False
if _is_cuda:
    from sglang.jit_kernel.activation import silu_and_mul
    from sglang.jit_kernel.moe_wna16_marlin import (
        moe_wna16_marlin_gemm,
        sm70_qwen38_prefill_2k_enabled,
    )
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_kernels import (
        moe_sum_reduce_triton,
    )

    try:
        _cuda_major, _ = torch.cuda.get_device_capability()
    except Exception:
        _cuda_major = 0
    if _cuda_major >= 8:
        from sgl_kernel import moe_sum_reduce

        _has_sgl_moe_sum_reduce = True


def get_scalar_type(num_bits: int, has_zp: bool, scales: Optional[torch.Tensor] = None):
    from sgl_kernel.scalar_type import scalar_types

    if (
        not has_zp
        and num_bits == 4
        and scales is not None
        and scales.dtype in (torch.float8_e4m3fn, torch.float8_e8m0fnu)
    ):
        return scalar_types.float4_e2m1f
    if has_zp:
        assert num_bits == 4
        return scalar_types.uint4
    else:
        return scalar_types.uint4b8 if num_bits == 4 else scalar_types.uint8b128


def swiglu_limit_func(
    output: torch.Tensor,
    input: torch.Tensor,  # first half is gate, second half is up
    swiglu_limit: float = 0.0,
) -> None:
    d = input.shape[1] // 2
    gate = input[:, :d]
    up = input[:, d:]

    if swiglu_limit > 0:
        gate = torch.clamp(gate, max=swiglu_limit)
        up = torch.clamp(up, min=-swiglu_limit, max=swiglu_limit)

    output.copy_(F.silu(gate) * up)


@register_custom_op(out_shape="hidden_states")
def fused_marlin_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    gating_output: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    global_num_experts: int = -1,
    expert_map: Optional[torch.Tensor] = None,
    is_expert_parallel: bool = False,
    g_idx1: Optional[torch.Tensor] = None,
    g_idx2: Optional[torch.Tensor] = None,
    sort_indices1: Optional[torch.Tensor] = None,
    sort_indices2: Optional[torch.Tensor] = None,
    w1_zeros: Optional[torch.Tensor] = None,
    w2_zeros: Optional[torch.Tensor] = None,
    w1_global_scale: Optional[torch.Tensor] = None,
    w2_global_scale: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
    num_bits: int = 8,
    is_k_full: bool = True,
    inplace: bool = False,
    routed_scaling_factor: Optional[float] = None,
    clamp_limit: Optional[float] = None,
    gate_up_input_scale: float = 1.0,
    wide_output_scale: float = 1.0,
) -> torch.Tensor:
    """
    This function computes a Mixture of Experts (MoE) layer using two sets of
    weights, w1 and w2, and top-k gating mechanism.

    Parameters:
    - hidden_states (torch.Tensor): The input tensor to the MoE layer.
    - w1 (torch.Tensor): The first set of expert weights.
    - w2 (torch.Tensor): The second set of expert weights.
    - w1_scale (torch.Tensor): Scale to be used for w1.
    - w2_scale (torch.Tensor): Scale to be used for w2.
    - gating_output (torch.Tensor): The output of the gating operation
        (before softmax).
    - g_idx1 (Optional[torch.Tensor]): The first set of act_order indices.
    - g_idx2 (Optional[torch.Tensor]): The second set of act_order indices.
    - sort_indices1 (Optional[torch.Tensor]): The first act_order input
        permutation.
    - sort_indices2 (Optional[torch.Tensor]): The second act_order input
        permutation.
    - topk_weights (torch.Tensor): Top-k weights.
    - topk_ids (torch.Tensor): Indices of topk-k elements.
    - w1_zeros (Optional[torch.Tensor]): Optional zero points to be used for w1.
    - w2_zeros (Optional[torch.Tensor]): Optional zero points to be used for w2.
    - num_bits (int): The number of bits in expert weights quantization.

    Returns:
    - torch.Tensor: The output tensor after applying the MoE layer.
    """
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

    assert hidden_states.shape[0] == gating_output.shape[0], "Number of tokens mismatch"
    assert hidden_states.shape[1] == w1.shape[1] * 16, "Hidden size mismatch w1"
    assert hidden_states.shape[1] == w2.shape[2] // (
        num_bits // 2
    ), "Hidden size mismatch w2"
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert w1.is_contiguous(), "Expert weights1 must be contiguous"
    assert w2.is_contiguous(), "Expert weights2 must be contiguous"
    assert hidden_states.dtype in [torch.float16, torch.bfloat16]
    is_mxfp4_marlin = (
        num_bits == 4
        and w1_zeros is None
        and w2_zeros is None
        and w1_scale.dtype == torch.float8_e8m0fnu
        and w2_scale.dtype == torch.float8_e8m0fnu
    )
    is_nvfp4_marlin = (
        num_bits == 4
        and w1_zeros is None
        and w2_zeros is None
        and w1_scale.dtype == torch.float8_e4m3fn
        and w2_scale.dtype == torch.float8_e4m3fn
    )
    if is_nvfp4_marlin:
        assert w1_global_scale is not None and w2_global_scale is not None, (
            "NVFP4 Marlin requires per-expert FP32 global scales"
        )
        assert w1_global_scale.dtype == torch.float32
        assert w2_global_scale.dtype == torch.float32
    if is_mxfp4_marlin:
        assert hidden_states.dtype == torch.bfloat16, (
            "MXFP4 Marlin with E8M0 scales is only instantiated for bfloat16 "
            f"activations, got {hidden_states.dtype}"
        )
    elif not is_nvfp4_marlin:
        assert (
            hidden_states.dtype == w1_scale.dtype
        ), f"moe_wna16_marlin_gemm assumes hidden_states.dtype ({hidden_states.dtype}) == w1_scale.dtype ({w1_scale.dtype})"
        assert (
            hidden_states.dtype == w2_scale.dtype
        ), f"moe_wna16_marlin_gemm assumes hidden_states.dtype ({hidden_states.dtype}) == w2_scale.dtype ({w2_scale.dtype})"
    assert num_bits in [4, 8]

    M, K = hidden_states.shape
    E = w1.shape[0]
    N = w2.shape[1] * 16
    topk = topk_ids.shape[1]

    # M block size selection logic
    # TODO: tune this further for specific models
    for block_size_m in [8, 16, 32, 48, 64]:
        if M * topk / E / block_size_m < 0.9:
            break

    if (
        is_nvfp4_marlin
        and M >= 2048 and (K, N, E, topk) == (2560, 160, 512, 10)
        and hidden_states.dtype == torch.float16
        and sm70_qwen38_prefill_2k_enabled()
        and torch.cuda.get_device_capability(hidden_states.device) == (7, 0)
    ):
        # The V100 kernel uses 64-row CTAs. Its 48-row routing groups create
        # extra tiles for experts with 49–64 rows. The matched geometry and
        # metadata settings are selected by moe_wna16_marlin_gemm below.
        block_size_m = 64

    if global_num_experts == -1:
        global_num_experts = E
    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        topk_ids, block_size_m, global_num_experts
    )

    if workspace is None:
        max_workspace_size = (max(2 * N, K) // 64) * (
            sorted_token_ids.size(0) // block_size_m
        )
        device = hidden_states.device
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        max_workspace_size = min(max_workspace_size, sms * 4)
        workspace = torch.zeros(
            max_workspace_size, dtype=torch.int, device=device, requires_grad=False
        )

    scalar_type1 = get_scalar_type(num_bits, w1_zeros is not None, w1_scale)
    scalar_type2 = get_scalar_type(num_bits, w2_zeros is not None, w2_scale)

    intermediate_cache2 = torch.empty(
        (M * topk_ids.shape[1], N),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    intermediate_cache13 = torch.empty(
        (M * topk_ids.shape[1] * max(2 * N, K),),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    intermediate_cache1 = intermediate_cache13[: M * topk_ids.shape[1] * 2 * N]
    intermediate_cache1 = intermediate_cache1.view(-1, 2 * N)
    intermediate_cache3 = intermediate_cache13[: M * topk_ids.shape[1] * K]
    intermediate_cache3 = intermediate_cache3.view(-1, K)

    use_atomic_add = (
        hidden_states.dtype == torch.half
        or torch.cuda.get_device_capability(hidden_states.device)[0] >= 9
    ) and (not is_mxfp4_marlin)

    # SGLang's standard dispatcher has already converted global expert IDs to
    # rank-local IDs and replaced remote routes with -1.  Unlike vLLM, there
    # is therefore no expert_map to pass through to the alignment kernel.  We
    # still need to tell Marlin that this is EP: invalid blocks must be skipped
    # and, most importantly, their output slots must start at zero before the
    # per-rank results are summed and all-reduced.
    is_ep = is_expert_parallel or expert_map is not None

    if gate_up_input_scale != 1.0:
        marlin_hidden_states = hidden_states / gate_up_input_scale
    else:
        marlin_hidden_states = hidden_states

    intermediate_cache1 = moe_wna16_marlin_gemm(
        marlin_hidden_states,
        intermediate_cache1,
        w1,
        None,  # b_bias_or_none
        w1_scale,
        w1_global_scale,
        w1_zeros,
        g_idx1,
        sort_indices1,
        workspace,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        moe_block_size=block_size_m,
        top_k=topk,
        mul_topk_weights=False,
        is_ep=is_ep,
        b_q_type=scalar_type1,
        size_m=M,
        size_n=2 * N,
        size_k=K,
        is_k_full=is_k_full,
        use_atomic_add=use_atomic_add,
        use_fp32_reduce=True,
        is_zp_float=w1_zeros is not None and w1_zeros.dtype != torch.int32,
    )

    if wide_output_scale != 1.0:
        if clamp_limit is not None:
            raise ValueError(
                "Laguna's SM70 wide-output path does not support SwiGLU clamping."
            )
        from sglang.srt.layers.laguna_rmsnorm import laguna_silu_and_mul_sm70

        intermediate_cache2, activation_scales = laguna_silu_and_mul_sm70(
            intermediate_cache1.view(-1, 2 * N),
            gate_up_scale=gate_up_input_scale,
        )
    elif clamp_limit is not None:
        swiglu_limit_func(
            intermediate_cache2,
            intermediate_cache1.view(-1, 2 * N),
            clamp_limit,
        )
    else:
        silu_and_mul(intermediate_cache1.view(-1, 2 * N), intermediate_cache2)

    if is_ep:
        intermediate_cache3.zero_()

    intermediate_cache3 = moe_wna16_marlin_gemm(
        intermediate_cache2,
        intermediate_cache3,
        w2,
        None,  # b_bias_or_none
        w2_scale,
        w2_global_scale,
        w2_zeros,
        g_idx2,
        sort_indices2,
        workspace,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        moe_block_size=block_size_m,
        top_k=1,
        mul_topk_weights=True,
        is_ep=is_ep,
        b_q_type=scalar_type2,
        size_m=M * topk,
        size_n=K,
        size_k=N,
        is_k_full=is_k_full,
        use_atomic_add=use_atomic_add,
        use_fp32_reduce=True,
        is_zp_float=w2_zeros is not None and w2_zeros.dtype != torch.int32,
    ).view(-1, topk, K)

    if wide_output_scale != 1.0:
        from sglang.srt.layers.laguna_rmsnorm import laguna_scale_output_sm70

        laguna_scale_output_sm70(
            intermediate_cache3,
            activation_scales,
            residual_scale=wide_output_scale,
        )

    output = hidden_states if inplace else torch.empty_like(hidden_states)

    if is_mxfp4_marlin:
        return torch.sum(intermediate_cache3, dim=1, out=output)
    else:
        if routed_scaling_factor is None:
            routed_scaling_factor = 1.0

        if _has_sgl_moe_sum_reduce:
            moe_sum_reduce(
                intermediate_cache3,
                output,
                routed_scaling_factor,
            )
        else:
            # SM70 (V100): sgl_kernel moe_sum_reduce op is unavailable; use the
            # triton fallback (same kernel the TRITON MoE runner uses on SM70).
            moe_sum_reduce_triton(
                intermediate_cache3,
                output,
                routed_scaling_factor,
            )
        return output
