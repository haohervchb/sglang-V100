"""Bitwise-exact fused kernels for decode-sized Qwen4 PLE paths."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice

_QWEN4_NGRAM_SIZE = 3
_QWEN4_HEADS_PER_NGRAM = 8
_QWEN4_NGRAM_HEADS = 16
_QWEN4_HC_COUNT = 4
_QWEN4_HIDDEN_SIZE = 2560
_QWEN4_MAX_SHORT_CONV_STATE_LEN = 16


@triton.jit
def _round_bf16_to_fp32(value):
    """RNE-round fp32 to BF16 precision while retaining an fp32 register."""

    bits = value.to(tl.int32, bitcast=True)
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    rounded_bits = (bits + rounding_bias) & -65536
    return rounded_bits.to(tl.float32, bitcast=True)


@triton.jit
def _qwen4_ngram_hash_kernel(
    contexts_ptr,
    multipliers_ptr,
    vocab_sizes_ptr,
    offsets_ptr,
    output_ptr,
    num_outputs,
    eos_token_id,
    NGRAM_SIZE: tl.constexpr,
    HEADS_PER_NGRAM: tl.constexpr,
    NGRAM_HEADS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    output_idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = output_idx < num_outputs
    token_idx = output_idx // NGRAM_HEADS
    head_idx = output_idx % NGRAM_HEADS
    context_base = token_idx * NGRAM_SIZE

    token_0 = tl.load(contexts_ptr + context_base, mask=mask, other=0)
    token_1 = tl.load(contexts_ptr + context_base + 1, mask=mask, other=0)
    token_2 = tl.load(contexts_ptr + context_base + 2, mask=mask, other=0)
    multiplier_0 = tl.load(multipliers_ptr)
    multiplier_1 = tl.load(multipliers_ptr + 1)
    multiplier_2 = tl.load(multipliers_ptr + 2)

    # Only the final position of each three-token context is materialized. Its
    # shift-1 source is valid unless the immediately preceding token is EOS;
    # its shift-2 source is valid only if neither preceding token is EOS.
    previous_1 = tl.where(token_1 == eos_token_id, eos_token_id, token_1)
    previous_2 = tl.where(
        (token_0 == eos_token_id) | (token_1 == eos_token_id),
        eos_token_id,
        token_0,
    )
    mixed = (token_2 * multiplier_0) ^ (previous_1 * multiplier_1)
    mixed_3 = mixed ^ (previous_2 * multiplier_2)
    mixed = tl.where(head_idx < HEADS_PER_NGRAM, mixed, mixed_3)

    vocab_size = tl.load(vocab_sizes_ptr + head_idx, mask=mask, other=1)
    offset = tl.load(offsets_ptr + head_idx, mask=mask, other=0)
    tl.store(output_ptr + output_idx, mixed % vocab_size + offset, mask=mask)


def can_fuse_qwen4_ngram_hash(
    contexts: torch.Tensor,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
) -> bool:
    """Return whether inputs match the fixed Qwen4 PLE hash contract."""

    return (
        contexts.is_cuda
        and contexts.dtype == torch.long
        and contexts.dim() == 2
        and contexts.shape[1] == _QWEN4_NGRAM_SIZE
        and contexts.is_contiguous()
        and multipliers.is_cuda
        and multipliers.dtype == torch.long
        and multipliers.numel() == _QWEN4_NGRAM_SIZE
        and vocab_sizes.is_cuda
        and vocab_sizes.dtype == torch.long
        and vocab_sizes.numel() == _QWEN4_NGRAM_HEADS
        and offsets.is_cuda
        and offsets.dtype == torch.long
        and offsets.numel() == _QWEN4_NGRAM_HEADS
    )


def fused_qwen4_ngram_hash(
    contexts: torch.Tensor,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
    eos_token_id: int,
) -> torch.Tensor:
    """Return the 16 Qwen4 PLE N-gram IDs in one kernel launch."""

    if not can_fuse_qwen4_ngram_hash(contexts, multipliers, vocab_sizes, offsets):
        raise ValueError("unsupported input for fused Qwen4 PLE N-gram hash")
    output = torch.empty(
        (contexts.shape[0], _QWEN4_NGRAM_HEADS),
        dtype=torch.long,
        device=contexts.device,
    )
    num_outputs = output.numel()
    if num_outputs:
        block_size = 256
        _qwen4_ngram_hash_kernel[(triton.cdiv(num_outputs, block_size),)](
            contexts,
            multipliers,
            vocab_sizes,
            offsets,
            output,
            num_outputs,
            eos_token_id,
            NGRAM_SIZE=_QWEN4_NGRAM_SIZE,
            HEADS_PER_NGRAM=_QWEN4_HEADS_PER_NGRAM,
            NGRAM_HEADS=_QWEN4_NGRAM_HEADS,
            BLOCK_SIZE=block_size,
            num_warps=4,
        )
    return output


@triton.jit
def _qwen4_gate_value_kernel(
    gate_ptr,
    value_ptr,
    output_ptr,
    num_tokens,
    HC_COUNT: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    token_group = tl.program_id(0)
    token = token_group // HC_COUNT
    hidden = tl.arange(0, BLOCK_SIZE)
    mask = (token < num_tokens) & (hidden < HIDDEN_SIZE)

    # `gate` is already the output of the existing multiply, reduction, and
    # division kernels. Reproduce the remaining eager dtype rounding boundaries
    # while broadcasting the scalar over its 2,560-element value group.
    gate = tl.load(gate_ptr + token_group).to(tl.float32)
    magnitude = tl.maximum(tl.abs(gate), 1.0e-6)
    sign = tl.where(gate > 0.0, 1.0, tl.where(gate < 0.0, -1.0, 0.0))
    if gate_ptr.dtype.element_ty == tl.float16:
        magnitude = magnitude.to(tl.float16).to(tl.float32)
        root = tl.sqrt(magnitude).to(tl.float16).to(tl.float32)
        transformed = (root * sign).to(tl.float16).to(tl.float32)
        # Approximate reciprocal/exp can cross an FP16 midpoint for small
        # gates. Match the eager sigmoid's FP32 arithmetic before rounding.
        activated = (
            tl.div_rn(1.0, 1.0 + libdevice.exp(-transformed))
            .to(tl.float16)
            .to(tl.float32)
        )
    else:
        root = _round_bf16_to_fp32(tl.sqrt(magnitude))
        transformed = _round_bf16_to_fp32(root * sign)
        activated = _round_bf16_to_fp32(tl.sigmoid(transformed))

    value = tl.load(value_ptr + token * HIDDEN_SIZE + hidden, mask=mask, other=0.0).to(
        tl.float32
    )
    output_offset = token_group * HIDDEN_SIZE + hidden
    tl.store(output_ptr + output_offset, activated * value, mask=mask)


def can_fuse_qwen4_gate_value(gate: torch.Tensor, value: torch.Tensor) -> bool:
    """Return whether inputs match the BF16 or enabled SM70 FP16 contract."""

    from sglang.jit_kernel.sm70_qwen_fusions import enabled

    return (
        gate.is_cuda
        and (
            gate.dtype == torch.bfloat16
            or (
                gate.dtype == torch.float16
                and enabled()
                and torch.cuda.get_device_capability(gate.device) == (7, 0)
            )
        )
        and gate.dim() == 3
        and gate.shape[1:] == (_QWEN4_HC_COUNT, 1)
        and gate.is_contiguous()
        and value.is_cuda
        and value.dtype == gate.dtype
        and value.dim() == 2
        and value.shape[0] == gate.shape[0]
        and value.shape[1] in (2048, _QWEN4_HIDDEN_SIZE)
        and value.is_contiguous()
    )


def fused_qwen4_gate_value(gate: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Apply Qwen4's post-reduction gate and value broadcast in one kernel."""

    if not can_fuse_qwen4_gate_value(gate, value):
        raise ValueError("unsupported input for fused Qwen4 PLE gate/value")
    hidden_size = int(value.shape[1])
    output = torch.empty(
        (gate.shape[0], _QWEN4_HC_COUNT, hidden_size),
        dtype=value.dtype,
        device=value.device,
    )
    if gate.shape[0]:
        block_size = triton.next_power_of_2(hidden_size)
        _qwen4_gate_value_kernel[(gate.shape[0] * _QWEN4_HC_COUNT,)](
            gate,
            value,
            output,
            gate.shape[0],
            HC_COUNT=_QWEN4_HC_COUNT,
            HIDDEN_SIZE=hidden_size,
            BLOCK_SIZE=block_size,
            num_warps=8,
        )
    return output


@triton.jit
def _qwen4_kq_gate_value_kernel(
    key_ptr,
    query_ptr,
    value_ptr,
    output_ptr,
    num_tokens,
    inv_sqrt_h,
    HC_COUNT: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    token_group = tl.program_id(0)
    token = token_group // HC_COUNT
    hidden = tl.arange(0, BLOCK_SIZE)
    mask = (token < num_tokens) & (hidden < HIDDEN_SIZE)

    row_off = token_group * HIDDEN_SIZE + hidden
    k_val = tl.load(key_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
    q_val = tl.load(query_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
    gate = tl.sum(k_val * q_val, axis=0) * inv_sqrt_h

    magnitude = tl.maximum(tl.abs(gate), 1.0e-6)
    sign = tl.where(gate > 0.0, 1.0, tl.where(gate < 0.0, -1.0, 0.0))
    if value_ptr.dtype.element_ty == tl.float16:
        root = tl.sqrt(magnitude)
        transformed = root * sign
        activated = tl.div_rn(1.0, 1.0 + libdevice.exp(-transformed))
    else:
        root = _round_bf16_to_fp32(tl.sqrt(magnitude))
        transformed = _round_bf16_to_fp32(root * sign)
        activated = _round_bf16_to_fp32(tl.sigmoid(transformed))

    value = tl.load(value_ptr + token * HIDDEN_SIZE + hidden, mask=mask, other=0.0).to(
        tl.float32
    )
    tl.store(output_ptr + row_off, activated * value, mask=mask)


def can_fuse_qwen4_kq_gate_value(
    key_normed: torch.Tensor, query_normed: torch.Tensor, value: torch.Tensor
) -> bool:
    from sglang.jit_kernel.sm70_qwen_fusions import enabled

    return (
        key_normed.is_cuda
        and query_normed.is_cuda
        and value.is_cuda
        and key_normed.dtype == query_normed.dtype == value.dtype
        and (
            value.dtype == torch.bfloat16
            or (
                value.dtype == torch.float16
                and enabled()
                and torch.cuda.get_device_capability(value.device) == (7, 0)
            )
        )
        and key_normed.ndim == 3
        and query_normed.shape == key_normed.shape
        and key_normed.shape[1] == _QWEN4_HC_COUNT
        and key_normed.shape[2] in (2048, _QWEN4_HIDDEN_SIZE)
        and value.shape == (key_normed.shape[0], key_normed.shape[2])
        and key_normed.is_contiguous()
        and query_normed.is_contiguous()
        and value.is_contiguous()
    )


def fused_qwen4_kq_gate_value(
    key_normed: torch.Tensor, query_normed: torch.Tensor, value: torch.Tensor
) -> torch.Tensor:
    import math

    hidden_size = int(value.shape[1])
    num_tokens = int(value.shape[0])
    output = torch.empty(
        (num_tokens, _QWEN4_HC_COUNT, hidden_size),
        dtype=value.dtype,
        device=value.device,
    )
    if num_tokens:
        block_size = triton.next_power_of_2(hidden_size)
        _qwen4_kq_gate_value_kernel[(num_tokens * _QWEN4_HC_COUNT,)](
            key_normed,
            query_normed,
            value,
            output,
            num_tokens,
            1.0 / math.sqrt(hidden_size),
            HC_COUNT=_QWEN4_HC_COUNT,
            HIDDEN_SIZE=hidden_size,
            BLOCK_SIZE=block_size,
            num_warps=8,
        )
    return output


@triton.jit
def _qwen4_verify_short_conv_silu_kernel(
    state_ptr,
    state_indices_ptr,
    x_ptr,
    weight_ptr,
    out_ptr,
    inter_ptr,
    valid_ptr,
    stride_inter_b,
    stride_inter_w,
    stride_inter_c,
    stride_inter_s,
    num_seqs,
    HAS_INTER: tl.constexpr,
    ALL_VALID: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    CHANNELS: tl.constexpr,
    STATE_LEN: tl.constexpr,
    DILATION: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    seq = tl.program_id(0)
    c_off = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = (seq < num_seqs) & (c_off < CHANNELS)
    st_idx = tl.load(state_indices_ptr + seq, mask=seq < num_seqs, other=0)

    # Load weights [CHANNELS, KERNEL_SIZE]
    # Weight layout from nn.Conv1d(groups=C): [C, 1, K] -> contiguous [C, K]
    w0 = tl.load(weight_ptr + c_off * KERNEL_SIZE + 0, mask=c_mask, other=0.0).to(tl.float32)
    w1 = tl.load(weight_ptr + c_off * KERNEL_SIZE + 1, mask=c_mask, other=0.0).to(tl.float32)

    st_base = st_idx * CHANNELS * STATE_LEN + c_off * STATE_LEN
    x_base = seq * ROW_WIDTH * CHANNELS + c_off
    out_base = seq * ROW_WIDTH * CHANNELS + c_off

    # For each step t in 0..ROW_WIDTH-1:
    # seq_buf[0..STATE_LEN-1] = state[st_idx, c, 0..STATE_LEN-1]
    # seq_buf[STATE_LEN..STATE_LEN+ROW_WIDTH-1] = x[seq*ROW_WIDTH + 0..ROW_WIDTH-1, c]
    # conv_out[t] = sum_{k=0..K-1} w_k * seq_buf[t + k * DILATION]
    # Here KERNEL_SIZE == 2, STATE_LEN == DILATION:
    #   tap 0 reads pos = t (< STATE_LEN -> state[t], else x[t - STATE_LEN])
    #   tap 1 reads pos = t + DILATION == t + STATE_LEN -> x[t]
    for t in tl.static_range(ROW_WIDTH):
        if t < STATE_LEN:
            v0 = tl.load(state_ptr + st_base + t, mask=c_mask, other=0.0).to(tl.float32)
        else:
            v0 = tl.load(x_ptr + x_base + (t - STATE_LEN) * CHANNELS, mask=c_mask, other=0.0).to(tl.float32)
        v1 = tl.load(x_ptr + x_base + t * CHANNELS, mask=c_mask, other=0.0).to(tl.float32)
        acc = w0 * v0 + w1 * v1
        act = acc * tl.sigmoid(acc)
        tl.store(out_ptr + out_base + t * CHANNELS, act, mask=c_mask)

        if HAS_INTER:
            if ALL_VALID:
                step_valid = True
            else:
                step_valid = tl.load(valid_ptr + seq * ROW_WIDTH + t) != 0
            inter_base = seq * stride_inter_b + t * stride_inter_w + c_off * stride_inter_c
            for s in tl.static_range(STATE_LEN):
                pos = t + 1 + s
                if pos < STATE_LEN:
                    sv = tl.load(state_ptr + st_base + pos, mask=c_mask, other=0.0)
                else:
                    sv = tl.load(x_ptr + x_base + (pos - STATE_LEN) * CHANNELS, mask=c_mask, other=0.0)
                if ALL_VALID:
                    tl.store(inter_ptr + inter_base + s * stride_inter_s, sv, mask=c_mask)
                else:
                    sv_out = tl.where(step_valid, sv, 0.0).to(sv.dtype)
                    tl.store(inter_ptr + inter_base + s * stride_inter_s, sv_out, mask=c_mask)


def can_fuse_qwen4_verify_short_conv_silu(
    conv_state: torch.Tensor,
    state_indices: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    row_width: int,
    dilation: int,
    intermediate_cache: torch.Tensor | None,
) -> bool:
    return (
        conv_state.is_cuda
        and x.is_cuda
        and state_indices.is_cuda
        and weight.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16)
        and conv_state.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and conv_state.dim() == 3
        and conv_state.is_contiguous()
        and x.dim() == 2
        and x.is_contiguous()
        and state_indices.dim() == 1
        and state_indices.is_contiguous()
        and row_width > 0
        and x.shape[0] == state_indices.shape[0] * row_width
        and x.shape[1] == conv_state.shape[1]
        and weight.dim() == 3
        and weight.shape[0] == conv_state.shape[1]
        and weight.shape[1] == 1
        and weight.shape[2] == 2
        and conv_state.shape[2] == dilation
        and dilation > 0
        and (
            intermediate_cache is None
            or (
                intermediate_cache.is_cuda
                and intermediate_cache.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and intermediate_cache.dim() == 4
                and intermediate_cache.shape[0] >= state_indices.shape[0]
                and intermediate_cache.shape[1] >= row_width
                and intermediate_cache.shape[2] == conv_state.shape[1]
                and intermediate_cache.shape[3] == conv_state.shape[2]
            )
        )
    )


def fused_qwen4_verify_short_conv_silu(
    conv_state: torch.Tensor,
    state_indices: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    row_width: int,
    dilation: int,
    intermediate_cache: torch.Tensor | None,
    valid_tokens: torch.Tensor | None,
    all_valid: bool,
) -> torch.Tensor:
    num_seqs = int(state_indices.shape[0])
    channels = int(x.shape[1])
    state_len = int(conv_state.shape[2])
    kernel_size = int(weight.shape[2])
    assert kernel_size == 2 and state_len == dilation
    out = torch.empty_like(x)
    if num_seqs == 0:
        return out
    has_inter = intermediate_cache is not None
    inter_ptr = intermediate_cache if has_inter else x
    sb, sw, sc, ss = (
        intermediate_cache.stride() if has_inter else (0, 0, 0, 0)
    )
    val_ptr = valid_tokens if (valid_tokens is not None and not all_valid) else state_indices
    block_c = 256
    grid = (num_seqs, triton.cdiv(channels, block_c))
    _qwen4_verify_short_conv_silu_kernel[grid](
        conv_state,
        state_indices,
        x,
        weight.to(dtype=x.dtype).contiguous(),
        out,
        inter_ptr,
        val_ptr,
        sb,
        sw,
        sc,
        ss,
        num_seqs,
        HAS_INTER=has_inter,
        ALL_VALID=all_valid,
        ROW_WIDTH=row_width,
        CHANNELS=channels,
        STATE_LEN=state_len,
        DILATION=dilation,
        KERNEL_SIZE=kernel_size,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out


@triton.jit
def _qwen4_short_conv_state_kernel(
    state_ptr,
    state_indices_ptr,
    x_ptr,
    conv_input_ptr,
    num_tokens,
    CHANNELS: tl.constexpr,
    STATE_LEN: tl.constexpr,
    BLOCK_CHANNELS: tl.constexpr,
    BLOCK_STATE_LEN: tl.constexpr,
):
    token = tl.program_id(0)
    channel = tl.program_id(1) * BLOCK_CHANNELS + tl.arange(0, BLOCK_CHANNELS)[:, None]
    state_col = tl.arange(0, BLOCK_STATE_LEN)[None, :]
    channel_mask = (token < num_tokens) & (channel < CHANNELS)
    state_mask = channel_mask & (state_col < STATE_LEN)
    state_index = tl.load(state_indices_ptr + token, mask=token < num_tokens, other=0)
    state_base = state_index * CHANNELS * STATE_LEN
    state_offset = state_base + channel * STATE_LEN + state_col
    output_base = token * CHANNELS * (STATE_LEN + 1)
    output_offset = output_base + channel * (STATE_LEN + 1) + state_col

    # Each lane owns one complete channel history.  Materialize every old value
    # before advancing the in-place cache so the convolution input is exactly
    # the native index_select + cat result.
    old_state = tl.load(state_ptr + state_offset, mask=state_mask, other=0.0)
    tl.store(conv_input_ptr + output_offset, old_state, mask=state_mask)
    x = tl.load(x_ptr + token * CHANNELS + channel, mask=channel_mask, other=0.0)
    tl.store(
        conv_input_ptr + output_base + channel * (STATE_LEN + 1) + STATE_LEN,
        x,
        mask=channel_mask,
    )
    tl.debug_barrier()

    # Slot zero is the CUDA-graph padding slot and can occur in multiple rows.
    # Its post-step value is unobservable; skipping it also avoids duplicate
    # writers.  Real request slots are unique within a decode batch.
    update_mask = state_mask & (state_col < STATE_LEN - 1) & (state_index != 0)
    next_value = tl.load(
        conv_input_ptr + output_offset + 1, mask=update_mask, other=0.0
    )
    tl.store(state_ptr + state_offset, next_value, mask=update_mask)
    tl.store(
        state_ptr + state_base + channel * STATE_LEN + STATE_LEN - 1,
        x,
        mask=channel_mask & (state_index != 0),
    )


def can_fuse_qwen4_short_conv_state(
    state: torch.Tensor,
    state_indices: torch.Tensor,
    x: torch.Tensor,
) -> bool:
    """Return whether decode state movement can use the exact fused kernel."""

    return (
        state.is_cuda
        and state.dtype in (torch.bfloat16, torch.float16)
        and state.dim() == 3
        and state.is_contiguous()
        and 0 < state.shape[2] <= _QWEN4_MAX_SHORT_CONV_STATE_LEN
        and state_indices.is_cuda
        and state_indices.dtype == torch.long
        and state_indices.dim() == 1
        and state_indices.is_contiguous()
        and x.is_cuda
        and x.dtype == state.dtype
        and x.dim() == 2
        and x.is_contiguous()
        and x.shape == (state_indices.shape[0], state.shape[1])
    )


def fused_qwen4_short_conv_state(
    state: torch.Tensor,
    state_indices: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """Build ``[selected state, x]`` and advance real decode slots in one launch."""

    if not can_fuse_qwen4_short_conv_state(state, state_indices, x):
        raise ValueError("unsupported input for fused Qwen4 short-conv state")
    state_len = state.shape[2]
    conv_input = torch.empty(
        (x.shape[0], x.shape[1], state_len + 1),
        dtype=x.dtype,
        device=x.device,
    )
    if x.shape[0]:
        block_channels = 128
        block_state_len = triton.next_power_of_2(state_len)
        _qwen4_short_conv_state_kernel[
            (x.shape[0], triton.cdiv(x.shape[1], block_channels))
        ](
            state,
            state_indices,
            x,
            conv_input,
            x.shape[0],
            CHANNELS=state.shape[1],
            STATE_LEN=state_len,
            BLOCK_CHANNELS=block_channels,
            BLOCK_STATE_LEN=block_state_len,
            num_warps=8,
        )
    return conv_input


@triton.jit
def _qwen4_prefill_short_conv_silu_k4_kernel(
    state_ptr,   # [1, C, STATE_LEN] contiguous (already indexed for this seq)
    x_ptr,       # [T, C] contiguous
    w_ptr,       # [C, 4] contiguous
    out_ptr,     # [T, C] contiguous
    T,
    C: tl.constexpr,
    DILATION: tl.constexpr,
    STATE_LEN: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_off < C

    # Load all 4 depthwise filter taps ONCE per CTA (reused across BLOCK_T rows!)
    w0 = tl.load(w_ptr + c_off * 4 + 0, mask=c_mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + c_off * 4 + 1, mask=c_mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + c_off * 4 + 2, mask=c_mask, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + c_off * 4 + 3, mask=c_mask, other=0.0).to(tl.float32)

    t_start = pid_t * BLOCK_T
    # Fast interior path: when t_start >= STATE_LEN, all 4 taps read directly from x (L2-hot!)
    if t_start >= STATE_LEN:
        for dt in range(BLOCK_T):
            t = t_start + dt
            if t < T:
                v0 = tl.load(x_ptr + (t - 3 * DILATION) * C + c_off, mask=c_mask, other=0.0).to(tl.float32)
                v1 = tl.load(x_ptr + (t - 2 * DILATION) * C + c_off, mask=c_mask, other=0.0).to(tl.float32)
                v2 = tl.load(x_ptr + (t - 1 * DILATION) * C + c_off, mask=c_mask, other=0.0).to(tl.float32)
                v3 = tl.load(x_ptr + t * C + c_off, mask=c_mask, other=0.0).to(tl.float32)
                acc = w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3
                y = acc * tl.sigmoid(acc)
                tl.store(out_ptr + t * C + c_off, y, mask=c_mask)
    else:
        for dt in range(BLOCK_T):
            t = t_start + dt
            if t < T:
                idx0 = t
                idx1 = t + DILATION
                idx2 = t + 2 * DILATION
                if idx0 < STATE_LEN:
                    v0 = tl.load(state_ptr + c_off * STATE_LEN + idx0, mask=c_mask, other=0.0).to(tl.float32)
                else:
                    v0 = tl.load(x_ptr + (idx0 - STATE_LEN) * C + c_off, mask=c_mask, other=0.0).to(tl.float32)
                if idx1 < STATE_LEN:
                    v1 = tl.load(state_ptr + c_off * STATE_LEN + idx1, mask=c_mask, other=0.0).to(tl.float32)
                else:
                    v1 = tl.load(x_ptr + (idx1 - STATE_LEN) * C + c_off, mask=c_mask, other=0.0).to(tl.float32)
                if idx2 < STATE_LEN:
                    v2 = tl.load(state_ptr + c_off * STATE_LEN + idx2, mask=c_mask, other=0.0).to(tl.float32)
                else:
                    v2 = tl.load(x_ptr + (idx2 - STATE_LEN) * C + c_off, mask=c_mask, other=0.0).to(tl.float32)
                v3 = tl.load(x_ptr + t * C + c_off, mask=c_mask, other=0.0).to(tl.float32)
                acc = w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3
                y = acc * tl.sigmoid(acc)
                tl.store(out_ptr + t * C + c_off, y, mask=c_mask)


def can_fuse_qwen4_prefill_short_conv_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    state_len: int,
    dilation: int,
) -> bool:
    return (
        x.is_cuda
        and x.ndim == 2
        and x.is_contiguous()
        and x.dtype in (torch.float16, torch.bfloat16)
        and weight.is_cuda
        and weight.ndim == 3
        and weight.shape[0] == x.shape[1]
        and weight.shape[1] == 1
        and weight.shape[2] == 4
        and state_len == 3 * dilation
        and state_len > 0
    )


def fused_qwen4_prefill_short_conv_silu(
    st: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    dilation: int,
) -> torch.Tensor:
    """1-pass coalesced row-major dilated depthwise conv1d (K=4) + SiLU for prefill."""
    T, C = x.shape
    state_len = st.shape[2]
    out = torch.empty_like(x)
    if T == 0:
        return out
    st_c = st.to(dtype=x.dtype).contiguous()
    w_c = weight.squeeze(1).to(dtype=x.dtype).contiguous()
    BLOCK_T = 64
    BLOCK_C = 128
    grid = (triton.cdiv(T, BLOCK_T), triton.cdiv(C, BLOCK_C))
    _qwen4_prefill_short_conv_silu_k4_kernel[grid](
        st_c,
        x,
        w_c,
        out,
        T,
        C=C,
        DILATION=dilation,
        STATE_LEN=state_len,
        BLOCK_T=BLOCK_T,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    return out
