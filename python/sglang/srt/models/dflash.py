# Adapted from the DFlash reference implementation (HF) but implemented with
# SGLang primitives (RadixAttention + SGLang KV cache). This model intentionally
# does not include token embeddings or an LM head; DFlash uses the target model's
# embedding/lm_head.

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from typing import Iterable, Optional, Tuple

import torch
import torch.nn.functional as F
from sglang.srt.configs.laguna import normalize_gating
from sglang.srt.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from sglang.srt.distributed.communication_op import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.laguna_rmsnorm import (
    laguna_scale_output_sm70,
    laguna_silu_and_mul_sm70,
)
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.laguna import (
    LagunaRMSNorm,
    get_laguna_gate_up_input_scale,
    get_laguna_wide_output_scale,
)
from sglang.srt.models.utils import apply_qk_norm
from sglang.srt.speculative.dflash_utils import (
    can_dflash_slice_qkv_weight,
    get_dflash_attention_sliding_window_size,
    get_dflash_layer_types,
    is_dense_head_weight,
    parse_dflash_draft_config,
)
from sglang.srt.speculative.triton_ops.dflash_selector import selector_walk_triton
from sglang.srt.utils import is_npu
from sglang.srt.utils.common import get_compiler_backend
from torch import nn

_is_npu = is_npu()
if _is_npu:
    from sgl_kernel_npu.norm.split_qkv_rmsnorm_rope import split_qkv_rmsnorm_rope

logger = logging.getLogger(__name__)

try:
    from flashinfer import top_k as _flashinfer_top_k
except ImportError:
    _flashinfer_top_k = None


def _radix_topk(scores: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if _flashinfer_top_k is not None:
        return _flashinfer_top_k(scores, k, sorted=True, deterministic=True)
    return torch.topk(scores, k, dim=-1)


def _is_laguna_dflash(config) -> bool:
    return "DFlashLagunaForCausalLM" in getattr(config, "architectures", [])


def _is_dflash2(config) -> bool:
    return "DFlash2DraftModel" in getattr(config, "architectures", [])


def _use_sm70_bf16_emulation(config) -> bool:
    """Use range-preserving BF16 arithmetic for BF16 drafts on SM70."""
    return (
        (_is_laguna_dflash(config) or _is_dflash2(config))
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] < 8
    )


def _sm70_nv2_all_reduce(x: torch.Tensor) -> torch.Tensor:
    """Fast 4x V100 NV2 P2P AllReduce with automatic fallback to NCCL."""
    if x.is_cuda and x.dtype == torch.float16 and get_tensor_model_parallel_world_size() == 4:
        from sglang.jit_kernel import sm70_nv2_p2p as _nv2

        if _nv2.can_push_ar(x):
            return _nv2.push_ar_f16(x)
        if _nv2.can_all_reduce_2shot(x):
            return _nv2.all_reduce_2shot_f16(x)
    return tensor_model_parallel_all_reduce(x)


def _sm70_dflash_w8_eligible(config, quant_config=None) -> bool:
    if quant_config is not None:
        return False
    if os.environ.get("SGLANG_SM70_DFLASH_W8", "1") == "0":
        return False
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 7):
        return False
    h = int(getattr(config, "hidden_size", 0))
    inter = int(getattr(config, "intermediate_size", 0))
    tp = int(get_tensor_model_parallel_world_size())
    heads = int(getattr(config, "num_attention_heads", 0))
    head_dim = int(getattr(config, "head_dim", h // max(1, heads)))
    return (
        h > 0
        and (h % 64 == 0)
        and inter > 0
        and (inter % tp == 0)
        and ((inter // tp) % 64 == 0)
        and heads > 0
        and (heads % tp == 0)
        and (((heads // tp) * head_dim) % 64 == 0)
    )


def _sm70_w8_mod_linear(mod: nn.Module, x: torch.Tensor) -> Optional[torch.Tensor]:
    w8 = getattr(mod, "_sm70_w8", None)
    if w8 is None or w8.numel() == 0 or not x.is_cuda or x.dtype != torch.float16:
        return None
    from sglang.jit_kernel import sm70_muse_glimmer as _mg

    sc = mod._sm70_sc
    nw = int(getattr(mod, "_sm70_nw", 0) or sc.shape[0])
    orig_shape = x.shape
    x_2d = x if x.ndim == 2 else x.reshape(-1, orig_shape[-1])
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    out = _mg.w8a16_linear(x_2d, w8, sc, nw)
    return out if x.ndim == 2 else out.view(*orig_shape[:-1], nw)


def _sm70_fast_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Dispatch eligible SM70 FP16 nn.Linear projections through sm70_dense_gemv/hmma."""
    if bias is None and x.is_cuda and x.dtype == torch.float16 and weight.dtype == torch.float16:
        from sglang.jit_kernel import sm70_dense_gemv as dgemv

        orig_shape = x.shape
        x_2d = x if x.ndim == 2 else x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        if dgemv.supported(x_2d, weight):
            out = dgemv.linear(x_2d, weight)
            return out if x.ndim == 2 else out.view(*orig_shape[:-1], weight.shape[0])
    return F.linear(x, weight, bias)


def _resolve_dflash_rope_config(config) -> tuple[float, Optional[dict]]:
    """Normalize Transformers v4/v5 RoPE fields used by DFlash checkpoints."""
    rope_scaling = getattr(config, "rope_scaling", None)
    if rope_scaling is None:
        rope_scaling = getattr(config, "rope_parameters", None)

    rope_theta = getattr(config, "rope_theta", None)
    if rope_theta is None and isinstance(rope_scaling, Mapping):
        rope_theta = rope_scaling.get("rope_theta")
    if rope_theta is None:
        rope_theta = 1000000

    return float(rope_theta), rope_scaling


def _get_dflash_attention_type(config, *, default: AttentionType) -> AttentionType:
    """Honor an explicit checkpoint causality flag, preserving legacy defaults."""
    text_config = (
        config.get_text_config()
        if hasattr(config, "get_text_config")
        else getattr(config, "text_config", config)
    )
    is_causal = getattr(text_config, "is_causal", None)
    if is_causal is None:
        return default
    return AttentionType.DECODER if is_causal else AttentionType.ENCODER_ONLY


def _get_dflash_layer_attention_params(
    config, layer_id: int
) -> Tuple[int, AttentionType]:
    """Resolve the checkpoint's per-layer causal/SWA attention semantics."""
    layer_types = get_dflash_layer_types(config)
    if layer_types is None:
        return -1, AttentionType.ENCODER_ONLY
    if layer_id >= len(layer_types):
        raise ValueError(
            "DFLASH config.layer_types must contain one entry per draft layer. "
            f"Got {len(layer_types)} entries, layer_id={layer_id}."
        )

    layer_type = layer_types[layer_id]
    if layer_type == "full_attention":
        return -1, _get_dflash_attention_type(
            config, default=AttentionType.ENCODER_ONLY
        )
    if layer_type == "sliding_attention":
        sliding_window_size = get_dflash_attention_sliding_window_size(config)
        assert sliding_window_size is not None
        return sliding_window_size, _get_dflash_attention_type(
            config, default=AttentionType.DECODER
        )
    raise ValueError(
        f"Unsupported DFLASH draft layer type. layer_types[{layer_id}]={layer_type!r}."
    )


class DFlashAttention(nn.Module):
    def __init__(self, config, layer_id: int, quant_config=None) -> None:
        super().__init__()
        hidden_size = int(config.hidden_size)
        tp_size = int(get_tensor_model_parallel_world_size())
        total_num_heads = int(config.num_attention_heads)
        total_num_kv_heads = int(
            getattr(config, "num_key_value_heads", total_num_heads)
        )
        head_dim = int(getattr(config, "head_dim", hidden_size // total_num_heads))

        self.hidden_size = hidden_size
        self.layer_id = layer_id
        self.wide_output_scale = (
            get_laguna_wide_output_scale() if _use_sm70_bf16_emulation(config) else 1.0
        )
        self.total_num_heads = total_num_heads
        self.total_num_kv_heads = total_num_kv_heads
        assert self.total_num_heads % tp_size == 0, (
            f"DFlashAttention requires total_num_heads divisible by tp_size. "
            f"total_num_heads={self.total_num_heads}, tp_size={tp_size}."
        )
        self.num_heads = self.total_num_heads // tp_size
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0, (
                f"DFlashAttention requires total_num_kv_heads divisible by tp_size when >= tp_size. "
                f"total_num_kv_heads={self.total_num_kv_heads}, tp_size={tp_size}."
            )
        else:
            assert tp_size % self.total_num_kv_heads == 0, (
                f"DFlashAttention requires tp_size divisible by total_num_kv_heads when total_num_kv_heads < tp_size. "
                f"total_num_kv_heads={self.total_num_kv_heads}, tp_size={tp_size}."
            )
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim
        self.q_size = self.num_heads * head_dim
        self.kv_size = self.num_kv_heads * head_dim

        attention_bias = bool(getattr(config, "attention_bias", False))
        rms_norm_eps = float(getattr(config, "rms_norm_eps", 1e-6))

        self.qkv_proj = QKVParallelLinear(
            hidden_size=hidden_size,
            head_size=head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_kv_heads,
            bias=attention_bias,
            quant_config=quant_config,
            prefix="qkv_proj",
        )
        self._tp_size = tp_size
        self._use_nv2_ar = (
            tp_size == 4
            and not attention_bias
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability()[0] == 7
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * head_dim,
            hidden_size,
            bias=attention_bias,
            reduce_results=not self._use_nv2_ar,
            quant_config=quant_config,
            prefix="o_proj",
        )

        self.q_norm = RMSNorm(head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(head_dim, eps=rms_norm_eps)

        rope_theta, rope_scaling = _resolve_dflash_rope_config(config)
        rope_is_neox_style = bool(
            getattr(
                config, "rope_is_neox_style", getattr(config, "is_neox_style", True)
            )
        )
        max_position_embeddings = int(getattr(config, "max_position_embeddings", 32768))
        partial_rotary_factor = float(getattr(config, "partial_rotary_factor", 1.0))
        self.rotary_emb = get_rope(
            head_dim,
            rotary_dim=head_dim,
            max_position=max_position_embeddings,
            base=rope_theta,
            rope_scaling=rope_scaling,
            is_neox_style=rope_is_neox_style,
            partial_rotary_factor=partial_rotary_factor,
        )

        self.scaling = head_dim**-0.5
        self.sliding_window_size, self.attn_type = _get_dflash_layer_attention_params(
            config, layer_id
        )
        self.attn = RadixAttention(
            num_heads=self.num_heads,
            head_dim=head_dim,
            scaling=self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            attn_type=self.attn_type,
            sliding_window_size=self.sliding_window_size,
        )

    def forward_prepare_npu(self, positions, hidden_states):
        qkv, _ = self.qkv_proj(hidden_states)

        if self.attn.layer_id == 0:
            self.rotary_emb.get_cos_sin_with_position(positions)
        q, k, v = split_qkv_rmsnorm_rope(
            qkv,
            self.rotary_emb.position_sin,
            self.rotary_emb.position_cos,
            self.q_size,
            self.kv_size,
            self.head_dim,
            eps=self.q_norm.variance_epsilon,
            q_weight=self.q_norm.weight,
            k_weight=self.k_norm.weight,
            q_bias=getattr(self.q_norm, "bias", None),
            k_bias=getattr(self.k_norm, "bias", None),
        )
        return q, k, v

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        qkv = _sm70_w8_mod_linear(self.qkv_proj, hidden_states)
        if qkv is None:
            qkv, _ = self.qkv_proj(hidden_states)
        if _is_npu:
            q, k, v = self.forward_prepare_npu(positions, hidden_states)
        else:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q, k = apply_qk_norm(q, k, self.q_norm, self.k_norm, self.head_dim)
            q, k = self.rotary_emb(positions, q, k)
        _can_fuse_out_scale = (
            self.wide_output_scale != 1.0
            and getattr(self, "g_proj", None) is None
            and q.is_cuda
            and q.dtype == torch.float16
        )
        _out_scale_consumed = False
        if _can_fuse_out_scale:
            from sglang.srt.layers.attention.tilelang_fa_v100._decode_cuda import (
                clear_pending_dflash_output_scale,
                set_pending_dflash_output_scale,
                was_dflash_output_scale_consumed,
            )

            set_pending_dflash_output_scale(1.0 / self.wide_output_scale)
            try:
                attn_output = self.attn(q, k, v, forward_batch)
            finally:
                clear_pending_dflash_output_scale()
            _out_scale_consumed = was_dflash_output_scale_consumed()
        else:
            attn_output = self.attn(q, k, v, forward_batch)
        attn_output = self.apply_attention_output(attn_output, hidden_states)
        if self.wide_output_scale != 1.0 and not _out_scale_consumed:
            attn_output = attn_output / self.wide_output_scale
        output = _sm70_w8_mod_linear(self.o_proj, attn_output)
        if output is None:
            output, _ = self.o_proj(attn_output)
            if self._use_nv2_ar:
                output = _sm70_nv2_all_reduce(output)
        elif self._tp_size > 1:
            output = _sm70_nv2_all_reduce(output)
        return output

    def apply_attention_output(
        self, attn_output: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        return attn_output

    def kv_proj_only(
        self, hidden_states: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project hidden_states to K/V only (skip Q).

        This is used by DFlash to materialize ctx tokens into the draft KV cache:
        we only need K/V for the cached tokens; Q is never consumed.
        """
        # Fast path for unquantized weights: slice the fused QKV weight and run one GEMM.
        can_slice_qkv_weight, _ = can_dflash_slice_qkv_weight(self.qkv_proj)
        if can_slice_qkv_weight:
            kv_slice = slice(self.q_size, self.q_size + 2 * self.kv_size)
            weight = self.qkv_proj.weight[kv_slice]
            bias = (
                self.qkv_proj.bias[kv_slice] if self.qkv_proj.bias is not None else None
            )
            kv = _sm70_fast_linear(hidden_states, weight, bias)
            k, v = kv.split([self.kv_size, self.kv_size], dim=-1)
            return k, v

        # Fallback: compute full QKV and discard Q (keeps compatibility with quantized weights).
        qkv, _ = self.qkv_proj(hidden_states)
        _, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        return k, v

    def apply_k_norm(self, k: torch.Tensor) -> torch.Tensor:
        k_by_head = k.reshape(-1, self.head_dim)
        k_by_head = self.k_norm(k_by_head)
        return k_by_head.view_as(k)

    def apply_k_rope(self, positions: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        # Match K shape so RoPE kernel head-count check passes on all backends.
        dummy_q = k.new_empty(k.shape)
        _, k = self.rotary_emb(positions, dummy_q, k)
        return k


class DFlashMLP(nn.Module):
    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        super().__init__()
        hidden_size = int(config.hidden_size)
        intermediate_size = int(getattr(config, "intermediate_size", 0))
        if intermediate_size <= 0:
            raise ValueError(
                f"Invalid intermediate_size={intermediate_size} for DFlash MLP."
            )

        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix="gate_up_proj" if not prefix else f"{prefix}.gate_up_proj",
        )
        hidden_act = getattr(config, "hidden_act", "silu")
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported DFlash activation: {hidden_act}. Only silu is supported for now."
            )
        self.act_fn = SiluAndMul()
        self.wide_output_scale = (
            get_laguna_wide_output_scale() if _use_sm70_bf16_emulation(config) else 1.0
        )
        self.gate_up_input_scale = (
            get_laguna_gate_up_input_scale()
            if _use_sm70_bf16_emulation(config)
            else 1.0
        )
        self._tp_size = int(get_tensor_model_parallel_world_size())
        self._scale_before_reduce = (
            self.wide_output_scale != 1.0 and self._tp_size > 1
        )
        self._use_nv2_ar = (
            self._tp_size == 4
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability()[0] == 7
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            reduce_results=not (self._scale_before_reduce or self._use_nv2_ar),
            quant_config=quant_config,
            prefix="down_proj" if not prefix else f"{prefix}.down_proj",
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        input_prescaled: bool = False,
        return_row_scales: bool = False,
    ):
        activation_scales = None
        if self.wide_output_scale != 1.0:
            inp = x if input_prescaled else (x / self.gate_up_input_scale)
            gate_up = _sm70_w8_mod_linear(self.gate_up_proj, inp)
            if gate_up is None:
                gate_up, _ = self.gate_up_proj(inp)
            x, activation_scales = laguna_silu_and_mul_sm70(
                gate_up,
                gate_up_scale=self.gate_up_input_scale,
            )
        else:
            gate_up = _sm70_w8_mod_linear(self.gate_up_proj, x)
            if gate_up is None:
                gate_up, _ = self.gate_up_proj(x)
            x = self.act_fn(gate_up)

        used_w8_down = False
        down_out = _sm70_w8_mod_linear(self.down_proj, x)
        if down_out is not None:
            x = down_out
            used_w8_down = True
        else:
            x, _ = self.down_proj(x)

        if self._scale_before_reduce:
            # Restore rank-local activation_scales into common 1/wide_output_scale
            # space BEFORE summing partials across TP ranks!
            x = laguna_scale_output_sm70(
                x,
                activation_scales,
                residual_scale=self.wide_output_scale,
            )
            x = _sm70_nv2_all_reduce(x) if self._use_nv2_ar else tensor_model_parallel_all_reduce(x)
            if return_row_scales:
                return x, None
            return x

        if (used_w8_down and self._tp_size > 1) or self._use_nv2_ar:
            x = _sm70_nv2_all_reduce(x)
        if return_row_scales:
            return x, activation_scales
        if self.wide_output_scale != 1.0:
            x = laguna_scale_output_sm70(
                x,
                activation_scales,
                residual_scale=self.wide_output_scale,
            )
        return x


import triton
import triton.language as tl


@triton.jit
def _dflash_grouped_conv_taps2_kernel(
    x_ptr,
    delta_ptr,
    base_ptr,
    out_ptr,
    row_scales_ptr,
    stride_xn,
    stride_dn,
    stride_dt,
    stride_dg,
    num_tokens,
    block_size,
    out_scale,
    in_inv_res_scale,
    HAS_ROW_SCALES: tl.constexpr,
    HAS_OUT_SCALE: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = (n < num_tokens) & (c < HIDDEN_SIZE)
    g = c // GROUP_SIZE

    x0 = tl.load(x_ptr + n * stride_xn + c, mask=mask, other=0.0).to(tl.float32)
    if HAS_ROW_SCALES:
        rs0 = tl.load(row_scales_ptr + n).to(tl.float32) * in_inv_res_scale
        x0 = x0 * rs0
    b0 = tl.load(base_ptr + c, mask=mask, other=0.0).to(tl.float32)
    d0 = tl.load(delta_ptr + n * stride_dn + g * stride_dg, mask=mask, other=0.0).to(
        tl.float32
    )
    acc = (b0 + d0) * x0

    if (n % block_size) >= 1:
        x1 = tl.load(x_ptr + (n - 1) * stride_xn + c, mask=mask, other=0.0).to(
            tl.float32
        )
        if HAS_ROW_SCALES:
            rs1 = tl.load(row_scales_ptr + (n - 1)).to(tl.float32) * in_inv_res_scale
            x1 = x1 * rs1
        b1 = tl.load(base_ptr + HIDDEN_SIZE + c, mask=mask, other=0.0).to(tl.float32)
        d1 = tl.load(
            delta_ptr + n * stride_dn + stride_dt + g * stride_dg,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        acc = acc + (b1 + d1) * x1

    if HAS_OUT_SCALE:
        acc = acc * out_scale
    tl.store(out_ptr + n * HIDDEN_SIZE + c, acc, mask=mask)


@triton.jit
def _df_round_fp32_to_bf16_rne(value):
    bits = value.to(tl.uint32, bitcast=True)
    rounded_bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return rounded_bits.to(tl.float32, bitcast=True)


@triton.jit
def _dflash_grouped_conv_taps2_laguna_rmsnorm_kernel(
    x_ptr,
    delta_ptr,
    base_ptr,
    residual_ptr,
    norm_w_ptr,
    out_ptr,
    residual_out_ptr,
    row_scales_ptr,
    stride_xn,
    stride_dn,
    stride_dt,
    stride_dg,
    num_tokens,
    block_size,
    in_inv_res_scale,
    residual_scale: tl.constexpr,
    eps: tl.constexpr,
    HAS_ROW_SCALES: tl.constexpr,
    CAST_X_BEFORE_OUT_MUL: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK_C)
    mask = (n < num_tokens) & (c < HIDDEN_SIZE)
    g = c // GROUP_SIZE

    x0 = tl.load(x_ptr + n * stride_xn + c, mask=mask, other=0.0).to(tl.float32)
    if HAS_ROW_SCALES:
        rs0 = tl.load(row_scales_ptr + n).to(tl.float32) * in_inv_res_scale
        x0 = x0 * rs0
    b0 = tl.load(base_ptr + c, mask=mask, other=0.0).to(tl.float32)
    d0 = tl.load(delta_ptr + n * stride_dn + g * stride_dg, mask=mask, other=0.0).to(
        tl.float32
    )
    acc = (b0 + d0) * x0

    if (n % block_size) >= 1:
        x1 = tl.load(x_ptr + (n - 1) * stride_xn + c, mask=mask, other=0.0).to(
            tl.float32
        )
        if HAS_ROW_SCALES:
            rs1 = tl.load(row_scales_ptr + (n - 1)).to(tl.float32) * in_inv_res_scale
            x1 = x1 * rs1
        b1 = tl.load(base_ptr + HIDDEN_SIZE + c, mask=mask, other=0.0).to(tl.float32)
        d1 = tl.load(
            delta_ptr + n * stride_dn + stride_dt + g * stride_dg,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        acc = acc + (b1 + d1) * x1

    # Match exact FP16 conv output quantization before Laguna BF16-emulated residual+RMSNorm.
    acc = acc.to(tl.float16).to(tl.float32)
    row_off = n * HIDDEN_SIZE + c
    res = tl.load(residual_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
    val = _df_round_fp32_to_bf16_rne(acc * residual_scale + res)
    tl.store(residual_out_ptr + row_off, val, mask=mask)

    variance = tl.sum(val * val, axis=0) / HIDDEN_SIZE
    normalized = val * tl.rsqrt(variance + eps)
    if CAST_X_BEFORE_OUT_MUL:
        normalized = _df_round_fp32_to_bf16_rne(normalized)
    w = _df_round_fp32_to_bf16_rne(
        tl.load(norm_w_ptr + c, mask=mask, other=0.0).to(tl.float32)
    )
    out = _df_round_fp32_to_bf16_rne(normalized * w)
    tl.store(out_ptr + row_off, out, mask=mask)


@torch.compile(dynamic=True, backend=get_compiler_backend(), disable=_is_npu)
def _grouped_conv(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
) -> torch.Tensor:
    blocks = hidden_states.unflatten(-1, (num_groups, group_size))
    coefficients = base.view(1, taps, num_groups, group_size) + delta.unsqueeze(-1)
    out = coefficients[:, 0] * blocks
    position = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    if block_size & (block_size - 1) == 0:
        position = position & (block_size - 1)
    else:
        position = position % block_size
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        out = out + coefficients[:, tap] * shifted * (position >= tap).view(-1, 1, 1)
    return out.flatten(-2)


class DFlashGroupedConv(nn.Module):
    """Grouped dynamic depthwise K-tap convolution across one draft block."""

    def __init__(
        self, hidden_size: int, block_size: int, taps: int, group_size: int
    ) -> None:
        super().__init__()
        if hidden_size % group_size:
            raise ValueError(
                f"DFLASH conv_group_size={group_size} must divide "
                f"hidden_size={hidden_size}."
            )
        hidden_size = int(hidden_size)
        self.block_size = int(block_size)
        self.taps = int(taps)
        self.group_size = int(group_size)
        self.num_groups = hidden_size // self.group_size

        # [input/output, tap, channel], matching the checkpoint export layout.
        base_kernel = torch.zeros(2, self.taps, hidden_size)
        base_kernel[:, 0] = 1.0
        self.base_kernel = nn.Parameter(base_kernel)
        self.kernel_projection = nn.Linear(
            hidden_size, 2 * self.taps * self.num_groups, bias=False
        )

    def _convolve(
        self,
        hidden_states: torch.Tensor,
        delta: torch.Tensor,
        side: int,
        *,
        out_scale: float = 1.0,
        row_scales: Optional[torch.Tensor] = None,
        in_inv_res_scale: float = 1.0,
    ) -> torch.Tensor:
        has_row_scales = row_scales is not None
        has_out_scale = out_scale != 1.0
        if (
            self.taps == 2
            and not _is_npu
            and hidden_states.is_cuda
            and hidden_states.ndim == 2
            and delta.ndim == 3
            and hidden_states.stride(-1) == 1
        ):
            num_tokens, hidden_size = hidden_states.shape
            out = torch.empty_like(hidden_states)
            if num_tokens:
                base = self.base_kernel[side]
                if not base.is_contiguous():
                    base = base.contiguous()
                block_c = 256
                grid = (num_tokens, triton.cdiv(hidden_size, block_c))
                _dflash_grouped_conv_taps2_kernel[grid](
                    hidden_states,
                    delta,
                    base,
                    out,
                    row_scales if has_row_scales else hidden_states,
                    hidden_states.stride(0),
                    delta.stride(0),
                    delta.stride(1),
                    delta.stride(2),
                    num_tokens,
                    self.block_size,
                    float(out_scale),
                    float(in_inv_res_scale),
                    HAS_ROW_SCALES=has_row_scales,
                    HAS_OUT_SCALE=has_out_scale,
                    HIDDEN_SIZE=hidden_size,
                    GROUP_SIZE=self.group_size,
                    BLOCK_C=block_c,
                    num_warps=4,
                )
            return out
        if has_row_scales:
            hidden_states = hidden_states * (
                row_scales.unsqueeze(-1).to(torch.float32) * in_inv_res_scale
            ).to(hidden_states.dtype)
        # Preserve these model constants when torch.compile traces dynamic batch size.
        torch._dynamo.mark_static(hidden_states, 1)
        torch._dynamo.mark_static(delta, 1)
        torch._dynamo.mark_static(delta, 2)
        out = _grouped_conv(
            hidden_states,
            delta,
            self.base_kernel[side],
            self.block_size,
            self.num_groups,
            self.group_size,
            self.taps,
        )
        if has_out_scale:
            out = out * out_scale
        return out

    def prepare(
        self, hidden_states: torch.Tensor, *, out_scale: float = 1.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _kp_out = _sm70_w8_mod_linear(self.kernel_projection, hidden_states)
        if _kp_out is None:
            _kp_out = _sm70_fast_linear(hidden_states, self.kernel_projection.weight, self.kernel_projection.bias)
        coefficients = _kp_out.reshape(
            *hidden_states.shape[:-1], 2, self.taps, self.num_groups
        )
        return (
            self._convolve(
                hidden_states,
                coefficients[..., 0, :, :],
                side=0,
                out_scale=out_scale,
            ),
            coefficients[..., 1, :, :],
        )

    def finish(
        self,
        hidden_states: torch.Tensor,
        coefficients: torch.Tensor,
        *,
        row_scales: Optional[torch.Tensor] = None,
        in_inv_res_scale: float = 1.0,
    ) -> torch.Tensor:
        return self._convolve(
            hidden_states,
            coefficients,
            side=1,
            row_scales=row_scales,
            in_inv_res_scale=in_inv_res_scale,
        )

    def finish_and_laguna_norm(
        self,
        hidden_states: torch.Tensor,
        coefficients: torch.Tensor,
        residual: Optional[torch.Tensor],
        norm_module: nn.Module,
        *,
        row_scales: Optional[torch.Tensor] = None,
        in_inv_res_scale: float = 1.0,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if (
            self.taps != 2
            or _is_npu
            or residual is None
            or not isinstance(norm_module, LagunaRMSNorm)
            or getattr(norm_module, "residual_scale", 1.0) == 1.0
            or not hidden_states.is_cuda
            or hidden_states.dtype != torch.float16
            or hidden_states.ndim != 2
            or coefficients.ndim != 3
            or hidden_states.stride(-1) != 1
            or hidden_states.shape[0] == 0
        ):
            return None
        num_tokens, hidden_size = hidden_states.shape
        block_c = triton.next_power_of_2(hidden_size)
        if block_c > 8192:
            return None
        base = self.base_kernel[1]
        if not base.is_contiguous():
            base = base.contiguous()
        res = residual if residual.is_contiguous() else residual.contiguous()
        out = torch.empty_like(hidden_states)
        res_out = torch.empty_like(res, dtype=torch.float32)
        has_rs = row_scales is not None
        _dflash_grouped_conv_taps2_laguna_rmsnorm_kernel[(num_tokens,)](
            hidden_states,
            coefficients,
            base,
            res,
            norm_module.weight,
            out,
            res_out,
            row_scales if has_rs else hidden_states,
            hidden_states.stride(0),
            coefficients.stride(0),
            coefficients.stride(1),
            coefficients.stride(2),
            num_tokens,
            self.block_size,
            float(in_inv_res_scale),
            float(norm_module.residual_scale),
            float(norm_module.variance_epsilon),
            HAS_ROW_SCALES=has_rs,
            CAST_X_BEFORE_OUT_MUL=bool(getattr(norm_module, "cast_x_before_out_mul", False)),
            HIDDEN_SIZE=hidden_size,
            GROUP_SIZE=self.group_size,
            BLOCK_C=block_c,
            num_warps=4,
        )
        return out, res_out


class DFlashDecoderLayer(nn.Module):
    attention_cls = DFlashAttention

    def __init__(
        self,
        config,
        layer_id: int,
        attention_conv: Optional[DFlashGroupedConv] = None,
        mlp_conv: Optional[DFlashGroupedConv] = None,
        quant_config=None,
    ) -> None:
        super().__init__()
        hidden_size = int(config.hidden_size)
        self.layer_id = layer_id
        rms_norm_eps = float(getattr(config, "rms_norm_eps", 1e-6))

        norm_cls = LagunaRMSNorm if _use_sm70_bf16_emulation(config) else RMSNorm
        self.input_layernorm = norm_cls(hidden_size, eps=rms_norm_eps)
        self.self_attn = self.attention_cls(
            config=config, layer_id=layer_id, quant_config=quant_config
        )
        self.post_attention_layernorm = norm_cls(hidden_size, eps=rms_norm_eps)
        self.mlp = DFlashMLP(config=config, quant_config=quant_config)
        self.attention_conv = attention_conv
        self.mlp_conv = mlp_conv

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        residual: Optional[torch.Tensor],
        *,
        skip_input_norm: bool = False,
        next_norm: Optional[nn.Module] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor] | Tuple[torch.Tensor, torch.Tensor, bool]:
        if hidden_states.numel() == 0:
            # Keep return types consistent for upstream callers.
            if residual is None:
                residual = hidden_states
            if next_norm is not None:
                return hidden_states, residual, False
            return hidden_states, residual

        # Pre-norm attention with fused residual+norm when possible (Qwen3-style).
        if not skip_input_norm:
            if residual is None:
                residual = hidden_states
                hidden_states = self.input_layernorm(hidden_states)
            else:
                hidden_states, residual = self.input_layernorm(hidden_states, residual)

        attention_kernel = None
        if self.attention_conv is not None:
            hidden_states, attention_kernel = self.attention_conv.prepare(hidden_states)
        attn_out = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
        )
        _attn_fused = None
        if attention_kernel is not None:
            _attn_fused = self.attention_conv.finish_and_laguna_norm(
                attn_out, attention_kernel, residual, self.post_attention_layernorm
            )
        if _attn_fused is not None:
            hidden_states, residual = _attn_fused
        else:
            if attention_kernel is not None:
                attn_out = self.attention_conv.finish(attn_out, attention_kernel)
            hidden_states, residual = self.post_attention_layernorm(attn_out, residual)

        mlp_kernel = None
        _fuse_mlp_scale = (
            self.mlp_conv is not None
            and getattr(self.mlp, "wide_output_scale", 1.0) != 1.0
        )
        if self.mlp_conv is not None:
            hidden_states, mlp_kernel = self.mlp_conv.prepare(
                hidden_states,
                out_scale=(
                    1.0 / self.mlp.gate_up_input_scale if _fuse_mlp_scale else 1.0
                ),
            )
        _next_norm_done = False
        if _fuse_mlp_scale:
            hidden_states, _mlp_row_scales = self.mlp(
                hidden_states, input_prescaled=True, return_row_scales=True
            )
            _mlp_fused = (
                self.mlp_conv.finish_and_laguna_norm(
                    hidden_states,
                    mlp_kernel,
                    residual,
                    next_norm,
                    row_scales=_mlp_row_scales,
                    in_inv_res_scale=1.0 / self.mlp.wide_output_scale,
                )
                if next_norm is not None
                else None
            )
            if _mlp_fused is not None:
                hidden_states, residual = _mlp_fused
                _next_norm_done = True
            else:
                hidden_states = self.mlp_conv.finish(
                    hidden_states,
                    mlp_kernel,
                    row_scales=_mlp_row_scales,
                    in_inv_res_scale=1.0 / self.mlp.wide_output_scale,
                )
        else:
            hidden_states = self.mlp(hidden_states)
            if mlp_kernel is not None:
                _mlp_fused = (
                    self.mlp_conv.finish_and_laguna_norm(
                        hidden_states, mlp_kernel, residual, next_norm
                    )
                    if next_norm is not None
                    else None
                )
                if _mlp_fused is not None:
                    hidden_states, residual = _mlp_fused
                    _next_norm_done = True
                else:
                    hidden_states = self.mlp_conv.finish(hidden_states, mlp_kernel)
        if next_norm is not None:
            return hidden_states, residual, _next_norm_done
        return hidden_states, residual


class DFlashDraftModel(nn.Module):
    """SGLang DFlash draft model (no embedding / lm_head weights).

    The checkpoint provides:
      - transformer weights for `layers.*`
      - `fc.weight`, `hidden_norm.weight` for projecting target context features
      - `norm.weight` for final normalization
    """

    decoder_layer_cls = DFlashDecoderLayer
    supports_fused_context_kv = True

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        super().__init__()
        self.config = config

        hidden_size = int(config.hidden_size)
        num_layers = int(config.num_hidden_layers)
        rms_norm_eps = float(getattr(config, "rms_norm_eps", 1e-6))
        draft_config = self.draft_config = parse_dflash_draft_config(
            draft_hf_config=config
        )
        self.block_size = int(draft_config.resolve_block_size(default=16))
        self.candidate_selector: Optional[nn.Module] = None

        def grouped_conv() -> Optional[DFlashGroupedConv]:
            if not draft_config.conv_kernel_size:
                return None
            return DFlashGroupedConv(
                hidden_size=hidden_size,
                block_size=self.block_size,
                taps=draft_config.conv_kernel_size,
                group_size=draft_config.conv_group_size,
            )

        self.layers = nn.ModuleList(
            [
                self.decoder_layer_cls(
                    config=config,
                    layer_id=i,
                    attention_conv=grouped_conv(),
                    mlp_conv=grouped_conv(),
                    quant_config=quant_config,
                )
                for i in range(num_layers)
            ]
        )
        norm_cls = LagunaRMSNorm if _use_sm70_bf16_emulation(config) else RMSNorm
        self.norm = norm_cls(hidden_size, eps=rms_norm_eps)

        # Project per-token target context features:
        # concat(K * hidden_size) -> hidden_size, where K is the number of target-layer
        # feature tensors concatenated per token (not necessarily equal to num_layers).
        if draft_config.target_layer_ids is not None:
            if len(draft_config.target_layer_ids) <= 0:
                raise ValueError("DFLASH dflash_config.target_layer_ids must be non-empty.")
            num_context_features = len(draft_config.target_layer_ids)
        else:
            target_num_layers = (
                int(draft_config.num_target_layers)
                if draft_config.num_target_layers is not None
                else num_layers
            )
            target_layer_ids = draft_config.resolve_target_layer_ids(
                target_num_layers=target_num_layers, draft_num_layers=num_layers
            )
            num_context_features = len(target_layer_ids)

        self.num_context_features = int(num_context_features)
        self.fc = nn.Linear(
            self.num_context_features * hidden_size, hidden_size, bias=False
        )
        self.hidden_norm = (
            LagunaRMSNorm(
                hidden_size,
                eps=rms_norm_eps,
                scaled_residual_stream=False,
            )
            if _use_sm70_bf16_emulation(config)
            else RMSNorm(hidden_size, eps=rms_norm_eps)
        )

    def set_block_size(self, block_size: int) -> None:
        """Propagate a runtime block-size override into every local convolution."""
        self.block_size = int(block_size)
        for layer in self.layers:
            for conv in (layer.attention_conv, layer.mlp_conv):
                if conv is not None:
                    conv.block_size = self.block_size

    def get_attention_sliding_window_size(self) -> Optional[int]:
        return get_dflash_attention_sliding_window_size(self.config)

    def prepare_context_hidden_for_kv(
        self, layer: DFlashDecoderLayer, ctx_hidden: torch.Tensor
    ) -> torch.Tensor:
        return ctx_hidden

    def _to_runtime_dtype(self, tensor: torch.Tensor) -> torch.Tensor:
        """Match target-owned inputs to the loaded draft weight dtype.

        Runtime dtype metadata can remain BF16 after V100 converts the actual
        draft weights to FP16. The loaded projection weight is authoritative.
        """
        runtime_dtype = self.fc.weight.dtype
        return tensor if tensor.dtype == runtime_dtype else tensor.to(runtime_dtype)

    def project_target_hidden(self, target_hidden: torch.Tensor) -> torch.Tensor:
        """Project concatenated target-layer hidden states into draft hidden_size."""
        expected = int(self.fc.in_features)
        if target_hidden.ndim != 2 or int(target_hidden.shape[-1]) != expected:
            raise ValueError(
                "DFLASH target_hidden feature dim mismatch. "
                f"Expected shape [N, {expected}] "
                f"(num_context_features={self.num_context_features}, hidden_size={int(self.config.hidden_size)}), "
                f"but got shape={tuple(target_hidden.shape)}. "
                "This usually means the target model is capturing a different number of layer features than "
                "the draft checkpoint/config expects."
            )
        target_hidden = self._to_runtime_dtype(target_hidden)
        m = int(target_hidden.shape[0])
        if (
            m >= 256
            and target_hidden.is_cuda
            and target_hidden.dtype == torch.float16
            and not torch.cuda.is_current_stream_capturing()
            and get_tensor_model_parallel_world_size() == 4
        ):
            from sglang.jit_kernel import sm70_nv2_p2p as _nv2

            if _nv2.is_initialized():
                tp_rank = get_tensor_model_parallel_rank()
                out_dim = int(self.fc.weight.shape[0])
                max_chunk = min(4096, (_nv2.MAX_PULL_BYTES // (out_dim * 2)) // 4 * 4)
                if max_chunk >= 64:
                    out = torch.empty(
                        (m, out_dim), dtype=torch.float16, device=target_hidden.device
                    )
                    ok_all = True
                    for start in range(0, m, max_chunk):
                        end = min(start + max_chunk, m)
                        cm = end - start
                        m_loc = (cm + 3) // 4
                        r0 = start + tp_rank * m_loc
                        r1 = min(r0 + m_loc, end)
                        valid = max(0, r1 - r0)
                        if valid == m_loc:
                            x_loc = target_hidden[r0:r1]
                            out_loc = self.hidden_norm(
                                _sm70_fast_linear(x_loc, self.fc.weight, self.fc.bias)
                            ).contiguous()
                        else:
                            out_loc = torch.zeros(
                                (m_loc, out_dim),
                                dtype=torch.float16,
                                device=target_hidden.device,
                            )
                            if valid > 0:
                                x_loc = target_hidden[r0:r1]
                                out_loc[:valid].copy_(
                                    self.hidden_norm(
                                        _sm70_fast_linear(
                                            x_loc, self.fc.weight, self.fc.bias
                                        )
                                    )
                                )
                        if cm == 4 * m_loc and _nv2.can_all_gather(
                            out[start:end], out_loc
                        ):
                            _nv2.all_gather_f16(out[start:end], out_loc)
                        else:
                            gathered = torch.empty(
                                (4 * m_loc, out_dim),
                                dtype=torch.float16,
                                device=target_hidden.device,
                            )
                            if _nv2.can_all_gather(gathered, out_loc):
                                _nv2.all_gather_f16(gathered, out_loc)
                                out[start:end].copy_(gathered[:cm])
                            else:
                                ok_all = False
                                break
                    if ok_all:
                        return out
        if (
            1 <= m <= 512
            and self.fc.bias is None
            and (expected % 4 == 0)
            and target_hidden.is_cuda
            and target_hidden.dtype == torch.float16
            and self.fc.weight.dtype == torch.float16
            and get_tensor_model_parallel_world_size() == 4
        ):
            from sglang.jit_kernel import sm70_nv2_p2p as _nv2

            if _nv2.is_initialized():
                tp_rank = get_tensor_model_parallel_rank()
                k_loc = expected // 4
                w_full = self.fc.weight
                w_shard = getattr(self, "_sm70_fc_k_shard", None)
                if (
                    w_shard is None
                    or getattr(self, "_sm70_fc_k_shard_ptr", 0) != w_full.data_ptr()
                    or getattr(self, "_sm70_fc_k_shard_ver", -1) != w_full._version
                ):
                    if not torch.cuda.is_current_stream_capturing():
                        w_shard = w_full[
                            :, tp_rank * k_loc : (tp_rank + 1) * k_loc
                        ].contiguous()
                        self._sm70_fc_k_shard = w_shard
                        self._sm70_fc_k_shard_ptr = w_full.data_ptr()
                        self._sm70_fc_k_shard_ver = w_full._version
                    else:
                        w_shard = None
                if w_shard is not None:
                    x_loc = target_hidden[
                        :, tp_rank * k_loc : (tp_rank + 1) * k_loc
                    ].contiguous()
                    partial = _sm70_fast_linear(x_loc, w_shard, None)
                    if _nv2.can_push_ar(partial):
                        return self.hidden_norm(_nv2.push_ar_f16(partial))
                    if _nv2.can_all_reduce_2shot(partial):
                        return self.hidden_norm(_nv2.all_reduce_2shot_f16(partial))
        return self.hidden_norm(_sm70_fast_linear(target_hidden, self.fc.weight, self.fc.bias))

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        get_embedding: bool = False,
        pp_proxy_tensors=None,
    ) -> LogitsProcessorOutput:
        if input_embeds is None:
            raise ValueError(
                "DFlashDraftModel requires `input_embeds` (use the target embedding)."
            )
        hidden_states = self._to_runtime_dtype(input_embeds)
        residual: Optional[torch.Tensor] = None

        num_layers = len(self.layers)
        _skip_in_norm = False
        for i, layer in enumerate(self.layers):
            _next_norm = (
                self.layers[i + 1].input_layernorm
                if (i + 1 < num_layers)
                else self.norm
            )
            hidden_states, residual, _skip_in_norm = layer(
                positions,
                hidden_states,
                forward_batch,
                residual,
                skip_input_norm=_skip_in_norm,
                next_norm=_next_norm,
            )

        if hidden_states.numel() != 0 and not _skip_in_norm:
            if residual is None:
                hidden_states = self.norm(hidden_states)
            else:
                hidden_states, _ = self.norm(hidden_states, residual)

        return LogitsProcessorOutput(
            next_token_logits=None,
            hidden_states=hidden_states,
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            # (param_name, weight_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        params_dict = dict(self.named_parameters())

        def resolve_param_name(name: str) -> Optional[str]:
            if name in params_dict:
                return name
            if name.startswith("model."):
                stripped_name = name[len("model.") :]
                if stripped_name in params_dict:
                    return stripped_name
            else:
                prefixed_name = f"model.{name}"
                if prefixed_name in params_dict:
                    return prefixed_name
            return None

        for name, loaded_weight in weights:
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if f".{weight_name}." not in name:
                    continue
                mapped_name = name.replace(weight_name, param_name)
                resolved_name = resolve_param_name(mapped_name)
                if resolved_name is None:
                    continue
                param = params_dict[resolved_name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                resolved_name = resolve_param_name(name)
                if resolved_name is None:
                    # Ignore unexpected weights (e.g., HF rotary caches).
                    continue
                param = params_dict[resolved_name]
                if resolved_name.endswith("fc.weight") and tuple(
                    loaded_weight.shape
                ) != tuple(param.shape):
                    raise ValueError(
                        "DFLASH fc.weight shape mismatch. This usually means the draft checkpoint's "
                        "number of context features (K) does not match this config. "
                        f"Expected fc.weight.shape={tuple(param.shape)} "
                        f"(num_context_features={self.num_context_features}, hidden_size={int(self.config.hidden_size)}), "
                        f"but got {tuple(loaded_weight.shape)} for weight '{name}'."
                    )
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)


class DFlashLagunaAttention(DFlashAttention):
    """Laguna DFlash attention with its trained softplus output gate."""

    def __init__(self, config, layer_id: int, quant_config=None) -> None:
        super().__init__(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
        )
        gating = normalize_gating(getattr(config, "gating", True))
        self.gating = gating
        self.gate_per_head = gating == "per-head"
        if gating == "disabled":
            self.g_proj = None
        else:
            gate_output_size = (
                self.total_num_heads
                if self.gate_per_head
                else self.total_num_heads * self.head_dim
            )
            self.g_proj = ColumnParallelLinear(
                int(config.hidden_size),
                gate_output_size,
                bias=False,
                quant_config=quant_config,
                prefix="g_proj",
            )

    def apply_attention_output(
        self, attn_output: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        if self.g_proj is None:
            return attn_output

        gate, _ = self.g_proj(hidden_states)
        gate = F.softplus(gate.float()).to(attn_output.dtype)
        if self.gate_per_head:
            output_shape = attn_output.shape
            return (
                attn_output.view(*output_shape[:-1], self.num_heads, self.head_dim)
                * gate.unsqueeze(-1)
            ).view(output_shape)
        return attn_output * gate


class DFlashLagunaDecoderLayer(DFlashDecoderLayer):
    attention_cls = DFlashLagunaAttention


class DFlashLagunaForCausalLM(DFlashDraftModel):
    """Draft model matching poolside's Laguna S 2.1 DFlash checkpoint."""

    decoder_layer_cls = DFlashLagunaDecoderLayer
    # Laguna applies an input RMSNorm before the per-layer K/V projection.
    # The generic fused helper consumes one common unnormalized tensor, so its
    # output would be numerically wrong for this checkpoint.
    supports_fused_context_kv = False

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        super().__init__(
            config=config,
            quant_config=quant_config,
            prefix=prefix,
        )
        hidden_size = int(config.hidden_size)
        rms_norm_eps = float(getattr(config, "rms_norm_eps", 1e-6))
        self.aux_hidden_norms = nn.ModuleList(
            [
                RMSNorm(
                    hidden_size,
                    eps=rms_norm_eps,
                )
                for _ in range(self.num_context_features)
            ]
        )

    def prepare_context_hidden_for_kv(
        self, layer: DFlashLagunaDecoderLayer, ctx_hidden: torch.Tensor
    ) -> torch.Tensor:
        return layer.input_layernorm(ctx_hidden)

    def project_target_hidden(self, target_hidden: torch.Tensor) -> torch.Tensor:
        expected = int(self.fc.in_features)
        if target_hidden.ndim != 2 or int(target_hidden.shape[-1]) != expected:
            raise ValueError(
                "Laguna DFLASH target_hidden feature dim mismatch. "
                f"Expected shape [N, {expected}] "
                f"(num_context_features={self.num_context_features}, "
                f"hidden_size={int(self.config.hidden_size)}), "
                f"but got shape={tuple(target_hidden.shape)}."
            )

        slices = target_hidden.view(
            target_hidden.shape[0],
            self.num_context_features,
            int(self.config.hidden_size),
        )
        runtime_dtype = self.fc.weight.dtype
        normed = torch.empty(
            slices.shape,
            dtype=runtime_dtype,
            device=slices.device,
        )
        for index, norm in enumerate(self.aux_hidden_norms):
            feature = slices[:, index, :]
            # Normalize before narrowing to the draft's FP16 GEMM dtype so
            # target features outside FP16's range remain well-defined.
            if feature.dtype == torch.float32 and runtime_dtype == torch.float16:
                value = feature.float()
                variance = value.square().mean(dim=-1, keepdim=True)
                value = value * torch.rsqrt(variance + norm.variance_epsilon)
                weight = norm.weight.float().to(torch.bfloat16).float()
                normalized = (value * weight).to(torch.bfloat16).to(runtime_dtype)
            else:
                normalized = norm(
                    feature
                    if feature.dtype == runtime_dtype
                    else feature.to(runtime_dtype)
                )
            normed[:, index, :] = normalized.to(runtime_dtype)
        fused = normed.reshape(target_hidden.shape[0], -1)
        if isinstance(self.fc, nn.Linear):
            projected = _sm70_fast_linear(fused, self.fc.weight, self.fc.bias)
        else:
            projected = self.fc(fused)
        output = self.hidden_norm(projected)
        return output


@torch.compile(dynamic=True, backend=get_compiler_backend(), disable=_is_npu)
def _score_edges(
    *,
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    keys = successor_table[candidate_ids]
    predecessor_ids = torch.cat(
        [anchor_token_ids[:, None, None].expand(-1, 1, top_k), candidate_ids[:, :-1]],
        dim=1,
    )
    predecessors = predecessor_table[predecessor_ids]
    return unary_logits[:, :, None] + torch.einsum(
        "blpr,blcr->blpc", predecessors * hidden[:, :, None], keys
    )


@torch.compile(dynamic=True, backend=get_compiler_backend(), disable=_is_npu)
def _follow_maps(
    maps: torch.Tensor, initial_indices: torch.Tensor, edges: int
) -> torch.Tensor:
    index = initial_indices
    path = [index]
    for edge in range(edges):
        index = maps[:, edge].gather(-1, index[:, None])[:, 0]
        path.append(index)
    return torch.stack(path, dim=1)


class CandidateSelector(nn.Module):
    """Score top-k transitions between draft slots and walk one coherent path."""

    def __init__(
        self,
        *,
        hidden_size: int,
        vocab_size: int,
        state_rank: int,
        top_k: int,
    ) -> None:
        super().__init__()
        if _flashinfer_top_k is None:
            logger.warning(
                "FlashInfer top-k is unavailable; the DFlash2 selector is using "
                "torch.topk, which is slower for a large vocabulary."
            )
        state_rank = int(state_rank)
        self.top_k = int(top_k)
        self.predecessor_codebook = nn.Parameter(
            torch.zeros(int(vocab_size), state_rank), requires_grad=False
        )
        self.successor_codebook = nn.Parameter(
            torch.zeros(int(vocab_size), state_rank), requires_grad=False
        )
        self.hidden_projection = nn.Linear(hidden_size, state_rank, bias=False)

    def build_lattice(
        self,
        *,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        hidden = _sm70_fast_linear(hidden_states, self.hidden_projection.weight, self.hidden_projection.bias)
        for tensor in (candidate_ids, unary_logits, hidden):
            torch._dynamo.mark_static(tensor, 1)
            torch._dynamo.mark_static(tensor, 2)
        return _score_edges(
            predecessor_table=self.predecessor_codebook,
            successor_table=self.successor_codebook,
            candidate_ids=candidate_ids,
            unary_logits=unary_logits,
            hidden=hidden,
            anchor_token_ids=anchor_token_ids,
            top_k=self.top_k,
        )

    def sample_path(
        self,
        *,
        candidate_ids: torch.Tensor,
        scores: torch.Tensor,
        uniforms: torch.Tensor,
        temperatures: torch.Tensor,
        greedy_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if scores.is_cuda:
            return selector_walk_triton(
                candidate_ids=candidate_ids,
                scores=scores,
                uniforms=uniforms,
                temperatures=temperatures,
                greedy_mask=greedy_mask,
            )

        top_k = self.top_k
        temps = temperatures.view(-1, 1)
        initial_probs = torch.softmax(scores[:, 0, 0].float() / temps, dim=-1)
        initial_indices = (
            uniforms[:, :1]
            .ge(initial_probs.cumsum(dim=-1))
            .sum(dim=-1)
            .clamp_max(top_k - 1)
        )
        transition_probs = torch.softmax(
            scores[:, 1:].float() / temps[:, :, None, None], dim=-1
        )
        local_maps = (
            uniforms[:, 1:, None, None]
            .ge(transition_probs.cumsum(dim=-1))
            .sum(dim=-1)
            .clamp_max(top_k - 1)
        )
        initial_indices = torch.where(
            greedy_mask, scores[:, 0, 0].argmax(dim=-1), initial_indices
        )
        local_maps = torch.where(
            greedy_mask[:, None, None], scores[:, 1:].argmax(dim=-1), local_maps
        )
        torch._dynamo.mark_static(local_maps, 1)
        torch._dynamo.mark_static(local_maps, 2)
        path_indices = _follow_maps(
            local_maps, initial_indices, int(scores.shape[1]) - 1
        )
        tokens = candidate_ids.gather(-1, path_indices.unsqueeze(-1))[:, :, 0]
        realized_rows = transition_probs.gather(
            2, path_indices[:, :-1, None, None].expand(-1, -1, 1, top_k)
        )[:, :, 0]
        q_rows = torch.cat((initial_probs.unsqueeze(1), realized_rows), dim=1)
        q_rows = torch.where(
            greedy_mask[:, None, None],
            F.one_hot(path_indices, top_k).float(),
            q_rows,
        )
        return tokens, q_rows


class DFlash2DraftModel(DFlashDraftModel):
    """DFlash backbone with local convolutions and candidate-path selection."""

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        draft_config = self.draft_config
        if not draft_config.selector_rank:
            raise ValueError("DFlash2 selector requires dflash_config.selector_rank.")
        self.candidate_selector = CandidateSelector(
            hidden_size=int(config.hidden_size),
            vocab_size=int(config.vocab_size),
            state_rank=draft_config.selector_rank,
            top_k=draft_config.selector_top_k,
        )
        # The checkpoint has no head; the worker attaches the target's dense head.
        self.lm_head: Optional[nn.Module] = None
        self._sm70_w8_lm_head_checked: bool = False
        self._sm70_w8_lm_head_u8: Optional[torch.Tensor] = None
        self._sm70_w8_lm_head_scale: Optional[torch.Tensor] = None
        self._sm70_w8_lm_head_src_ptr: int = 0
        self._sm70_dflash_w8_enabled = _sm70_dflash_w8_eligible(config, quant_config)
        if self._sm70_dflash_w8_enabled:
            for layer in self.layers:
                for mod in self._iter_sm70_w8_modules(layer):
                    mod.register_buffer("_sm70_w8", None, persistent=True)
                    mod.register_buffer("_sm70_sc", None, persistent=True)
                    mod._sm70_nw = 0

    @staticmethod
    def _iter_sm70_w8_modules(layer: DFlashDecoderLayer):
        yield layer.self_attn.qkv_proj
        yield layer.self_attn.o_proj
        yield layer.mlp.gate_up_proj
        yield layer.mlp.down_proj
        if layer.attention_conv is not None:
            yield layer.attention_conv.kernel_projection
        if layer.mlp_conv is not None:
            yield layer.mlp_conv.kernel_projection

    def _pack_sm70_w8(self) -> None:
        if not self._sm70_dflash_w8_enabled:
            return
        from sglang.jit_kernel import sm70_muse_glimmer as _mg

        packed = 0
        for layer in self.layers:
            for mod in self._iter_sm70_w8_modules(layer):
                w = getattr(mod, "weight", None)
                if w is None or w.numel() == 0 or not w.is_cuda or w.dtype != torch.float16:
                    continue
                n_w, k_w = int(w.shape[0]), int(w.shape[1])
                if (n_w % 32) != 0 or (k_w % 64) != 0:
                    continue
                wp, sc, nw = _mg.quantize_and_pack_w8a16(w.data)
                mod._buffers["_sm70_w8"] = wp
                mod._buffers["_sm70_sc"] = sc
                mod._sm70_nw = int(nw)
                # Keep qkv_proj.weight FP16 so FusedKVMaterializeHelper can slice K/V weights;
                # free all other FP16 weights (~643 MB/GPU saved!).
                if mod is not layer.self_attn.qkv_proj:
                    mod.weight = nn.Parameter(
                        torch.empty((0, 0), dtype=torch.float16, device=w.device),
                        requires_grad=False,
                    )
                packed += 1
        if packed > 0:
            torch.cuda.empty_cache()
            if get_tensor_model_parallel_rank() == 0:
                logger.info(
                    "DFlash2DraftModel: packed %d SM70 W8A16 draft linear matrices (zero-spill HMMA + NV2 Push AR).",
                    packed,
                )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        super().load_weights(weights)
        self._pack_sm70_w8()

    def _sm70_post_v100w_load(self, target_device: torch.device) -> None:
        if not self._sm70_dflash_w8_enabled:
            return
        empty_w = torch.empty((0, 0), dtype=torch.float16, device=target_device)
        restored = 0
        for layer in self.layers:
            for mod in self._iter_sm70_w8_modules(layer):
                w8 = mod._buffers.get("_sm70_w8", None)
                sc = mod._buffers.get("_sm70_sc", None)
                if w8 is not None and w8.numel() > 0 and sc is not None:
                    mod._sm70_nw = int(sc.shape[0])
                    if mod is not layer.self_attn.qkv_proj:
                        mod.weight = nn.Parameter(empty_w, requires_grad=False)
                    restored += 1
        if restored > 0 and get_tensor_model_parallel_rank() == 0:
            logger.info(
                "DFlash2DraftModel: restored %d SM70 W8A16 draft matrices from .v100w fast-pack.",
                restored,
            )

    def maybe_init_sm70_w8_lm_head(self) -> bool:
        """Build an INT8 W8A16 copy of the local target lm_head shard on >=24GB SM70 GPUs.

        Used ONLY for small-batch draft candidate proposal (M <= 8, 2x faster via
        w8a16_gemv); target verification remains 100% lossless FP16.
        """
        if os.environ.get("SGLANG_SM70_DFLASH_W8_LM_HEAD", "1") == "0":
            return False
        if self.lm_head is None or torch.cuda.is_current_stream_capturing():
            return False
        muse_lm = getattr(self.lm_head, "_sm70_muse_lm_head", None)
        if muse_lm is not None and muse_lm[0] == "w8":
            self._sm70_w8_lm_head_checked = True
            return True
        weight = getattr(self.lm_head, "weight", None)
        if (
            weight is None
            or not isinstance(weight, torch.Tensor)
            or not weight.is_cuda
            or weight.dtype != torch.float16
            or weight.ndim != 2
            or torch.cuda.get_device_capability(weight.device) != (7, 0)
        ):
            return False
        # Skip on 16GB cards to preserve KV headroom (127MB copy is negligible on 32GB cards).
        total_mem = torch.cuda.get_device_properties(weight.device).total_memory
        if total_mem < 24 * 1024 * 1024 * 1024:
            self._sm70_w8_lm_head_checked = True
            return False
        src_ptr = weight.data_ptr()
        if self._sm70_w8_lm_head_checked and self._sm70_w8_lm_head_src_ptr == src_ptr:
            return self._sm70_w8_lm_head_u8 is not None
        self._sm70_w8_lm_head_checked = True
        self._sm70_w8_lm_head_src_ptr = src_ptr
        try:
            from sglang.jit_kernel.sm70_w8a16_dense import (
                preinit_w8a16_runtime,
                quantize_w8a16_weight,
            )

            tp_size = int(get_tensor_model_parallel_world_size())
            if tp_size == 1:
                nrows = int(getattr(self.lm_head, "org_vocab_size", weight.shape[0]))
            else:
                shard = getattr(self.lm_head, "shard_indices", None)
                if shard is None:
                    return False
                nrows = int(shard.num_org_elements)
            if nrows <= 0 or (weight.shape[1] % 32 != 0):
                return False
            preinit_w8a16_runtime(weight.device)
            w_u8, scales = quantize_w8a16_weight(weight[:nrows].contiguous())
            self._sm70_w8_lm_head_u8 = w_u8
            self._sm70_w8_lm_head_scale = scales
            return True
        except Exception as exc:
            logger.warning("SM70 DFlash2 W8A16 draft lm_head init skipped: %s", exc)
            self._sm70_w8_lm_head_u8 = None
            self._sm70_w8_lm_head_scale = None
            return False

    def _draft_lm_head_logits(
        self, hidden: torch.Tensor, weight: torch.Tensor, nrows: int
    ) -> torch.Tensor:
        muse_lm = getattr(self.lm_head, "_sm70_muse_lm_head", None)
        if muse_lm is not None and muse_lm[0] == "w8":
            from sglang.jit_kernel import sm70_muse_glimmer as _mg

            _, wp, sc, nw = muse_lm
            out = _mg.w8a16_linear(hidden.contiguous(), wp, sc, nw)
            return out[:, :nrows] if nw > nrows else out
        if not self._sm70_w8_lm_head_checked:
            self.maybe_init_sm70_w8_lm_head()
        if (
            self._sm70_w8_lm_head_u8 is not None
            and self._sm70_w8_lm_head_u8.shape[0] == nrows
            and hidden.ndim == 2
            and 1 <= hidden.shape[0] <= 64
            and hidden.dtype == torch.float16
        ):
            from sglang.jit_kernel.sm70_w8a16_dense import w8a16_linear

            return w8a16_linear(
                hidden, self._sm70_w8_lm_head_u8, self._sm70_w8_lm_head_scale
            )
        w_slice = weight[:nrows]
        from sglang.jit_kernel import sm70_hmma_gemm as _hmma

        if _hmma.supported(hidden, w_slice):
            return _hmma.linear(hidden, w_slice)
        return torch.matmul(hidden, w_slice.T)

    def _transform_unary_logits(self, logits: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        folded_mult = float(getattr(self.lm_head, "_folded_output_multiplier", 1.0))
        if folded_mult == 1.0 and getattr(self.lm_head, "_output_multiplier_folded", False):
            eff_mult = 1.0
        else:
            eff_mult = float(self.draft_config.output_multiplier) / folded_mult
        if abs(eff_mult - 1.0) > 1e-6:
            logits.mul_(eff_mult)
        softcap = self.draft_config.final_logit_softcapping
        if softcap is not None:
            logits.div_(softcap).tanh_().mul_(softcap)
        return logits

    def compute_candidates(
        self, hidden: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute global top-k candidates without gathering the full TP vocabulary."""
        if self.lm_head is None:
            raise RuntimeError("DFlash2 target lm_head was not attached by the worker.")
        muse_lm = getattr(self.lm_head, "_sm70_muse_lm_head", None)
        has_muse_w8 = muse_lm is not None and muse_lm[0] == "w8"
        weight = getattr(self.lm_head, "weight", None)
        if not has_muse_w8 and not is_dense_head_weight(weight):
            raise RuntimeError(
                "DFlash2 selector requires a dense FP16/BF16/FP32 target lm_head."
            )
        hidden = hidden.to(torch.float16 if has_muse_w8 else weight.dtype)
        k = self.candidate_selector.top_k
        tp_size = int(get_tensor_model_parallel_world_size())
        if tp_size == 1:
            org = int(getattr(self.lm_head, "org_vocab_size", weight.shape[0]))
            vals, ids = _radix_topk(self._draft_lm_head_logits(hidden, weight, org), k)
            return ids.long(), self._transform_unary_logits(vals)

        shard = getattr(self.lm_head, "shard_indices", None)
        if shard is None:
            raise RuntimeError(
                "DFlash2 TP selector requires target lm_head.shard_indices."
            )
        nrows = int(shard.num_org_elements)
        vals, ids = _radix_topk(self._draft_lm_head_logits(hidden, weight, nrows), k)
        start_idx = int(shard.org_vocab_start_index)
        # Fast single-collective NV2 P2P AllGather for packed [vals_f32 | ids_i32] on 4x V100 NVLink
        if tp_size == 4 and vals.is_cuda and vals.ndim == 2:
            from sglang.jit_kernel import sm70_nv2_p2p as _nv2

            if _nv2.is_initialized():
                m_rows = vals.shape[0]
                packed = torch.empty((m_rows, 2 * k), dtype=torch.int32, device=vals.device)
                packed[:, :k].copy_(vals.float().view(torch.int32))
                packed[:, k:].copy_(ids.to(torch.int32).add_(start_idx))
                packed_f16 = packed.view(torch.float16)
                gathered_f16 = torch.empty(
                    (4, m_rows, 4 * k), dtype=torch.float16, device=vals.device
                )
                if _nv2.can_all_gather(gathered_f16, packed_f16):
                    _nv2.all_gather_f16(gathered_f16, packed_f16)
                    gathered_i32 = gathered_f16.view(torch.int32).view(4, m_rows, 2 * k)
                    gathered_vals = (
                        gathered_i32[:, :, :k]
                        .view(torch.float32)
                        .permute(1, 0, 2)
                        .reshape(m_rows, 4 * k)
                    )
                    gathered_ids = (
                        gathered_i32[:, :, k:]
                        .permute(1, 0, 2)
                        .reshape(m_rows, 4 * k)
                    )
                    top_vals, selected = torch.topk(gathered_vals, k, dim=-1)
                    top_ids = torch.gather(gathered_ids, -1, selected).long()
                    return top_ids, self._transform_unary_logits(top_vals)
        global_ids = ids.long() + start_idx
        gathered_vals = tensor_model_parallel_all_gather(vals.float(), dim=-1)
        gathered_ids = tensor_model_parallel_all_gather(global_ids, dim=-1)
        top_vals, selected = torch.topk(gathered_vals, k, dim=-1)
        top_ids = torch.gather(gathered_ids, -1, selected).long()
        return top_ids, self._transform_unary_logits(top_vals)


EntryClass = [DFlashDraftModel, DFlashLagunaForCausalLM, DFlash2DraftModel]
