# Copyright 2026 SGLang-V100 Contributors
# Licensed under the Apache License, Version 2.0 (the "License");
"""SGLang-V100 native implementation of Mistral 5 / NemoChonk (MistralLarge5ForCausalLM).

Architecture:
  - 3-stream Wide Residual connections (fused write + dual read + RMSNorm)
  - 40 fused decoder blocks (= 72 sublayers):
      * 32 Gated Delta Product (GDP) linear-attention blocks (num_householder=3, D_k=128, D_v=64,
        conv_kernel=4, mamba2 RMSNormGated(norm_before_gate=False))
      * 8 DSA Sparse MQA attention blocks (16Q/1KV, D=256, NoPE, 4H x 128D Lightning Indexer, topk=2048)
      * 28 Shortcut LatentMoE blocks (E=512 MXFP4 UE8M0 experts, top-10 normalized sigmoid + bias,
        H_latent=768, I=4096 non-gated clamped_relu2(16.0), 1 shared expert, parallel shortcut read)
      * 4 Dense clamped_relu2 FFN blocks (I=12288)
      * 8 Mixer-only (no-FFN) blocks
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Iterable, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from sglang.jit_kernel import sm70_nv2_p2p as _nv2_p2p
from sglang.jit_kernel.sm70_mxfp4_moe import (
    mxfp4_moe_forward,
    repack_mxfp4,
    router_gemv_topk10_f32w,
    router_topk10_sigmoid,
    router_topk10_sigmoid_f16_fast,
)
from sglang.jit_kernel.sm70_nemochonk_ops import (
    clamped_relu2_f16,
    indexer_k_norm_write_f16,
    indexer_paged_logits_4h128,
    indexer_paged_logits_4h128_graph,
    indexer_short_topk,
    rmsnorm_gated_mamba2_f16,
    indexer_logits_4h128_hmma,
    indexer_topk2048_4h128_hmma_bmax16,
    indexer_relu_weighted_sum_4h,
    small_n_linear_f16,
    wide_residual_write_read_rmsnorm,
)
from sglang.srt.configs.mistral_large5 import (
    MistralLarge5Config,
    MistralLarge5LayerSpec,
    blocks_of_sublayers,
    get_ml5_layer_specs,
)
from sglang.srt.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from sglang.srt.layers.attention.qsa.glue import get_qsa_indexer_metadata
from sglang.srt.layers.attention.qsa.kernel import qsa_fast_topk
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.utils import add_prefix, set_weight_attrs

logger = logging.getLogger(__name__)

_SUBLAYER_WEIGHT_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_EXPERT_WEIGHT_RE = re.compile(
    r"^experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$"
)
_CONNECTION_LOGIT_RE = re.compile(
    r"^(attention|ffn|shortcut_moe)"
    r"(?:_connection\.(?:reader\.|writer\.|writer\.discount\.)|_reader\.)"
    r"(read|write|retention)_logit$"
)
_SKIP_PREFIXES = (
    "mtp_",
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
    "mm_embeddings.vision_encoder.",
    "mm_embeddings.patch_merger.",
    "mm_embeddings.pre_mm_projector_norm.",
    "mm_embeddings.vision_language_projection.",
)


def _sharded_1d_loader(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
    tp_rank = get_tensor_model_parallel_rank()
    tp_size = get_tensor_model_parallel_world_size()
    shard_size = loaded_weight.shape[0] // tp_size
    start = tp_rank * shard_size
    param.data.copy_(loaded_weight.narrow(0, start, shard_size).to(param.dtype))


class WideResidualReadout(nn.Module):
    def __init__(self, num_residuals: int = 3) -> None:
        super().__init__()
        self.num_residuals = int(num_residuals)
        self.read_logit = nn.Parameter(torch.zeros(self.num_residuals, dtype=torch.float32))


class WideResidualConnection(WideResidualReadout):
    def __init__(self, num_residuals: int = 3, max_forget: float = 0.1) -> None:
        super().__init__(num_residuals)
        self.max_forget = float(max_forget)
        self.write_logit = nn.Parameter(torch.zeros(self.num_residuals, dtype=torch.float32))
        self.retention_logit = nn.Parameter(torch.zeros(self.num_residuals, dtype=torch.float32))


class ClampedReLU2FeedForward(nn.Module):
    """Non-gated MLP with tanh-clamped squared ReLU activation."""

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        clamp_scale: float,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        self.clamp_scale = float(clamp_scale)
        self.w1 = ColumnParallelLinear(
            hidden_size,
            intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("w1", prefix),
        )
        self.w2 = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=add_prefix("w2", prefix),
        )

    def forward(
        self, hidden_states: torch.Tensor, reduce_out: bool = True
    ) -> torch.Tensor:
        if (
            getattr(self.w1, "_w8a16_packed", False)
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.float16
            and 1 <= hidden_states.shape[0] <= 64
            and hidden_states.data_ptr() % 16 == 0
            and self.w1.weight.data_ptr() % 16 == 0
        ):
            from sglang.jit_kernel.sm70_w8a16_dense import w8a16_linear

            x = w8a16_linear(
                hidden_states,
                self.w1.weight,
                self.w1.w8a16_scale,
                bias=None,
                packed=True,
                clamp_scale=self.clamp_scale,
            )
        else:
            x, _ = self.w1(hidden_states)
            if x.is_cuda and x.dtype == torch.float16:
                x = clamped_relu2_f16(x, self.clamp_scale)
            else:
                c = self.clamp_scale * torch.tanh(x.float() / self.clamp_scale)
                x = torch.relu(c).square().to(x.dtype)
        out, _ = self.w2(x, skip_all_reduce=not reduce_out)
        return out


class MistralMXFP4RoutedExperts(nn.Module):
    """TP-sharded native SM70 MXFP4 routed experts (E=512, top_k=10, H=768, I_tp=4096/tp)."""

    def __init__(
        self,
        *,
        num_experts: int,
        top_k: int,
        latent_size: int,
        intermediate_size: int,
        clamp_scale: float,
        routed_scale: float,
        bias_space: str,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.latent_size = int(latent_size)
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        assert intermediate_size % self.tp_size == 0
        self.local_intermediate_size = intermediate_size // self.tp_size
        self.clamp_scale = float(clamp_scale)
        self.routed_scale = float(routed_scale)
        self.bias_on_logits = bias_space == "logit"
        self.prefix = prefix

        # CPU staging for fast bulk loading (avoids 57,344 individual CPU->GPU syncs)
        self._w1_cpu_q: Optional[torch.Tensor] = None
        self._w1_cpu_s: Optional[torch.Tensor] = None
        self._w2_cpu_q: Optional[torch.Tensor] = None
        self._w2_cpu_s: Optional[torch.Tensor] = None

        # Repacked SM70 CUDA buffers (populated by finalize_weights or .v100w loader)
        self.register_buffer("w1_q", torch.empty(0, dtype=torch.uint8), persistent=True)
        self.register_buffer("w1_s", torch.empty(0, dtype=torch.uint8), persistent=True)
        self.register_buffer("w2_q", torch.empty(0, dtype=torch.uint8), persistent=True)
        self.register_buffer("w2_s", torch.empty(0, dtype=torch.uint8), persistent=True)
        self._repacked = False

    def _ensure_cpu_staging(self) -> None:
        if self._w1_cpu_q is None:
            self._w1_cpu_q = torch.empty(
                (self.num_experts, self.local_intermediate_size, self.latent_size // 2),
                dtype=torch.uint8,
                device="cpu",
            )
            self._w1_cpu_s = torch.empty(
                (self.num_experts, self.local_intermediate_size, self.latent_size // 32),
                dtype=torch.uint8,
                device="cpu",
            )
            self._w2_cpu_q = torch.empty(
                (self.num_experts, self.latent_size, self.local_intermediate_size // 2),
                dtype=torch.uint8,
                device="cpu",
            )
            self._w2_cpu_s = torch.empty(
                (self.num_experts, self.latent_size, self.local_intermediate_size // 32),
                dtype=torch.uint8,
                device="cpu",
            )

    def load_expert_tensor(
        self, expert_id: int, proj: str, leaf: str, tensor: torch.Tensor
    ) -> None:
        self._ensure_cpu_staging()
        i_start = self.tp_rank * self.local_intermediate_size
        i_end = i_start + self.local_intermediate_size
        if proj == "w1":
            if leaf == "weight":
                self._w1_cpu_q[expert_id].copy_(tensor[i_start:i_end, :])
            else:
                self._w1_cpu_s[expert_id].copy_(tensor[i_start:i_end, :])
        else:
            if leaf == "weight":
                self._w2_cpu_q[expert_id].copy_(tensor[:, i_start // 2 : i_end // 2])
            else:
                self._w2_cpu_s[expert_id].copy_(tensor[:, i_start // 32 : i_end // 32])

    @torch.no_grad()
    def finalize_weights(self, device: torch.device) -> None:
        if self._repacked:
            return
        assert self._w1_cpu_q is not None and device.type == "cuda"
        w1_q_gpu = self._w1_cpu_q.to(device, non_blocking=False)
        w1_s_gpu = self._w1_cpu_s.to(device, non_blocking=False)
        self.w1_q, self.w1_s = repack_mxfp4(w1_q_gpu, w1_s_gpu)
        del w1_q_gpu, w1_s_gpu
        w2_q_gpu = self._w2_cpu_q.to(device, non_blocking=False)
        w2_s_gpu = self._w2_cpu_s.to(device, non_blocking=False)
        self.w2_q, self.w2_s = repack_mxfp4(w2_q_gpu, w2_s_gpu)
        del w2_q_gpu, w2_s_gpu
        # Release CPU staging immediately!
        self._w1_cpu_q = None
        self._w1_cpu_s = None
        self._w2_cpu_q = None
        self._w2_cpu_s = None
        self._repacked = True

    def forward(
        self,
        latent_x: torch.Tensor,
        router_logits: torch.Tensor,
        router_biases: torch.Tensor,
    ) -> torch.Tensor:
        topk_weights, topk_ids = router_topk10_sigmoid(
            router_logits,
            router_biases,
            self.routed_scale,
            self.bias_on_logits,
        )
        out = mxfp4_moe_forward(
            latent_x,
            self.w1_q,
            self.w1_s,
            self.w2_q,
            self.w2_s,
            topk_ids,
            topk_weights,
            self.clamp_scale,
        )
        if self.tp_size > 1:
            out = tensor_model_parallel_all_reduce(out)
        return out


class MistralLatentMoE(nn.Module):
    """Shortcut LatentMoE with MXFP4 routed experts + clamped ReLU2 shared expert."""

    def __init__(
        self,
        *,
        config: MistralLarge5Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        has_shortcut: bool = True,
        uses_wide_residual: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.latent_size = config.moe_latent_size
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        assert self.latent_size % self.tp_size == 0
        self.local_latent_size = self.latent_size // self.tp_size

        self.shortcut_wide_residual = (
            WideResidualReadout(config.num_residual_streams)
            if uses_wide_residual
            else None
        )
        self.shortcut_norm = (
            RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
            if has_shortcut
            else None
        )

        # Router gate: native model dtype (FP16 on SM70 -> fast cuBLAS + 64T topk10!)
        self.gate = ReplicatedLinear(
            self.hidden_size,
            config.n_routed_experts,
            bias=False,
            params_dtype=None,
            quant_config=None,
            prefix=add_prefix("gate", prefix),
        )
        self.router_biases = nn.Parameter(
            torch.zeros(config.n_routed_experts, dtype=torch.float32)
        )

        # Latent down-projection (replicated, tiny 3072 -> 768)
        self.routed_expert_down_proj = ReplicatedLinear(
            self.hidden_size,
            self.latent_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("routed_expert_down_proj", prefix),
        )
        self.routed_expert_norm = RMSNorm(self.latent_size, eps=config.rms_norm_eps)

        # Latent up-projection sharded along K (768/tp -> 3072, reduce_results=False)
        # so its partial sum merges with shared_experts.w2 partial sum into ONE AllReduce!
        self.routed_expert_up_proj = RowParallelLinear(
            self.latent_size,
            self.hidden_size,
            bias=False,
            input_is_parallel=True,
            reduce_results=False,
            quant_config=quant_config,
            prefix=add_prefix("routed_expert_up_proj", prefix),
        )

        self.experts = MistralMXFP4RoutedExperts(
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            latent_size=self.latent_size,
            intermediate_size=config.moe_intermediate_size,
            clamp_scale=config.activation_tanh_clamp_scale,
            routed_scale=config.routed_scaling_factor,
            bias_space=config.router_bias_space,
            prefix=add_prefix("experts", prefix),
        )

        self.shared_experts = ClampedReLU2FeedForward(
            hidden_size=self.hidden_size,
            intermediate_size=config.moe_intermediate_size * config.n_shared_experts,
            clamp_scale=config.activation_tanh_clamp_scale,
            quant_config=quant_config,
            prefix=add_prefix("shared_experts", prefix),
            reduce_results=False,
        )

    def forward_routed_partial(
        self, shortcut_normed: torch.Tensor, sp4_m_total: int = 0
    ) -> torch.Tensor:
        m = shortcut_normed.shape[0]
        if (
            shortcut_normed.is_cuda
            and shortcut_normed.dtype == torch.float16
            and self.gate.weight.dtype == torch.float16
        ):
            router_logits_f16 = F.linear(shortcut_normed, self.gate.weight)
            topk_weights, topk_ids = router_topk10_sigmoid_f16_fast(
                router_logits_f16,
                self.router_biases,
                self.experts.routed_scale,
                self.experts.bias_on_logits,
            )
        elif (
            shortcut_normed.is_cuda
            and shortcut_normed.dtype == torch.float16
            and self.gate.weight.dtype == torch.float32
            and 1 <= m <= 64
            and shortcut_normed.shape[1] % 256 == 0
        ):
            topk_weights, topk_ids = router_gemv_topk10_f32w(
                shortcut_normed,
                self.gate.weight,
                self.router_biases,
                self.experts.routed_scale,
                self.experts.bias_on_logits,
            )
        else:
            router_logits = F.linear(shortcut_normed.float(), self.gate.weight.float())
            topk_weights, topk_ids = router_topk10_sigmoid(
                router_logits,
                self.router_biases,
                self.experts.routed_scale,
                self.experts.bias_on_logits,
            )
        routed_in, _ = self.routed_expert_down_proj(shortcut_normed)
        if sp4_m_total > 0:
            # SP4: gather sharded [M_shard, 768] + packed [M_shard, 40] (ids+weights) over NV2!
            m_pad = m * 4
            routed_in_s = routed_in.contiguous()
            routed_in_pad = torch.empty(
                (m_pad, routed_in_s.shape[1]),
                dtype=routed_in_s.dtype,
                device=routed_in_s.device,
            )
            _nv2_p2p.all_gather_f16(routed_in_pad, routed_in_s)
            routed_in = routed_in_pad[:sp4_m_total]

            tk_s = torch.cat(
                [topk_ids.view(torch.float16), topk_weights.view(torch.float16)], dim=1
            ).contiguous()
            tk_pad = torch.empty(
                (m_pad, tk_s.shape[1]), dtype=torch.float16, device=tk_s.device
            )
            _nv2_p2p.all_gather_f16(tk_pad, tk_s)
            topk_ids = tk_pad[:sp4_m_total, :20].contiguous().view(torch.int32)
            topk_weights = tk_pad[:sp4_m_total, 20:].contiguous().view(torch.float32)

        routed_local = mxfp4_moe_forward(
            routed_in,
            self.experts.w1_q,
            self.experts.w1_s,
            self.experts.w2_q,
            self.experts.w2_s,
            topk_ids,
            topk_weights,
            self.experts.clamp_scale,
        )
        start = self.tp_rank * self.local_latent_size
        if self.tp_size == 4 and _nv2_p2p.can_push_ar_rmsnorm_slice(
            routed_local, start, self.local_latent_size
        ):
            routed_shard = _nv2_p2p.push_ar_rmsnorm_slice_f16(
                routed_local,
                self.routed_expert_norm.weight,
                start,
                self.local_latent_size,
                self.routed_expert_norm.variance_epsilon,
            )
        elif self.tp_size == 4 and _nv2_p2p.can_2shot_rmsnorm_slice(
            routed_local, start, self.local_latent_size
        ):
            routed_shard = _nv2_p2p.ar_2shot_rmsnorm_slice_f16(
                routed_local,
                self.routed_expert_norm.weight,
                start,
                self.local_latent_size,
                self.routed_expert_norm.variance_epsilon,
            )
        else:
            routed_latent = (
                tensor_model_parallel_all_reduce(routed_local)
                if self.tp_size > 1
                else routed_local
            )
            routed_latent = self.routed_expert_norm(routed_latent)
            if self.tp_size > 1:
                routed_shard = routed_latent[
                    :, start : start + self.local_latent_size
                ].contiguous()
            else:
                routed_shard = routed_latent
        routed_partial, _ = self.routed_expert_up_proj(routed_shard)
        return routed_partial

    def forward_partials(
        self,
        ffn_normed: torch.Tensor,
        shortcut_normed: torch.Tensor,
        sp4_m_total: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        routed_partial = self.forward_routed_partial(
            shortcut_normed, sp4_m_total=sp4_m_total
        )
        shared_partial = self.shared_experts(ffn_normed)
        return shared_partial, routed_partial

    def forward(
        self,
        ffn_normed: torch.Tensor,
        shortcut_normed: torch.Tensor,
    ) -> torch.Tensor:
        shared_partial, routed_partial = self.forward_partials(
            ffn_normed, shortcut_normed
        )
        combined = routed_partial + shared_partial
        if self.tp_size > 1:
            combined = tensor_model_parallel_all_reduce(combined)
        return combined

class MistralGDPAttention(nn.Module):
    """Mistral 5 Gated Delta Product (GDP) linear-attention mixer (num_householder=3)."""

    def __init__(
        self,
        *,
        config: MistralLarge5Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_id = int(layer_id)
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.num_householder = config.linear_num_householder
        self.decay_lower_bound = config.linear_decay_lower_bound
        self.rms_norm_eps = config.rms_norm_eps

        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        assert self.num_k_heads % self.tp_size == 0 and self.num_v_heads % self.tp_size == 0
        self.local_k_heads = self.num_k_heads // self.tp_size
        self.local_v_heads = self.num_v_heads // self.tp_size

        self.q_dim = self.num_k_heads * self.head_k_dim
        self.k_dim = self.num_k_heads * self.num_householder * self.head_k_dim
        self.v_dim = self.num_v_heads * self.num_householder * self.head_v_dim
        self.output_dim = self.num_v_heads * self.head_v_dim

        self.local_qkv_dim = (self.q_dim + self.k_dim + self.v_dim) // self.tp_size
        self.local_output_dim = self.output_dim // self.tp_size

        self.wqkv_gate = MergedColumnParallelLinear(
            self.hidden_size,
            [self.q_dim, self.k_dim, self.v_dim, self.output_dim],
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wqkv_gate", prefix),
        )
        self.w_decay_beta = MergedColumnParallelLinear(
            self.hidden_size,
            [self.num_v_heads, self.num_v_heads * self.num_householder],
            bias=False,
            quant_config=None,
            prefix=add_prefix("w_decay_beta", prefix),
        )
        self.o_proj = RowParallelLinear(
            self.output_dim,
            self.hidden_size,
            bias=False,
            input_is_parallel=True,
            reduce_results=True,
            quant_config=quant_config,
            prefix=add_prefix("o_proj", prefix),
        )

        # Depthwise causal conv1d weights stacked as [q_conv, k_conv, v_conv] per TP rank
        self.conv1d_weight = nn.Parameter(
            torch.empty(self.local_qkv_dim, self.conv_kernel_size)
        )
        self.A_log = nn.Parameter(torch.empty(self.local_v_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(self.local_v_heads, dtype=torch.float32))
        self.o_norm_weight = nn.Parameter(torch.empty(self.local_output_dim))

        set_weight_attrs(self.A_log, {"weight_loader": _sharded_1d_loader})
        set_weight_attrs(self.dt_bias, {"weight_loader": _sharded_1d_loader})
        set_weight_attrs(self.o_norm_weight, {"weight_loader": _sharded_1d_loader})

        self.linear_attn = RadixLinearAttention(
            layer_id=self.layer_id,
            num_q_heads=self.local_k_heads,
            num_k_heads=self.local_k_heads,
            num_v_heads=self.local_v_heads,
            head_q_dim=self.head_k_dim,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            conv_weights=self.conv1d_weight,
            bias=None,
            activation="silu",
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            num_householder=self.num_householder,
            decay_lower_bound=self.decay_lower_bound,
        )

    def load_conv1d_shard(self, shard_idx: int, loaded_weight: torch.Tensor) -> None:
        """Load q_conv1d (0), k_conv1d (1), or v_conv1d (2) into TP-sharded conv1d_weight."""
        sizes = [
            self.q_dim // self.tp_size,
            self.k_dim // self.tp_size,
            self.v_dim // self.tp_size,
        ]
        dst_off = sum(sizes[:shard_idx])
        local_sz = sizes[shard_idx]
        src_off = self.tp_rank * local_sz
        w = loaded_weight.squeeze(1) if loaded_weight.ndim == 3 else loaded_weight
        self.conv1d_weight.data[dst_off : dst_off + local_sz].copy_(
            w[src_off : src_off + local_sz].to(self.conv1d_weight.dtype)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        reduce_out: bool = True,
    ) -> torch.Tensor:
        qkv_gate, _ = self.wqkv_gate(hidden_states)
        is_pure_extend = (
            forward_batch.forward_mode.is_extend()
            and not forward_batch.forward_mode.is_target_verify()
            and not forward_batch.forward_mode.is_draft_extend_v2()
        )
        if (
            is_pure_extend
            and qkv_gate.is_cuda
            and qkv_gate.dtype == torch.float16
            and qkv_gate.stride(1) == 1
            and (qkv_gate.stride(0) % 8) == 0
        ):
            mixed_qkv = qkv_gate[:, : self.local_qkv_dim]
        else:
            mixed_qkv = qkv_gate[:, : self.local_qkv_dim].contiguous()
        gate = qkv_gate[:, self.local_qkv_dim :]

        if (
            hidden_states.is_cuda
            and hidden_states.dtype == torch.float16
            and 1 <= hidden_states.shape[0] <= 16
            and self.w_decay_beta.weight.dtype == torch.float16
        ):
            decay_beta = small_n_linear_f16(hidden_states, self.w_decay_beta.weight)
        else:
            decay_beta, _ = self.w_decay_beta(hidden_states)
        decay = decay_beta[:, : self.local_v_heads]
        beta = decay_beta[:, self.local_v_heads :]

        # Keep RadixLinearAttention.conv_weights bound to current parameter tensor
        self.linear_attn.conv_weights = self.conv1d_weight
        core_out = self.linear_attn(forward_batch, mixed_qkv, decay, beta)
        core_out = core_out.reshape(-1, self.local_output_dim)

        # Mamba2 grouped RMSNorm(x * silu(gate)) (norm_before_gate=False)
        if core_out.is_cuda and core_out.dtype == torch.float16:
            normed = rmsnorm_gated_mamba2_f16(
                core_out, gate, self.o_norm_weight, self.rms_norm_eps
            )
        else:
            xg = (core_out.float() * F.silu(gate.float())).view(
                -1, self.local_v_heads, self.head_v_dim
            )
            inv_rms = torch.rsqrt(xg.square().mean(dim=-1, keepdim=True) + self.rms_norm_eps)
            normed = (
                (xg * inv_rms).view(-1, self.local_output_dim) * self.o_norm_weight.float()
            ).to(core_out.dtype)

        out, _ = self.o_proj(normed, skip_all_reduce=not reduce_out)
        return out


_ML5_GRAPH_LOGITS_POOL: dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_ml5_graph_indexer_workspace(
    device: torch.device, rows: int, max_ctx: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    entry = _ML5_GRAPH_LOGITS_POOL.get(dev_idx)
    if entry is None or entry[0].shape[0] < rows or entry[0].shape[1] < max_ctx:
        cap_rows = max(16, rows)
        cap_ctx = max(32768, max_ctx)
        logits_buf = torch.empty((cap_rows, cap_ctx), dtype=torch.float32, device=device)
        zeros_buf = torch.zeros((cap_rows,), dtype=torch.int32, device=device)
        entry = (logits_buf, zeros_buf)
        _ML5_GRAPH_LOGITS_POOL[dev_idx] = entry
    return entry


class MistralLarge5Indexer(nn.Module):
    """NoPE 4-head x 128-dim Lightning Indexer producing top-2048 logical token indices."""

    def __init__(
        self,
        *,
        config: MistralLarge5Config,
        layer_id: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_id = int(layer_id)
        self.hidden_size = config.hidden_size
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.topk = int(config.index_topk or 2048)
        self.norm_eps = float(config.indexer_norm_eps)
        self.weights_scale = (self.head_dim ** -0.5) * (self.n_heads ** -0.5)

        self.q_input_norm = nn.LayerNorm(self.hidden_size, eps=self.norm_eps)
        self.wq_b = ReplicatedLinear(
            self.hidden_size,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=None,
            prefix=add_prefix("wq_b", prefix),
        )
        self.wk_weights_proj = ReplicatedLinear(
            self.hidden_size,
            self.head_dim + self.n_heads,
            bias=False,
            quant_config=None,
            prefix=add_prefix("wk_weights_proj", prefix),
        )
        self.k_norm = nn.LayerNorm(self.head_dim, eps=self.norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        select_row_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        attn_backend = get_attn_backend()
        indexer_metadata = get_qsa_indexer_metadata(
            attn_backend, self.layer_id, forward_batch
        )
        num_tokens = hidden_states.shape[0]
        if num_tokens == 0:
            return torch.empty((0, self.topk), dtype=torch.int32, device=hidden_states.device)

        if (
            hidden_states.is_cuda
            and hidden_states.dtype == torch.float16
            and 1 <= num_tokens <= 8
            and self.wk_weights_proj.weight.dtype == torch.float16
        ):
            kw = small_n_linear_f16(hidden_states, self.wk_weights_proj.weight)
        else:
            kw, _ = self.wk_weights_proj(hidden_states)
        k_raw = kw[:, : self.head_dim].contiguous()
        w = kw[:, self.head_dim :]

        pool = indexer_metadata.token_to_kv_pool
        out_cache_loc = getattr(indexer_metadata, "out_cache_loc", None)
        if out_cache_loc is None:
            out_cache_loc = forward_batch.out_cache_loc

        k_cache = pool.get_dsa_index_k_buffer(self.layer_id)
        num_valid = min(num_tokens, out_cache_loc.shape[0])
        if k_raw.is_cuda and k_raw.dtype == torch.float16 and k_cache.dtype == torch.float16:
            indexer_k_norm_write_f16(
                k_raw[:num_valid],
                self.k_norm.weight,
                self.k_norm.bias,
                out_cache_loc[:num_valid],
                k_cache,
                self.norm_eps,
            )
        else:
            k_normed = self.k_norm(k_raw[:num_valid])
            pool.set_dsa_index_k_buffer(
                self.layer_id, out_cache_loc[:num_valid], k_normed.unsqueeze(1)
            )

        is_paged = (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        )
        # When SM70 dense FA prefill handles the chunk, K is already committed
        # above; scoring and top-k selection are completely unused.
        if not is_paged and select_row_indices is None:
            from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
                use_sm70_qsa_dense_prefill,
            )

            if use_sm70_qsa_dense_prefill(forward_batch, hidden_states.device):
                return hidden_states.new_empty((num_tokens, 0), dtype=torch.int32)

        if select_row_indices is not None:
            q_src = hidden_states.index_select(0, select_row_indices)
            w = w.index_select(0, select_row_indices).contiguous()
            positions_sel = positions.index_select(0, select_row_indices)
        else:
            q_src = hidden_states
            w = w.contiguous()
            positions_sel = positions

        # Fast-exit short prefills (max_len <= topk) before q_input_norm & wq_b
        if not is_paged:
            seq_lens_pre = indexer_metadata.sequence_lengths.to(torch.int32)
            max_len_pre = int(
                indexer_metadata.host_value(
                    "ml5_prefill_max_seq_len",
                    lambda: int(seq_lens_pre.max().item()) if seq_lens_pre.numel() > 0 else 0,
                )
            )
            if max_len_pre <= self.topk:
                rows_pre = q_src.shape[0]
                table_pre = indexer_metadata.token_slot_table
                row_ends_pre = (positions_sel[:rows_pre].to(torch.int32) + 1).clamp(
                    min=0, max=table_pre.shape[1]
                )
                return indexer_short_topk(row_ends_pre, self.topk)

            # Replicated indexer on TP>1: shard rows across TP ranks (4x faster
            # q_input_norm, wq_b, HMMA logits, and top-k!) then all-gather int32 indices.
            tp_size = get_tensor_model_parallel_world_size()
            rows_total = q_src.shape[0]
            if tp_size > 1 and rows_total >= 256 and q_src.is_cuda:
                tp_rank = get_tensor_model_parallel_rank()
                per_rank = (rows_total + tp_size - 1) // tp_size
                lo = min(rows_total, tp_rank * per_rank)
                hi = min(rows_total, lo + per_rank)
                local_sel = torch.full(
                    (per_rank, self.topk), -1, dtype=torch.int32, device=q_src.device
                )
                if hi > lo:
                    q_in_sub = self.q_input_norm(q_src[lo:hi])
                    q_sub, _ = self.wq_b(q_in_sub)
                    q_sub = q_sub.view(hi - lo, self.n_heads, self.head_dim)
                    row_seq_ids_all = indexer_metadata.token_to_batch_idx.long()
                    if select_row_indices is not None:
                        row_seq_ids_all = row_seq_ids_all.index_select(0, select_row_indices)
                    local_sel[: hi - lo] = self._select_prefill(
                        q_sub,
                        w[lo:hi].contiguous(),
                        k_cache,
                        positions_sel[lo:hi],
                        indexer_metadata,
                        row_seq_ids_override=row_seq_ids_all[lo:hi],
                    )
                _used_nv2 = False
                if tp_size == 4 and _nv2_p2p.is_initialized():
                    _local_f16 = local_sel.view(torch.float16)
                    _gath_f16 = torch.empty(
                        (per_rank * tp_size, self.topk * 2),
                        dtype=torch.float16,
                        device=local_sel.device,
                    )
                    if _nv2_p2p.can_all_gather(_gath_f16, _local_f16):
                        _nv2_p2p.all_gather_f16(_gath_f16, _local_f16)
                        gathered = _gath_f16.view(torch.int32)[:rows_total].contiguous()
                        _used_nv2 = True
                if not _used_nv2:
                    from sglang.srt.distributed import tensor_model_parallel_all_gather

                    gathered = tensor_model_parallel_all_gather(local_sel, dim=0)[
                        :rows_total
                    ].contiguous()
                if (
                    os.environ.get("SGLANG_SM70_LOG_TOPK_OVERLAP") == "1"
                    and tp_rank == 0
                    and rows_total >= 512
                ):
                    _u4 = [int(gathered[k : k + 4].reshape(-1).unique().numel()) for k in range(0, min(rows_total, 256), 4)]
                    _u8 = [int(gathered[k : k + 8].reshape(-1).unique().numel()) for k in range(0, min(rows_total, 256), 8)]
                    logger.info(
                        "[TOPK_OVERLAP] L%d rows=%d max_len=%d mean_U4=%.1f mean_U8=%.1f",
                        self.layer_id, rows_total, max_len_pre,
                        sum(_u4) / max(len(_u4), 1), sum(_u8) / max(len(_u8), 1),
                    )
                return gathered

        q_in = self.q_input_norm(q_src)
        if (
            q_in.is_cuda
            and q_in.dtype == torch.float16
            and 1 <= q_in.shape[0] <= 8
            and self.wq_b.weight.dtype == torch.float16
        ):
            q = small_n_linear_f16(q_in, self.wq_b.weight)
        else:
            q, _ = self.wq_b(q_in)
        q = q.view(q_src.shape[0], self.n_heads, self.head_dim)

        if is_paged:
            return self._select_paged(
                q,
                w,
                k_cache,
                forward_batch,
                indexer_metadata,
                select_row_indices=select_row_indices,
            )
        return self._select_prefill(
            q,
            w,
            k_cache,
            positions_sel,
            indexer_metadata,
            select_row_indices=select_row_indices,
        )

    def _select_paged(
        self,
        q: torch.Tensor,
        w: torch.Tensor,
        k_cache: torch.Tensor,
        forward_batch: ForwardBatch,
        indexer_metadata,
        select_row_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seq_lens = indexer_metadata.sequence_lengths.to(torch.int32)
        rows = q.shape[0]
        if select_row_indices is not None:
            seq_lens_sel = seq_lens.index_select(0, select_row_indices)
        else:
            seq_lens_sel = seq_lens[:rows]
        if indexer_metadata.is_cuda_graph:
            attn_backend = get_attn_backend()
            full_be = getattr(attn_backend, "full_attn_backend", attn_backend)
            req_to_tok = getattr(full_be, "req_to_token", None)
            row_req = indexer_metadata.req_pool_indices
            if req_to_tok is None or row_req is None:
                return indexer_short_topk(seq_lens_sel, self.topk)
            row_req_sel = (
                row_req.index_select(0, select_row_indices).to(torch.int32)
                if select_row_indices is not None
                else row_req[:rows].to(torch.int32)
            )
            max_ctx = int(req_to_tok.shape[1])
            logits_buf, zeros_buf = _get_ml5_graph_indexer_workspace(
                q.device, rows, max_ctx
            )
            indexer_paged_logits_4h128_graph(
                q,
                w,
                k_cache,
                req_to_tok,
                row_req_sel,
                seq_lens_sel,
                logits_buf[:rows, :max_ctx],
                self.topk,
                self.weights_scale,
            )
            return qsa_fast_topk(
                logits_buf[:rows, :max_ctx],
                zeros_buf[:rows],
                seq_lens_sel,
                topk=self.topk,
            )

        table = indexer_metadata.token_slot_table
        row_ids_all = indexer_metadata.token_to_batch_idx
        row_ids = (
            row_ids_all.index_select(0, select_row_indices).to(torch.int32)
            if select_row_indices is not None
            else row_ids_all[:rows].to(torch.int32)
        )

        max_len = int(
            indexer_metadata.host_value(
                "ml5_max_seq_len",
                lambda: int(seq_lens_sel.max().item()) if rows > 0 else 0,
            )
        )
        if max_len <= self.topk:
            return indexer_short_topk(seq_lens_sel, self.topk)

        logits = indexer_paged_logits_4h128(
            q,
            w,
            k_cache,
            table,
            row_ids,
            seq_lens_sel,
            max_len,
            self.weights_scale,
        )
        return qsa_fast_topk(
            logits, torch.zeros_like(seq_lens_sel), seq_lens_sel, topk=self.topk
        )

    def _select_prefill(
        self,
        q: torch.Tensor,
        w: torch.Tensor,
        k_cache: torch.Tensor,
        positions: torch.Tensor,
        indexer_metadata,
        select_row_indices: Optional[torch.Tensor] = None,
        row_seq_ids_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seq_lens = indexer_metadata.sequence_lengths.to(torch.int32)
        table = indexer_metadata.token_slot_table
        if row_seq_ids_override is not None:
            row_seq_ids = row_seq_ids_override
        else:
            row_seq_ids = indexer_metadata.token_to_batch_idx.long()
            if select_row_indices is not None:
                row_seq_ids = row_seq_ids.index_select(0, select_row_indices)
        rows = q.shape[0]
        row_ends_all = (positions[:rows].to(torch.int32) + 1).clamp(min=0, max=table.shape[1])

        max_len = int(
            indexer_metadata.host_value(
                "ml5_prefill_max_seq_len",
                lambda: int(seq_lens.max().item()) if seq_lens.numel() > 0 else 0,
            )
        )
        if max_len <= self.topk:
            return indexer_short_topk(row_ends_all, self.topk)

        output = torch.full((rows, self.topk), -1, dtype=torch.int32, device=q.device)
        seq_lens_cpu = indexer_metadata.host_value(
            "ml5_prefill_seqlens_cpu", lambda: seq_lens.detach().cpu().tolist()
        )
        single_seq = len(seq_lens_cpu) == 1
        for sid, slen in enumerate(seq_lens_cpu):
            if slen <= 0:
                continue
            if single_seq:
                n_rows_sid = rows
                r_ends = row_ends_all
                row_indices = None
            else:
                row_mask = row_seq_ids == sid
                if not bool(row_mask.any()):
                    continue
                row_indices = row_mask.nonzero(as_tuple=True)[0]
                n_rows_sid = int(row_indices.numel())
                r_ends = row_ends_all.index_select(0, row_indices)
            if slen <= self.topk:
                short_sel = indexer_short_topk(r_ends, self.topk)
                if single_seq:
                    return short_sel
                output.index_copy_(0, row_indices, short_sel)
                continue
            slots = table[sid, :slen].long()
            k_seq = k_cache.index_select(0, slots).squeeze(1).contiguous()  # [slen, 128]
            use_fused_hmma = (
                q.is_cuda
                and q.dtype == torch.float16
                and k_seq.dtype == torch.float16
                and self.n_heads == 4
                and self.head_dim == 128
            )
            if use_fused_hmma and self.topk == 2048 and os.environ.get("SGLANG_SM70_IDX_BMAX16", "1") != "0":
                if single_seq:
                    w_scaled = (w.float() * self.weights_scale).contiguous()
                    sel = indexer_topk2048_4h128_hmma_bmax16(q, k_seq, w_scaled, r_ends)
                    return sel
                q_sel = q.index_select(0, row_indices).contiguous()
                w_sel = (w.index_select(0, row_indices).float() * self.weights_scale).contiguous()
                sel = indexer_topk2048_4h128_hmma_bmax16(q_sel, k_seq, w_sel, r_ends)
                output.index_copy_(0, row_indices, sel)
            elif use_fused_hmma:
                raw_chunk = (128 * 1024 * 1024) // max(slen, 1)
                chunk_rows_max = max(64, (raw_chunk // 64) * 64)
                w_all_scaled = (w.float() * self.weights_scale).contiguous() if single_seq else None
                zeros_max = torch.zeros((min(n_rows_sid, chunk_rows_max),), dtype=torch.int32, device=q.device)
                for s0 in range(0, n_rows_sid, chunk_rows_max):
                    s1 = min(n_rows_sid, s0 + chunk_rows_max)
                    if single_seq:
                        q_sub = q[s0:s1].contiguous()
                        w_sub = w_all_scaled[s0:s1]
                        sub_ends = r_ends[s0:s1].contiguous()
                        logits = indexer_logits_4h128_hmma(q_sub, k_seq, w_sub, sub_ends)
                        sel = qsa_fast_topk(logits, zeros_max[: s1 - s0], sub_ends, topk=self.topk)
                        output[s0:s1].copy_(sel)
                    else:
                        sub_idx = row_indices[s0:s1]
                        q_sub = q.index_select(0, sub_idx).contiguous()
                        w_sub = (w.index_select(0, sub_idx).float() * self.weights_scale).contiguous()
                        sub_ends = r_ends[s0:s1].contiguous()
                        logits = indexer_logits_4h128_hmma(q_sub, k_seq, w_sub, sub_ends)
                        sel = qsa_fast_topk(logits, zeros_max[: s1 - s0], sub_ends, topk=self.topk)
                        output.index_copy_(0, sub_idx, sel)
            else:
                k_seq_t = k_seq.transpose(0, 1).contiguous()  # [128, slen]
                chunk_rows_max = max(1, (8 * 1024 * 1024) // max(slen, 1))
                for s0 in range(0, row_indices.numel(), chunk_rows_max):
                    sub_idx = row_indices[s0 : s0 + chunk_rows_max]
                    q_sub = q.index_select(0, sub_idx)  # [C, 4, 128]
                    w_sub = (w.index_select(0, sub_idx).float() * self.weights_scale).contiguous()
                    dots_f16 = torch.matmul(q_sub.transpose(0, 1), k_seq_t)
                    logits = indexer_relu_weighted_sum_4h(dots_f16, w_sub)
                    sub_ends = r_ends[s0 : s0 + chunk_rows_max]
                    sel = qsa_fast_topk(
                        logits, torch.zeros_like(sub_ends), sub_ends, topk=self.topk
                    )
                    output.index_copy_(0, sub_idx, sel)
        return output


class MistralSparseMQAAttention(nn.Module):
    """DSA Sparse MQA Attention (16Q/1KV, head_dim=256, NoPE)."""

    def __init__(
        self,
        *,
        config: MistralLarge5Config,
        layer_id: int,
        has_indexer: bool = True,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_id = int(layer_id)
        self.hidden_size = config.hidden_size
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scaling = self.head_dim ** -0.5

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.num_heads = self.qkv_proj.num_heads
        self.num_kv_heads = self.qkv_proj.num_kv_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            input_is_parallel=True,
            reduce_results=True,
            quant_config=quant_config,
            prefix=add_prefix("o_proj", prefix),
        )

        self.indexer = (
            MistralLarge5Indexer(
                config=config,
                layer_id=layer_id,
                prefix=add_prefix("indexer", prefix),
            )
            if has_indexer
            else None
        )

        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        select_row_indices: Optional[torch.Tensor] = None,
        reduce_out: bool = True,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        attn_kwargs: dict[str, Any] = {}
        if self.indexer is not None:
            attn_kwargs["topk_indices"] = self.indexer(
                hidden_states,
                positions,
                forward_batch,
                select_row_indices=select_row_indices,
            )
        if select_row_indices is not None:
            attn_kwargs["select_row_indices"] = select_row_indices
        attn_out = self.attn(q, k, v, forward_batch, **attn_kwargs)
        out, _ = self.o_proj(attn_out, skip_all_reduce=not reduce_out)
        return out


class MistralLarge5DecoderLayer(nn.Module):
    """One fused ML5 wide-residual block: mixer (GDP or DSA) + optional Dense/Shortcut-MoE."""

    def __init__(
        self,
        *,
        config: MistralLarge5Config,
        spec: MistralLarge5LayerSpec,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.spec = spec
        self.layer_id = spec.layer_idx
        self.tp_size = get_tensor_model_parallel_world_size()
        self.rms_norm_eps = config.rms_norm_eps
        num_streams = config.num_residual_streams
        max_forget = config.wide_residual_max_forget

        self.input_layernorm = RMSNorm(config.hidden_size, eps=self.rms_norm_eps)
        self.attention_wide_residual = WideResidualConnection(num_streams, max_forget)

        if spec.is_linear_attention:
            self.self_attn: nn.Module = MistralGDPAttention(
                config=config,
                layer_id=self.layer_id,
                quant_config=quant_config,
                prefix=add_prefix("self_attn", prefix),
            )
        else:
            self.self_attn = MistralSparseMQAAttention(
                config=config,
                layer_id=self.layer_id,
                has_indexer=spec.has_indexer,
                quant_config=quant_config,
                prefix=add_prefix("self_attn", prefix),
            )

        self.post_attention_layernorm: Optional[RMSNorm] = None
        self.ffn_wide_residual: Optional[WideResidualConnection] = None
        self.mlp: Optional[nn.Module] = None
        if spec.has_ffn:
            self.post_attention_layernorm = RMSNorm(
                config.hidden_size, eps=self.rms_norm_eps
            )
            self.ffn_wide_residual = WideResidualConnection(num_streams, max_forget)
            if spec.is_moe:
                self.mlp = MistralLatentMoE(
                    config=config,
                    quant_config=quant_config,
                    prefix=add_prefix("mlp", prefix),
                    has_shortcut=True,
                    uses_wide_residual=True,
                )
            else:
                self.mlp = ClampedReLU2FeedForward(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.intermediate_size,
                    clamp_scale=config.activation_tanh_clamp_scale,
                    quant_config=quant_config,
                    prefix=add_prefix("mlp", prefix),
                    reduce_results=True,
                )

    def get_input_read_spec(self):
        if isinstance(self.mlp, MistralLatentMoE):
            return (
                self.attention_wide_residual.read_logit,
                self.input_layernorm.weight,
                self.rms_norm_eps,
                self.mlp.shortcut_wide_residual.read_logit,
                self.mlp.shortcut_norm.weight,
                self.rms_norm_eps,
            )
        return (
            self.attention_wide_residual.read_logit,
            self.input_layernorm.weight,
            self.rms_norm_eps,
            None,
            None,
            self.rms_norm_eps,
        )

    def forward(
        self,
        positions: torch.Tensor,
        residual_streams: torch.Tensor,
        forward_batch: ForwardBatch,
        normed_mixer: torch.Tensor,
        normed_shortcut: Optional[torch.Tensor],
        next_read_spec: Tuple[
            torch.Tensor,
            torch.Tensor,
            float,
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            float,
        ],
        sp4_m_total: int = 0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        use_nv2_sp4 = sp4_m_total > 0
        use_nv2_wide = (
            (not use_nv2_sp4)
            and self.tp_size == 4
            and _nv2_p2p.can_push_ar_wide(normed_mixer, residual_streams)
        )
        skip_ar = use_nv2_sp4 or use_nv2_wide

        # 1. Mixer (GDP or DSA)
        if isinstance(self.self_attn, MistralGDPAttention):
            mixer_out = self.self_attn(
                normed_mixer, forward_batch, reduce_out=not skip_ar
            )
        else:
            mixer_out = self.self_attn(
                normed_mixer, positions, forward_batch, reduce_out=not skip_ar
            )

        # 2. Optional FFN / Shortcut LatentMoE
        if self.mlp is not None:
            assert self.ffn_wide_residual is not None
            assert self.post_attention_layernorm is not None
            if use_nv2_sp4:
                ffn_normed, _ = _nv2_p2p.sp4_wide_write_read_rmsnorm_f16(
                    mixer_out,
                    residual_streams,
                    self.attention_wide_residual.write_logit,
                    self.attention_wide_residual.retention_logit,
                    self.ffn_wide_residual.read_logit,
                    self.post_attention_layernorm.weight,
                    self.rms_norm_eps,
                    self.attention_wide_residual.max_forget,
                )
                if isinstance(self.mlp, MistralLatentMoE):
                    assert normed_shortcut is not None
                    p1, p2 = self.mlp.forward_partials(
                        ffn_normed, normed_shortcut, sp4_m_total=sp4_m_total
                    )
                else:
                    p1 = self.mlp(ffn_normed, reduce_out=False)
                    p2 = None
                next_m, next_s = _nv2_p2p.sp4_wide_write_read_rmsnorm_f16(
                    p1,
                    residual_streams,
                    self.ffn_wide_residual.write_logit,
                    self.ffn_wide_residual.retention_logit,
                    next_read_spec[0],
                    next_read_spec[1],
                    next_read_spec[2],
                    self.ffn_wide_residual.max_forget,
                    partial2=p2,
                    read_logit2=next_read_spec[3],
                    norm_w2=next_read_spec[4],
                    eps2=next_read_spec[5],
                )
                return next_m, (next_s if next_read_spec[3] is not None else None)

            if use_nv2_wide:
                ffn_normed, _ = _nv2_p2p.push_ar_wide_write_read_rmsnorm_f16(
                    mixer_out,
                    residual_streams,
                    self.attention_wide_residual.write_logit,
                    self.attention_wide_residual.retention_logit,
                    self.ffn_wide_residual.read_logit,
                    self.post_attention_layernorm.weight,
                    self.rms_norm_eps,
                    self.attention_wide_residual.max_forget,
                )
                if isinstance(self.mlp, MistralLatentMoE):
                    assert normed_shortcut is not None
                    p1, p2 = self.mlp.forward_partials(ffn_normed, normed_shortcut)
                else:
                    p1 = self.mlp(ffn_normed, reduce_out=False)
                    p2 = None
                next_m, next_s = _nv2_p2p.push_ar_wide_write_read_rmsnorm_f16(
                    p1,
                    residual_streams,
                    self.ffn_wide_residual.write_logit,
                    self.ffn_wide_residual.retention_logit,
                    next_read_spec[0],
                    next_read_spec[1],
                    next_read_spec[2],
                    self.ffn_wide_residual.max_forget,
                    partial2=p2,
                    read_logit2=next_read_spec[3],
                    norm_w2=next_read_spec[4],
                    eps2=next_read_spec[5],
                )
                return next_m, next_s

            ffn_normed, _ = wide_residual_write_read_rmsnorm(
                residual_streams,
                self.ffn_wide_residual.read_logit,
                self.post_attention_layernorm.weight,
                self.rms_norm_eps,
                update=mixer_out,
                write_logit=self.attention_wide_residual.write_logit,
                retention_logit=self.attention_wide_residual.retention_logit,
                max_forget=self.attention_wide_residual.max_forget,
            )
            if isinstance(self.mlp, MistralLatentMoE):
                assert normed_shortcut is not None
                ffn_out = self.mlp(ffn_normed, normed_shortcut)
            else:
                ffn_out = self.mlp(ffn_normed)
            next_m, next_s = wide_residual_write_read_rmsnorm(
                residual_streams,
                next_read_spec[0],
                next_read_spec[1],
                next_read_spec[2],
                update=ffn_out,
                write_logit=self.ffn_wide_residual.write_logit,
                retention_logit=self.ffn_wide_residual.retention_logit,
                max_forget=self.ffn_wide_residual.max_forget,
                read_logit2=next_read_spec[3],
                norm_w2=next_read_spec[4],
                eps2=next_read_spec[5],
            )
            return next_m, (next_s if next_read_spec[3] is not None else None)

        # Mixer-only block
        if use_nv2_sp4:
            next_m, next_s = _nv2_p2p.sp4_wide_write_read_rmsnorm_f16(
                mixer_out,
                residual_streams,
                self.attention_wide_residual.write_logit,
                self.attention_wide_residual.retention_logit,
                next_read_spec[0],
                next_read_spec[1],
                next_read_spec[2],
                self.attention_wide_residual.max_forget,
                read_logit2=next_read_spec[3],
                norm_w2=next_read_spec[4],
                eps2=next_read_spec[5],
            )
            return next_m, (next_s if next_read_spec[3] is not None else None)

        if use_nv2_wide:
            next_m, next_s = _nv2_p2p.push_ar_wide_write_read_rmsnorm_f16(
                mixer_out,
                residual_streams,
                self.attention_wide_residual.write_logit,
                self.attention_wide_residual.retention_logit,
                next_read_spec[0],
                next_read_spec[1],
                next_read_spec[2],
                self.attention_wide_residual.max_forget,
                read_logit2=next_read_spec[3],
                norm_w2=next_read_spec[4],
                eps2=next_read_spec[5],
            )
            return next_m, next_s

        next_m, next_s = wide_residual_write_read_rmsnorm(
            residual_streams,
            next_read_spec[0],
            next_read_spec[1],
            next_read_spec[2],
            update=mixer_out,
            write_logit=self.attention_wide_residual.write_logit,
            retention_logit=self.attention_wide_residual.retention_logit,
            max_forget=self.attention_wide_residual.max_forget,
            read_logit2=next_read_spec[3],
            norm_w2=next_read_spec[4],
            eps2=next_read_spec[5],
        )
        return next_m, (next_s if next_read_spec[3] is not None else None)

class MistralLarge5Model(nn.Module):
    def __init__(
        self,
        *,
        config: MistralLarge5Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_specs = get_ml5_layer_specs(config)
        self.num_residual_streams = config.num_residual_streams
        self.residual_in_fp32 = bool(
            getattr(config, "residual_in_fp32", False)
            or os.environ.get("SGLANG_NEMOCHONK_RESIDUAL_FP32", "0") == "1"
        )

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.layers = nn.ModuleList(
            [
                MistralLarge5DecoderLayer(
                    config=config,
                    spec=spec,
                    quant_config=quant_config,
                    prefix=add_prefix(f"layers.{spec.layer_idx}", prefix),
                )
                for spec in self.layer_specs
            ]
        )
        self.wide_residual_readout = WideResidualReadout(self.num_residual_streams)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self._read_specs: List[Tuple[Any, ...]] = []
        self._build_read_specs()

    def _build_read_specs(self) -> None:
        self._read_specs = [layer.get_input_read_spec() for layer in self.layers]
        self._read_specs.append(
            (
                self.wide_residual_readout.read_logit,
                self.norm.weight,
                self.config.rms_norm_eps,
                None,
                None,
                self.config.rms_norm_eps,
            )
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden_states = (
            input_embeds if input_embeds is not None else self.embed_tokens(input_ids)
        )
        if self.residual_in_fp32:
            hidden_states = hidden_states.float()

        m_total = int(hidden_states.shape[0])
        use_nv2_sp4 = (
            os.environ.get("SGLANG_SM70_NV2_SP4", "1") != "0"
            and not self.residual_in_fp32
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.float16
            and hidden_states.ndim == 2
            and hidden_states.shape[1] == 3072
            and m_total > 512
            and get_tensor_model_parallel_world_size() == 4
            and _nv2_p2p.is_initialized()
            and ((m_total + 3) // 4) * 4 * 3072 * 2 <= _nv2_p2p.MAX_PULL_BYTES
        )

        r0 = self._read_specs[0]
        if use_nv2_sp4:
            m_shard = (m_total + 3) // 4
            tp_rank = get_tensor_model_parallel_rank()
            lo = tp_rank * m_shard
            hi = min(m_total, lo + m_shard)
            if hi - lo == m_shard:
                hs_local = hidden_states[lo:hi]
            else:
                hs_local = torch.zeros(
                    (m_shard, 3072), dtype=torch.float16, device=hidden_states.device
                )
                if hi > lo:
                    hs_local[: hi - lo].copy_(hidden_states[lo:hi])
            residual_streams = hs_local.repeat(
                1, self.num_residual_streams
            ).contiguous()
            nm_shard, ns_shard = wide_residual_write_read_rmsnorm(
                residual_streams,
                r0[0],
                r0[1],
                r0[2],
                read_logit2=r0[3],
                norm_w2=r0[4],
                eps2=r0[5],
            )
            nm_pad = torch.empty(
                (m_shard * 4, 3072), dtype=torch.float16, device=hidden_states.device
            )
            _nv2_p2p.all_gather_f16(nm_pad, nm_shard)
            normed_mixer = nm_pad[:m_total]
            normed_shortcut = ns_shard if r0[3] is not None else None
            sp4_arg = m_total
        else:
            residual_streams = hidden_states.repeat(
                1, self.num_residual_streams
            ).contiguous()
            normed_mixer, normed_shortcut = wide_residual_write_read_rmsnorm(
                residual_streams,
                r0[0],
                r0[1],
                r0[2],
                read_logit2=r0[3],
                norm_w2=r0[4],
                eps2=r0[5],
            )
            if r0[3] is None:
                normed_shortcut = None
            sp4_arg = 0

        for i, layer in enumerate(self.layers):
            normed_mixer, normed_shortcut = layer(
                positions=positions,
                residual_streams=residual_streams,
                forward_batch=forward_batch,
                normed_mixer=normed_mixer,
                normed_shortcut=normed_shortcut,
                next_read_spec=self._read_specs[i + 1],
                sp4_m_total=sp4_arg,
            )
        return normed_mixer

def _map_subname(rest: str) -> str:
    m = _CONNECTION_LOGIT_RE.match(rest)
    if m is not None:
        branch, kind = m.groups()
        if branch == "attention":
            return f"attention_wide_residual.{kind}_logit"
        if branch == "ffn":
            return f"ffn_wide_residual.{kind}_logit"
        return f"mlp.shortcut_wide_residual.{kind}_logit"
    if rest.startswith("attention_norm."):
        return "input_layernorm." + rest[len("attention_norm.") :]
    if rest.startswith("ffn_norm."):
        return "post_attention_layernorm." + rest[len("ffn_norm.") :]
    if rest.startswith("shortcut_moe_pre_norm."):
        return "mlp.shortcut_norm." + rest[len("shortcut_moe_pre_norm.") :]
    if rest == "attention.decay.A_log":
        return "self_attn.A_log"
    if rest == "attention.decay.dt_bias":
        return "self_attn.dt_bias"
    if rest == "attention.o_norm.weight":
        return "self_attn.o_norm_weight"
    if rest.startswith("attention.wo."):
        return "self_attn.o_proj." + rest[len("attention.wo.") :]
    if rest.startswith("attention."):
        return "self_attn." + rest[len("attention.") :]
    if rest.startswith("ffn.ffn."):
        return "mlp." + rest[len("ffn.ffn.") :]
    if rest.startswith("feed_forward."):
        return "mlp." + rest[len("feed_forward.") :]
    if rest.startswith(
        ("gate.", "router_biases", "routed_expert_", "shared_experts.", "experts.")
    ):
        return f"mlp.{rest}"
    return rest


class MistralLarge5ForCausalLM(nn.Module):
    """Mistral 5 / NemoChonk CausalLM for SGLang-V100."""

    def __init__(
        self,
        config: MistralLarge5Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.model = MistralLarge5Model(
            config=config,
            quant_config=quant_config,
            prefix=add_prefix("model", prefix),
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(config)

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight

    def set_embed_and_head(self, embed, head):
        del self.model.embed_tokens.weight
        del self.lm_head.weight
        self.model.embed_tokens.weight = embed
        self.lm_head.weight = head
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ):
        hidden_states = self.model(input_ids, positions, forward_batch, input_embeds)
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        sublayer_blocks = blocks_of_sublayers(self.config.hybrid_layer_pattern)
        params_dict = dict(self.named_parameters())
        loaded: Set[str] = set()

        # Stacked module map for GDP and DSA projections
        gdp_qkv_map = {"wq": 0, "wk": 1, "wv": 2, "wo_gate": 3}
        gdp_db_map = {"w_decay": 0, "w_beta": 1}
        gdp_conv_map = {"q_conv1d": 0, "k_conv1d": 1, "v_conv1d": 2}
        dsa_qkv_map = {"wq": "q", "wk": "k", "wv": "v"}
        idx_kw_map = {"wk": 0, "weights_proj": 1}

        expert_count = 0
        for raw_name, weight in weights:
            if raw_name.startswith(_SKIP_PREFIXES):
                continue
            if raw_name.endswith((".qscale_weight", ".qscale_act")) or "image_tokens_fake_quantizer" in raw_name:
                continue

            if raw_name in ("tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight"):
                p = params_dict["model.embed_tokens.weight"]
                getattr(p, "weight_loader", default_weight_loader)(p, weight)
                loaded.add("model.embed_tokens.weight")
                continue
            if raw_name == "norm.weight":
                p = params_dict["model.norm.weight"]
                default_weight_loader(p, weight)
                loaded.add("model.norm.weight")
                continue
            if raw_name == "output.weight":
                p = params_dict["lm_head.weight"]
                getattr(p, "weight_loader", default_weight_loader)(p, weight)
                loaded.add("lm_head.weight")
                continue
            if raw_name == "wide_residual_readout.read_logit":
                p = params_dict["model.wide_residual_readout.read_logit"]
                p.data.copy_(weight.float())
                loaded.add("model.wide_residual_readout.read_logit")
                continue

            m = _SUBLAYER_WEIGHT_RE.match(raw_name)
            if m is None:
                logger.warning("Skipping unrecognized ML5 weight: %s", raw_name)
                continue

            sub_idx = int(m.group(1))
            rest = m.group(2)
            block_idx = sublayer_blocks[sub_idx]
            layer: MistralLarge5DecoderLayer = self.model.layers[block_idx]

            # 1. MXFP4 routed experts (fast path — 57,344 tensors!)
            if rest.startswith("experts."):
                em = _EXPERT_WEIGHT_RE.match(rest)
                if em is not None:
                    e_id = int(em.group(1))
                    proj = em.group(2)
                    leaf = em.group(3)
                    assert isinstance(layer.mlp, MistralLatentMoE)
                    layer.mlp.experts.load_expert_tensor(e_id, proj, leaf, weight)
                    expert_count += 1
                    continue

            mapped_rest = _map_subname(rest)

            # 2. GDP stacked weights
            if isinstance(layer.self_attn, MistralGDPAttention) and mapped_rest.startswith("self_attn."):
                sub = mapped_rest[len("self_attn.") :]
                mod_name, _, leaf = sub.partition(".")
                if mod_name in gdp_qkv_map and leaf == "weight":
                    p = params_dict[f"model.layers.{block_idx}.self_attn.wqkv_gate.weight"]
                    p.weight_loader(p, weight, gdp_qkv_map[mod_name])
                    loaded.add(f"model.layers.{block_idx}.self_attn.wqkv_gate.weight")
                    continue
                if mod_name in gdp_db_map and leaf == "weight":
                    p = params_dict[f"model.layers.{block_idx}.self_attn.w_decay_beta.weight"]
                    p.weight_loader(p, weight, gdp_db_map[mod_name])
                    loaded.add(f"model.layers.{block_idx}.self_attn.w_decay_beta.weight")
                    continue
                if mod_name in gdp_conv_map and leaf == "weight":
                    layer.self_attn.load_conv1d_shard(gdp_conv_map[mod_name], weight)
                    loaded.add(f"model.layers.{block_idx}.self_attn.conv1d_weight")
                    continue

            # 3. DSA stacked weights
            if isinstance(layer.self_attn, MistralSparseMQAAttention) and mapped_rest.startswith("self_attn."):
                sub = mapped_rest[len("self_attn.") :]
                mod_name, _, leaf = sub.partition(".")
                if mod_name in dsa_qkv_map and leaf == "weight":
                    p = params_dict[f"model.layers.{block_idx}.self_attn.qkv_proj.weight"]
                    p.weight_loader(p, weight, dsa_qkv_map[mod_name])
                    loaded.add(f"model.layers.{block_idx}.self_attn.qkv_proj.weight")
                    continue
                if sub.startswith("indexer."):
                    isub = sub[len("indexer.") :]
                    imod, _, ileaf = isub.partition(".")
                    if imod in idx_kw_map and ileaf == "weight":
                        p = params_dict[
                            f"model.layers.{block_idx}.self_attn.indexer.wk_weights_proj.weight"
                        ]
                        idx_mod = layer.self_attn.indexer
                        if idx_kw_map[imod] == 0:
                            p.data[: idx_mod.head_dim].copy_(weight.to(p.dtype))
                        else:
                            p.data[idx_mod.head_dim :].copy_(weight.to(p.dtype))
                        loaded.add(
                            f"model.layers.{block_idx}.self_attn.indexer.wk_weights_proj.weight"
                        )
                        continue

            full_name = f"model.layers.{block_idx}.{mapped_rest}"
            if full_name not in params_dict:
                raise KeyError(f"Unmapped ML5 parameter: raw={raw_name} -> {full_name}")
            param = params_dict[full_name]
            if param.dtype == torch.float32 and weight.dtype != torch.float32:
                weight = weight.float()
            loader = getattr(param, "weight_loader", default_weight_loader)
            loader(param, weight)
            loaded.add(full_name)

        missing = set(params_dict.keys()) - loaded
        if missing:
            raise ValueError(f"Missing ML5 target parameters ({len(missing)}): {sorted(missing)[:20]}")

        # Repack all 28 MoE layers into SM70 coalesced MXFP4 format (~120 ms total!)
        dev = self.model.embed_tokens.weight.device
        for layer in self.model.layers:
            if isinstance(layer.mlp, MistralLatentMoE):
                layer.mlp.experts.finalize_weights(dev)

        logger.info(
            "MistralLarge5ForCausalLM loaded %d dense params + %d MXFP4 expert tensors (repacked on SM70).",
            len(loaded),
            expert_count,
        )
        return loaded


EntryClass = [MistralLarge5ForCausalLM]
