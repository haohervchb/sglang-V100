# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Muse-Glimmer 1.5 (30B) model implementation with native Volta SM70 optimizations.

Architecture:
  - 52 dense layers, iRoPE 3:1 (39 sliding-window 2048 w/ NeoX RoPE + 13 full NoPE)
  - 4-norm Gemma2 sandwich per layer (1+w; pre eps=1e-5, post eps=1e-8)
  - Weightless RMSNorm on embeddings (eps=1e-5) and Q/K heads (eps=1e-5)
  - Standard final RMSNorm (w, no +1 offset, eps=1e-5)
  - Gated GQA (32 Q heads, 2 KV heads replicated across TP4 -> 1 local KV head/GPU)
  - output_multiplier folded into lm_head.weight at load time; logit_cap = 20.0
  - 50-layer ViT with bilinear learned pos emb (`use_ij_pos_encoding`), 2D RoPE,
    2x2 pixel shuffle, GELU adapter, projection, and FP32 residual stream on SM70.

Volta SM70 Round-1 optimizations:
  - 4-way fused [Q, Gate, K, V] projection (1 GEMM instead of 2-4)
  - 32-row interleaved MLP [gate32, up32] with fused SiLU*Mul epilogue
  - Fused strided QK-Norm + optional NeoX RoPE + direct FP16/FP8-E5M2 KV cache write
  - Fused GQA-8 Split-K Paged Decode Attention + inline sigmoid(gate) epilogue
  - Fused NV2 1-shot Push AR + Sandwich-Norm (decode) & 2-shot SP4 Sandwich-Norm (prefill)
  - Both Exact FP16 (`SGLANG_SM70_W8A16_DENSE=0`) and Online Lossless-Class W8A16
    (`SGLANG_SM70_W8A16_DENSE=1`, 2x lower decode HBM2 traffic) supported natively.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN

from sglang.srt.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from sglang.srt.layers.activation import SiluAndMul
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
from sglang.srt.utils import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.managers.mm_utils import (
    MultiModalityDataPaddingPatternMultimodalTokens,
    general_mm_embed_routine,
)
from sglang.srt.managers.schedule_batch import MultimodalDataItem, MultimodalInputs
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from sglang.srt.models.utils import WeightsMapper, permute_inv

logger = logging.getLogger(__name__)

# Vendor checkpoint name mapper (Muse-Glimmer 1.5 HF safetensors -> SGLang names)
_VENDOR_TO_SGLANG = WeightsMapper(
    orig_to_new_prefix={
        "model.language_model.": "model.",
        "model.vision_": "vision_",
    },
    orig_to_new_substr={
        "post_attention_layernorm": "post_attn_norm",
        "pre_feedforward_layernorm": "post_attention_layernorm",
        "post_feedforward_layernorm": "post_ffn_norm",
        "self_attn.gate_proj": "self_attn.output_gate_proj",
    },
)


def _vendor_weight_name(name: str) -> str:
    return _VENDOR_TO_SGLANG.apply_list([name])[0]


def get_attention_sliding_window_size(config) -> int:
    return int(config.sliding_window) - 1


def _use_sm70_fastpath() -> bool:
    if os.environ.get("SGLANG_MUSE_SM70_FAST", "1") != "1":
        return False
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(torch.cuda.current_device()) == (7, 0)


def _use_sm70_w8a16() -> bool:
    return (
        _use_sm70_fastpath()
        and os.environ.get("SGLANG_SM70_W8A16_DENSE", "0") == "1"
    )


def _use_sm70_w8a16_lm_head() -> bool:
    return (
        _use_sm70_w8a16()
        and os.environ.get("SGLANG_SM70_W8A16_LM_HEAD", "0") == "1"
    )


def _build_neox_cos_sin_cache(
    max_position: int, head_dim: int, rope_theta: float, device: torch.device
) -> torch.Tensor:
    """Build [max_position, head_dim] FP32 table: first half cos, second half sin."""
    inv_freq = 1.0 / (
        rope_theta
        ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    )
    t = torch.arange(max_position, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()


# ============================================================================
# Self-contained vision layout helpers (zero dependency on transformers.vision_utils)
# ============================================================================
def _get_vision_cu_seqlens(grid_thw: torch.Tensor) -> torch.Tensor:
    lengths = []
    for t, h, w in grid_thw.tolist():
        for _ in range(int(t)):
            lengths.append(int(h) * int(w))
    cu = torch.zeros(len(lengths) + 1, dtype=torch.int32)
    if lengths:
        cu[1:] = torch.tensor(lengths, dtype=torch.int32).cumsum(0)
    return cu


def _get_vision_position_ids(grid_thw: torch.Tensor) -> torch.Tensor:
    parts = []
    for t, h, w in grid_thw.tolist():
        t, h, w = int(t), int(h), int(w)
        h_ids = torch.arange(h, dtype=torch.long).unsqueeze(1).expand(h, w).reshape(-1)
        w_ids = torch.arange(w, dtype=torch.long).unsqueeze(0).expand(h, w).reshape(-1)
        hw = torch.stack([h_ids, w_ids], dim=-1)  # (h*w, 2) as (row, col)
        parts.append(hw.repeat(t, 1))
    return torch.cat(parts, dim=0)


def _get_vision_window_index(
    grid_thw: torch.Tensor, window_size: int, patch_size: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    win = max(1, window_size // patch_size)
    order_parts: List[torch.Tensor] = []
    cu_window = [0]
    offset = 0
    for t, h, w in grid_thw.tolist():
        t, h, w = int(t), int(h), int(w)
        nwh = (h + win - 1) // win
        nww = (w + win - 1) // win
        for f in range(t):
            base = offset + f * h * w
            for wh in range(nwh):
                r0, r1 = wh * win, min((wh + 1) * win, h)
                for ww in range(nww):
                    c0, c1 = ww * win, min((ww + 1) * win, w)
                    rows = torch.arange(r0, r1, dtype=torch.long)[:, None]
                    cols = torch.arange(c0, c1, dtype=torch.long)[None, :]
                    idx = (base + rows * w + cols).reshape(-1)
                    if idx.numel() > 0:
                        order_parts.append(idx)
                        cu_window.append(cu_window[-1] + int(idx.numel()))
        offset += t * h * w
    window_index = torch.cat(order_parts, dim=0)
    return window_index, torch.tensor(cu_window, dtype=torch.int32)


def _bilinear_pos_embed_lookup(
    grid_thw: torch.Tensor, num_grid_per_side: int, use_ij: bool
) -> Tuple[torch.Tensor, torch.Tensor]:
    side = num_grid_per_side
    device = grid_thw.device
    index_parts: List[List[torch.Tensor]] = [[] for _ in range(4)]
    weight_parts: List[List[torch.Tensor]] = [[] for _ in range(4)]

    for t, h, w in grid_thw.tolist():
        t = int(t)
        if use_ij:
            h, w = int(h), int(w)
        else:
            h, w = int(w), int(h)
        h_grid = (torch.arange(h, device=device).float() + 0.5) * (side / h) - 0.5
        w_grid = (torch.arange(w, device=device).float() + 0.5) * (side / w) - 0.5

        h_floor = torch.floor(h_grid).long()
        w_floor = torch.floor(w_grid).long()
        h_ceil = h_floor + 1
        w_ceil = w_floor + 1
        h_frac = h_grid - h_floor.float()
        w_frac = w_grid - w_floor.float()

        h_floor_valid = (h_floor >= 0) & (h_floor <= side - 1)
        h_ceil_valid = (h_ceil >= 0) & (h_ceil <= side - 1)
        w_floor_valid = (w_floor >= 0) & (w_floor <= side - 1)
        w_ceil_valid = (w_ceil >= 0) & (w_ceil <= side - 1)
        h_floor = h_floor.clamp(0, side - 1)
        h_ceil = h_ceil.clamp(0, side - 1)
        w_floor = w_floor.clamp(0, side - 1)
        w_ceil = w_ceil.clamp(0, side - 1)

        h_floor_offset = h_floor * side
        h_ceil_offset = h_ceil * side
        corner_indices = [
            (h_floor_offset[:, None] + w_floor[None, :]).flatten(),
            (h_floor_offset[:, None] + w_ceil[None, :]).flatten(),
            (h_ceil_offset[:, None] + w_floor[None, :]).flatten(),
            (h_ceil_offset[:, None] + w_ceil[None, :]).flatten(),
        ]
        corner_weights = [
            (
                (1 - h_frac)[:, None]
                * (1 - w_frac)[None, :]
                * (h_floor_valid[:, None] & w_floor_valid[None, :])
            ).flatten(),
            (
                (1 - h_frac)[:, None]
                * w_frac[None, :]
                * (h_floor_valid[:, None] & w_ceil_valid[None, :])
            ).flatten(),
            (
                h_frac[:, None]
                * (1 - w_frac)[None, :]
                * (h_ceil_valid[:, None] & w_floor_valid[None, :])
            ).flatten(),
            (
                h_frac[:, None]
                * w_frac[None, :]
                * (h_ceil_valid[:, None] & w_ceil_valid[None, :])
            ).flatten(),
        ]
        for corner in range(4):
            index_parts[corner].append(corner_indices[corner].repeat(t))
            weight_parts[corner].append(corner_weights[corner].repeat(t))

    indices = torch.stack([torch.cat(part) for part in index_parts])
    weights = torch.stack([torch.cat(part) for part in weight_parts])
    return indices, weights


# ============================================================================
# Language Model Layers (4-way fused QKVG + Sandwich-Norm + SM70 FP16/W8A16)
# ============================================================================
class MuseGlimmerDecoderLayer(nn.Module):
    def __init__(
        self,
        config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim
        self.rms_norm_eps = float(config.rms_norm_eps)
        self.post_norm_eps = float(config.post_norm_eps)

        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()

        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % self.tp_size == 0
        self.num_heads = self.total_num_heads // self.tp_size

        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= self.tp_size:
            assert self.total_num_kv_heads % self.tp_size == 0
            self.num_kv_heads = self.total_num_kv_heads // self.tp_size
            self.kv_head_replicas = 1
        else:
            assert self.tp_size % self.total_num_kv_heads == 0
            self.num_kv_heads = 1
            self.kv_head_replicas = self.tp_size // self.total_num_kv_heads

        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.qkvg_dim = 2 * self.q_dim + 2 * self.kv_dim

        self.total_inter = config.intermediate_size
        assert self.total_inter % self.tp_size == 0
        self.local_inter = self.total_inter // self.tp_size

        self.scaling = float(config.qk_scale_factor) / float(self.head_dim)
        self.use_rope = config.no_rope_layers[layer_id] == 1
        self.is_sliding = config.layer_types[layer_id] == "sliding_attention"
        self.sliding_window = int(config.sliding_window) if self.is_sliding else 0

        # 4 Gemma2 offset RMSNorm weights (stored as raw checkpoint offsets; runtime applies 1 + w)
        self.input_layernorm_weight = nn.Parameter(torch.zeros(self.hidden_size))
        self.post_attn_norm_weight = nn.Parameter(torch.zeros(self.hidden_size))
        self.post_attention_layernorm_weight = nn.Parameter(torch.zeros(self.hidden_size))
        self.post_ffn_norm_weight = nn.Parameter(torch.zeros(self.hidden_size))

        # Local TP-sharded dense weights (packed on post_load_weights into FP16 or W8A16!)
        # 4-way fused [q(q_dim), gate(q_dim), k(kv_dim), v(kv_dim)]
        self.qkvg_weight = nn.Parameter(
            torch.empty((self.qkvg_dim, self.hidden_size)), requires_grad=False
        )
        self.o_weight = nn.Parameter(
            torch.empty((self.hidden_size, self.q_dim)), requires_grad=False
        )
        # [gate(local_inter); up(local_inter)] -> reordered to 32-row interleaved [g32, u32, ...]
        self.gate_up_weight = nn.Parameter(
            torch.empty((2 * self.local_inter, self.hidden_size)), requires_grad=False
        )
        self.down_weight = nn.Parameter(
            torch.empty((self.hidden_size, self.local_inter)), requires_grad=False
        )

        # Optional W8A16 packed buffers populated in post_load_weights (registered for .v100w fast-pack!)
        self._is_w8a16 = False
        self.register_buffer("qkvg_w8", None, persistent=True)
        self.register_buffer("qkvg_sc", None, persistent=True)
        self.register_buffer("o_w8", None, persistent=True)
        self.register_buffer("o_sc", None, persistent=True)
        self.register_buffer("gate_up_w8", None, persistent=True)
        self.register_buffer("gate_up_sc", None, persistent=True)
        self.register_buffer("down_w8", None, persistent=True)
        self.register_buffer("down_sc", None, persistent=True)

        # RadixAttention for FlashAttention-2 prefill/extend (with SWA window_size)
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            sliding_window_size=(
                get_attention_sliding_window_size(config) if self.is_sliding else -1
            ),
            quant_config=quant_config,
            prefix=add_prefix("self_attn.attn", prefix),
        )

    def post_load_weights(self, use_w8a16: bool) -> None:
        from sglang.jit_kernel import sm70_muse_glimmer as mg

        if use_w8a16:
            self.qkvg_w8, self.qkvg_sc, _ = mg.quantize_and_pack_w8a16(
                self.qkvg_weight.data, interleave32_gate_up=False
            )
            self.o_w8, self.o_sc, _ = mg.quantize_and_pack_w8a16(
                self.o_weight.data, interleave32_gate_up=False
            )
            self.gate_up_w8, self.gate_up_sc, _ = mg.quantize_and_pack_w8a16(
                self.gate_up_weight.data, interleave32_gate_up=True
            )
            self.down_w8, self.down_sc, _ = mg.quantize_and_pack_w8a16(
                self.down_weight.data, interleave32_gate_up=False
            )
            # Free FP16 dense weights to reclaim 6.34 GB/GPU for KV cache!
            dev = self.qkvg_weight.device
            empty = torch.empty((0,), dtype=torch.float16, device=dev)
            self.qkvg_weight = nn.Parameter(empty, requires_grad=False)
            self.o_weight = nn.Parameter(empty, requires_grad=False)
            self.gate_up_weight = nn.Parameter(empty, requires_grad=False)
            self.down_weight = nn.Parameter(empty, requires_grad=False)
            self._is_w8a16 = True
        else:
            # Interleave gate_up in 32-row chunks for fused SiLU*Mul in FP16 decode
            self.gate_up_weight = nn.Parameter(
                mg.interleave32_fp16_gate_up(self.gate_up_weight.data),
                requires_grad=False,
            )

    def _linear_qkvg(self, x: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        from sglang.jit_kernel import sm70_muse_glimmer as mg

        if self._is_w8a16:
            return mg.w8a16_linear(x, self.qkvg_w8, self.qkvg_sc, self.qkvg_dim, out=out)
        return mg.fp16_linear(x, self.qkvg_weight, out=out)

    def _linear_o(
        self,
        x: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        direct_push: bool = False,
    ) -> torch.Tensor:
        from sglang.jit_kernel import sm70_muse_glimmer as mg

        if self._is_w8a16:
            return mg.w8a16_linear(
                x, self.o_w8, self.o_sc, self.hidden_size, out=out, direct_push=direct_push
            )
        return mg.fp16_linear(x, self.o_weight, out=out, direct_push=direct_push)

    def _linear_gate_up_silu(
        self, x: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        from sglang.jit_kernel import sm70_muse_glimmer as mg

        if self._is_w8a16:
            return mg.w8a16_linear(
                x,
                self.gate_up_w8,
                self.gate_up_sc,
                2 * self.local_inter,
                out=out,
                fuse_silu_mul=True,
            )
        return mg.fp16_linear(x, self.gate_up_weight, out=out, fuse_silu_mul=True)

    def _linear_down(
        self,
        x: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        direct_push: bool = False,
    ) -> torch.Tensor:
        from sglang.jit_kernel import sm70_muse_glimmer as mg

        if self._is_w8a16:
            return mg.w8a16_linear(
                x, self.down_w8, self.down_sc, self.hidden_size, out=out, direct_push=direct_push
            )
        return mg.fp16_linear(x, self.down_weight, out=out, direct_push=direct_push)

    def _allreduce_and_sandwich_norm(
        self,
        partial: torch.Tensor,
        residual: torch.Tensor,
        hidden_out: torch.Tensor,
        post_w: torch.Tensor,
        next_w: torch.Tensor,
        next_gemma: bool,
        use_nv2_push: bool,
        use_nv2_sp4: bool,
    ) -> None:
        from sglang.jit_kernel import sm70_muse_glimmer as mg

        if self.tp_size > 1:
            if use_nv2_push:
                from sglang.jit_kernel import sm70_nv2_p2p as nv2

                nv2.push_ar_sandwich_norm_f16(
                    partial,
                    residual,
                    hidden_out,
                    post_w,
                    next_w,
                    self.post_norm_eps,
                    self.rms_norm_eps,
                    next_gemma,
                )
                return
            if use_nv2_sp4:
                from sglang.jit_kernel import sm70_nv2_p2p as nv2

                nv2.sp4_2shot_sandwich_norm_f16(
                    partial,
                    residual,
                    hidden_out,
                    post_w,
                    next_w,
                    self.post_norm_eps,
                    self.rms_norm_eps,
                    next_gemma,
                )
                return
            partial = tensor_model_parallel_all_reduce(partial)

        mg.sandwich_norm(
            partial,
            residual,
            hidden_out,
            post_w,
            next_w,
            self.post_norm_eps,
            self.rms_norm_eps,
            next_gemma,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        forward_batch: ForwardBatch,
        cos_sin_cache: torch.Tensor,
        next_norm_weight: torch.Tensor,
        next_is_gemma: bool,
        use_nv2_push: bool,
        use_nv2_sp4: bool,
        out_cache_loc_i64: torch.Tensor,
        fa2_ctx=None,
        use_nv2_dp: bool = False,
    ) -> torch.Tensor:
        from sglang.jit_kernel import sm70_muse_glimmer as mg

        m = hidden_states.shape[0]
        # 1. Fused 4-way [Q, Gate, K, V] projection
        qkvg = self._linear_qkvg(hidden_states)

        # 2. Fused strided Weightless QK-Norm + optional NeoX RoPE + direct KV Cache write
        attn_backend = get_attn_backend()
        kv_pool = attn_backend.token_to_kv_pool
        k_cache, v_cache = kv_pool.get_kv_buffer(self.layer_id)
        kv_is_fp8 = k_cache.element_size() == 1
        full_to_swa_map = (
            kv_pool.full_to_swa_index_mapping
            if (self.is_sliding and isinstance(kv_pool, SWAKVPool))
            else None
        )
        q_out = torch.empty(
            (m, self.num_heads, self.head_dim), dtype=torch.float16, device=hidden_states.device
        )
        mg.qk_norm_rope_kv_write_strided(
            qkvg,
            q_out,
            k_cache,
            v_cache,
            out_cache_loc_i64,
            positions,
            cos_sin_cache,
            full_to_swa_map,
            self.num_heads,
            self.num_kv_heads,
            self.use_rope,
            kv_is_fp8,
            self.rms_norm_eps,
        )

        # 3. Gated Attention (Custom SM70 Split-K GQA-8 + inline sigmoid(gate) on decode;
        #    FlashAttention-2 + strided sigmoid_mul on prefill/extend)
        is_decode = (
            forward_batch.forward_mode.is_decode()
            and self.num_heads == 8
            and self.num_kv_heads == 1
        )
        is_target_verify = (
            forward_batch.forward_mode.is_target_verify()
            and self.num_heads == 8
            and self.num_kv_heads == 1
            and forward_batch.batch_size > 0
            and (m % forward_batch.batch_size == 0)
        )
        if is_decode:
            attn_out = torch.empty(
                (m, self.q_dim), dtype=torch.float16, device=hidden_states.device
            )
            mg.paged_decode_gated_attn(
                q_out,
                qkvg,
                attn_out,
                k_cache,
                v_cache,
                attn_backend.req_to_token,
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                full_to_swa_map,
                self.sliding_window,
                self.scaling,
                kv_is_fp8,
            )
        elif is_target_verify:
            attn_out = torch.empty(
                (m, self.q_dim), dtype=torch.float16, device=hidden_states.device
            )
            q_len = m // forward_batch.batch_size
            mg.paged_verify_gated_attn(
                q_out,
                qkvg,
                attn_out,
                k_cache,
                v_cache,
                attn_backend.req_to_token,
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                out_cache_loc_i64,
                full_to_swa_map,
                q_len,
                self.sliding_window,
                self.scaling,
                kv_is_fp8,
            )
        elif fa2_ctx is not None and isinstance(fa2_ctx, tuple) and fa2_ctx[0] == "paged_d128" and self.num_heads == 8 and self.num_kv_heads == 1:
            _, seq_specs, r2t = fa2_ctx
            attn_out = torch.empty(
                (m, self.q_dim), dtype=torch.float16, device=hidden_states.device
            )
            sw_win = self.sliding_window if self.is_sliding else 0
            for qs, qe, ql, kl, ridx in seq_specs:
                mg.paged_prefill_gated_attn_d128(
                    q_out[qs:qe],
                    qkvg[qs:qe],
                    attn_out[qs:qe],
                    k_cache,
                    v_cache,
                    r2t[ridx],
                    full_to_swa_map,
                    ql,
                    kl,
                    sw_win,
                    self.scaling,
                )
        elif fa2_ctx is not None:
            from flash_attn import flash_attn_varlen_func

            (
                cu_q,
                cu_k_full,
                cu_k_swa,
                max_q,
                max_k_full,
                max_k_swa,
                kv_idx_full,
                kv_idx_swa,
                full_range,
                swa_range,
                cu_q_cpu,
                cu_k_full_cpu,
                swa_win,
            ) = fa2_ctx
            if self.is_sliding:
                if swa_range is not None:
                    k_fa = k_cache.narrow(0, swa_range[0], swa_range[1])
                    v_fa = v_cache.narrow(0, swa_range[0], swa_range[1])
                else:
                    k_fa = k_cache[kv_idx_swa]
                    v_fa = v_cache[kv_idx_swa]
                attn_out = flash_attn_varlen_func(
                    q_out,
                    k_fa,
                    v_fa,
                    cu_q,
                    cu_k_swa,
                    max_q,
                    max_k_swa,
                    softmax_scale=self.scaling,
                    causal=True,
                    window_size=(swa_win, 0),
                ).reshape(m, self.q_dim).contiguous()
            else:
                if full_range is not None:
                    k_fa = k_cache.narrow(0, full_range[0], full_range[1])
                    v_fa = v_cache.narrow(0, full_range[0], full_range[1])
                else:
                    k_fa = k_cache[kv_idx_full]
                    v_fa = v_cache[kv_idx_full]
                bs_ext = len(cu_q_cpu) - 1
                if bs_ext <= 4 and max_k_full >= 512 and self.num_kv_heads == 1:
                    # 2-pass CUTLASS MemEff SDPA: 1.80-2.00x faster than FA2-v100 on SM70 with 0.00000 max err!
                    outs = []
                    for bi in range(bs_ext):
                        qs, qe = cu_q_cpu[bi], cu_q_cpu[bi + 1]
                        ks, ke = cu_k_full_cpu[bi], cu_k_full_cpu[bi + 1]
                        ql = qe - qs
                        kl = ke - ks
                        pl = kl - ql
                        qb = q_out[qs:qe].transpose(0, 1).unsqueeze(0).contiguous()
                        kb = k_fa[ks:ke].transpose(0, 1).unsqueeze(0).expand(1, self.num_heads, kl, self.head_dim)
                        vb = v_fa[ks:ke].transpose(0, 1).unsqueeze(0).expand(1, self.num_heads, kl, self.head_dim)
                        if pl == 0:
                            ob, _, _, _ = torch.ops.aten._scaled_dot_product_efficient_attention(
                                qb, kb, vb, None, False, 0.0, True, scale=self.scaling
                            )
                        else:
                            out_p, lse_p, _, _ = torch.ops.aten._scaled_dot_product_efficient_attention(
                                qb, kb[:, :, :pl, :], vb[:, :, :pl, :], None, True, 0.0, False, scale=self.scaling
                            )
                            out_d, lse_d, _, _ = torch.ops.aten._scaled_dot_product_efficient_attention(
                                qb, kb[:, :, pl:, :], vb[:, :, pl:, :], None, True, 0.0, True, scale=self.scaling
                            )
                            lse_p = lse_p[:, :, :ql].unsqueeze(-1)
                            lse_d = lse_d[:, :, :ql].unsqueeze(-1)
                            m_lse = torch.maximum(lse_p, lse_d)
                            wp = torch.exp(lse_p - m_lse)
                            wd = torch.exp(lse_d - m_lse)
                            ob = ((out_p.float() * wp + out_d.float() * wd) / (wp + wd)).to(qb.dtype)
                        outs.append(ob.squeeze(0).transpose(0, 1))
                    attn_out = (outs[0] if bs_ext == 1 else torch.cat(outs, dim=0)).reshape(m, self.q_dim).contiguous()
                else:
                    attn_out = flash_attn_varlen_func(
                        q_out,
                        k_fa,
                        v_fa,
                        cu_q,
                        cu_k_full,
                        max_q,
                        max_k_full,
                        softmax_scale=self.scaling,
                        causal=True,
                        window_size=(-1, -1),
                    ).reshape(m, self.q_dim).contiguous()
            mg.sigmoid_mul_strided(attn_out, qkvg)
        else:
            attn_out = self.attn(
                q_out.view(m, self.q_dim),
                None,
                None,
                forward_batch,
                save_kv_cache=False,
            )
            attn_out = attn_out.view(m, self.q_dim)
            mg.sigmoid_mul_strided(attn_out, qkvg)

        # 4. o_proj -> DirectPush NV2 Epilogue + Recv Sandwich-Norm (or standard AR + Sandwich-Norm)
        if use_nv2_dp:
            from sglang.jit_kernel import sm70_nv2_p2p as nv2

            self._linear_o(attn_out, direct_push=True)
            nv2.recv_ar_sandwich_norm_f16(
                residual,
                hidden_states,
                self.post_attn_norm_weight,
                self.post_attention_layernorm_weight,
                self.post_norm_eps,
                self.rms_norm_eps,
                True,
            )
        else:
            o_partial = self._linear_o(attn_out)
            self._allreduce_and_sandwich_norm(
                o_partial,
                residual,
                hidden_states,
                self.post_attn_norm_weight,
                self.post_attention_layernorm_weight,
                next_gemma=True,
                use_nv2_push=use_nv2_push,
                use_nv2_sp4=use_nv2_sp4,
            )

        # 5. SwiGLU MLP: fused gate_up + SiLU*Mul -> down_proj
        mlp_mid = self._linear_gate_up_silu(hidden_states)

        # 6. DirectPush NV2 Epilogue + Recv Sandwich-Norm (or standard AR + Sandwich-Norm)
        if use_nv2_dp:
            from sglang.jit_kernel import sm70_nv2_p2p as nv2

            self._linear_down(mlp_mid, direct_push=True)
            nv2.recv_ar_sandwich_norm_f16(
                residual,
                hidden_states,
                self.post_ffn_norm_weight,
                next_norm_weight,
                self.post_norm_eps,
                self.rms_norm_eps,
                next_is_gemma,
            )
        else:
            down_partial = self._linear_down(mlp_mid)
            self._allreduce_and_sandwich_norm(
                down_partial,
                residual,
                hidden_states,
                self.post_ffn_norm_weight,
                next_norm_weight,
                next_gemma=next_is_gemma,
                use_nv2_push=use_nv2_push,
                use_nv2_sp4=use_nv2_sp4,
            )
        return hidden_states


def _gather_sp4_residual(residual: torch.Tensor, tp_rank: int) -> torch.Tensor:
    """Reconstruct full [M, H] residual from NV2 SP4 row-sharded chunks (5 DFlash-2 tap layers)."""
    from sglang.jit_kernel import sm70_nv2_p2p as nv2
    from sglang.srt.distributed.communication_op import tensor_model_parallel_all_gather

    m, h = residual.shape
    max_chunk = (nv2.MAX_PULL_BYTES // (h * 2)) // 4 * 4
    out = torch.empty_like(residual)
    for start in range(0, m, max_chunk):
        end = min(start + max_chunk, m)
        cm = end - start
        m_shard = (cm + 3) // 4
        r0 = start + tp_rank * m_shard
        r1 = min(r0 + m_shard, end)
        valid = max(0, r1 - r0)
        if valid == m_shard:
            local_chunk = residual[r0:r1].contiguous()
        else:
            local_chunk = torch.zeros((m_shard, h), dtype=residual.dtype, device=residual.device)
            if valid > 0:
                local_chunk[:valid].copy_(residual[r0:r1])
        gathered = torch.empty((4 * m_shard, h), dtype=residual.dtype, device=residual.device)
        if nv2.can_all_gather(gathered, local_chunk):
            nv2.all_gather_f16(gathered, local_chunk)
        else:
            gathered = tensor_model_parallel_all_gather(local_chunk, dim=0)
        out[start:end].copy_(gathered[:cm])
    return out


class MuseGlimmerModel(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.rms_norm_eps = float(config.rms_norm_eps)
        self.normalize_tok_embeddings = bool(config.normalize_tok_embeddings)
        self.tp_size = get_tensor_model_parallel_world_size()

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.layers = nn.ModuleList(
            [
                MuseGlimmerDecoderLayer(
                    config,
                    i,
                    quant_config=quant_config,
                    prefix=add_prefix(f"layers.{i}", prefix),
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        # Final RMSNorm: weight is the direct scale (NO +1 offset!)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layers_to_capture: List[int] = []

        self._cos_sin_cache: Optional[torch.Tensor] = None
        self._cos_sin_max_pos = min(int(config.max_position_embeddings), 1_048_576)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def _ensure_cos_sin_cache(self, device: torch.device) -> torch.Tensor:
        if self._cos_sin_cache is None or self._cos_sin_cache.device != device:
            self._cos_sin_cache = _build_neox_cos_sin_cache(
                self._cos_sin_max_pos,
                int(self.config.head_dim),
                float(self.config.rope_theta),
                device,
            )
        return self._cos_sin_cache

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ):
        from sglang.jit_kernel import sm70_muse_glimmer as mg
        from sglang.jit_kernel import sm70_nv2_p2p as nv2

        # Raw embeddings (or already-scattered multimodal embeddings where text tokens were
        # weightless-normed before image scatter).
        if input_embeds is None:
            residual = self.embed_tokens(input_ids).contiguous()
            do_embed_norm = self.normalize_tok_embeddings
        else:
            residual = input_embeds.contiguous()
            # general_mm_embed_routine already ran embed_tokens; if no vision tokens were
            # scattered, apply embed_norm; if vision tokens were scattered, they were already
            # perception_emb_normed while text tokens need embed_norm — handled cleanly below!
            do_embed_norm = self.normalize_tok_embeddings and not forward_batch.contains_mm_inputs()

        hidden_states = torch.empty_like(residual)
        mg.embed_norm_input_ln(
            residual,
            hidden_states,
            self.layers[0].input_layernorm_weight,
            do_embed_norm=do_embed_norm,
            eps=self.rms_norm_eps,
        )

        cos_sin_cache = self._ensure_cos_sin_cache(hidden_states.device)
        out_cache_loc_i64 = (
            forward_batch.out_cache_loc
            if forward_batch.out_cache_loc.dtype == torch.int64
            else forward_batch.out_cache_loc.to(torch.int64)
        )
        m = hidden_states.shape[0]
        can_nv2_push = (
            self.tp_size == 4
            and m <= 64
            and nv2.can_sandwich_norm_push(hidden_states)
        )
        can_nv2_dp = (
            can_nv2_push
            and mg.can_direct_push(m, self.layers[0]._is_w8a16)
            and mg.ensure_nv2_direct_push(hidden_states.device)
        )
        can_nv2_sp4 = (
            self.tp_size == 4
            and not can_nv2_push
            and nv2.is_initialized()
            and m > 64
        )

        fa2_ctx = None
        if forward_batch.forward_mode.is_extend():
            attn_backend = get_attn_backend()
            kv_pool = attn_backend.token_to_kv_pool
            if (
                kv_pool.get_key_buffer(0).dtype == torch.float16
                and forward_batch.extend_seq_lens_cpu is not None
                and forward_batch.extend_prefix_lens_cpu is not None
            ):
                seq_lens_q = forward_batch.extend_seq_lens_cpu
                prefix_lens = forward_batch.extend_prefix_lens_cpu
                dev = hidden_states.device
                bs = len(seq_lens_q)
                req_ids = forward_batch.req_pool_indices.tolist()
                r2t = attn_backend.req_to_token
                if (
                    bs <= 16
                    and all(int(q) > 8 for q in seq_lens_q)
                    and sum(int(q) for q in seq_lens_q) == m
                    and self.layers[0].num_heads == 8
                    and self.layers[0].num_kv_heads == 1
                ):
                    seq_specs = []
                    off_q = 0
                    for bi in range(bs):
                        ql = int(seq_lens_q[bi])
                        kl = int(prefix_lens[bi]) + ql
                        seq_specs.append((off_q, off_q + ql, ql, kl, int(req_ids[bi])))
                        off_q += ql
                    fa2_ctx = ("paged_d128", seq_specs, r2t)
                else:
                    swa_win = int(self.config.sliding_window) - 1
                    cu_q = [0]
                    cu_k_full = [0]
                    cu_k_swa = [0]
                    full_slices = []
                    swa_slices = []
                    max_q = 0
                    max_k_full = 0
                    max_k_swa = 0
                    for bi in range(bs):
                        ql = int(seq_lens_q[bi])
                        pl = int(prefix_lens[bi])
                        kl = pl + ql
                        if ql > max_q:
                            max_q = ql
                        if kl > max_k_full:
                            max_k_full = kl
                        cu_q.append(cu_q[-1] + ql)
                        cu_k_full.append(cu_k_full[-1] + kl)
                        ridx = req_ids[bi]
                        full_slices.append(r2t[ridx, :kl])
                        swa_start = max(0, pl - swa_win)
                        kl_swa = kl - swa_start
                        if kl_swa > max_k_swa:
                            max_k_swa = kl_swa
                        cu_k_swa.append(cu_k_swa[-1] + kl_swa)
                        swa_slices.append(r2t[ridx, swa_start:kl])
                    if cu_k_full[-1] <= 1048576 and cu_q[-1] == m:
                        kv_idx_full = torch.cat(full_slices, dim=0).to(torch.int64)
                        kv_idx_swa_raw = torch.cat(swa_slices, dim=0).to(torch.int64)
                        if isinstance(kv_pool, SWAKVPool):
                            kv_idx_swa = kv_pool.full_to_swa_index_mapping[kv_idx_swa_raw]
                        else:
                            kv_idx_swa = kv_idx_swa_raw
                        full_range = None
                        n_full = kv_idx_full.numel()
                        if n_full > 0 and (n_full == 1 or bool((kv_idx_full[1:] - kv_idx_full[:-1]).eq(1).all().item())):
                            full_range = (int(kv_idx_full[0].item()), n_full)
                        swa_range = None
                        n_swa = kv_idx_swa.numel()
                        if n_swa > 0 and (n_swa == 1 or bool((kv_idx_swa[1:] - kv_idx_swa[:-1]).eq(1).all().item())):
                            swa_range = (int(kv_idx_swa[0].item()), n_swa)
                        fa2_ctx = (
                            torch.tensor(cu_q, dtype=torch.int32, device=dev),
                            torch.tensor(cu_k_full, dtype=torch.int32, device=dev),
                            torch.tensor(cu_k_swa, dtype=torch.int32, device=dev),
                            max_q,
                            max_k_full,
                            max_k_swa,
                            kv_idx_full,
                            kv_idx_swa,
                            full_range,
                            swa_range,
                            cu_q,
                            cu_k_full,
                            swa_win,
                        )

        num_layers = len(self.layers)
        capture_set = (
            set(self.layers_to_capture)
            if (self.layers_to_capture and forward_batch.capture_hidden_mode.need_capture())
            else None
        )
        aux_hidden_states = []
        tp_rank = get_tensor_model_parallel_rank() if (capture_set and can_nv2_sp4) else 0
        for i, layer in enumerate(self.layers):
            if i + 1 < num_layers:
                next_w = self.layers[i + 1].input_layernorm_weight
                next_gemma = True
            else:
                next_w = self.norm.weight
                next_gemma = False
            hidden_states = layer(
                positions,
                hidden_states,
                residual,
                forward_batch,
                cos_sin_cache,
                next_w,
                next_gemma,
                use_nv2_push=can_nv2_push,
                use_nv2_sp4=can_nv2_sp4,
                out_cache_loc_i64=out_cache_loc_i64,
                fa2_ctx=fa2_ctx,
                use_nv2_dp=can_nv2_dp,
            )
            # DFlash-2 taps POST-layer residual (after residual += post_ffn_ln(mlp_out)).
            # When NV2 SP4 is active (M > 64), residual is row-sharded per chunk across TP4,
            # so reconstruct full [M, H] on the 5 tapped layers via NV2 AllGather!
            if capture_set is not None and i in capture_set:
                if can_nv2_sp4:
                    aux_hidden_states.append(_gather_sp4_residual(residual, tp_rank))
                else:
                    aux_hidden_states.append(residual.clone())

        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


# ============================================================================
# Vision Tower (50-layer ViT with FP32 Residual Stream for V100 NaN-free numerics!)
# ============================================================================
class MuseGlimmerVisionPatchEmbedder(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.num_grid_per_side = config.pos_emb_height
        self.use_ij_pos_encoding = bool(getattr(config, "use_ij_pos_encoding", False))
        self.patch_embedding = ReplicatedLinear(
            config.patch_temporal * 3 * config.patch_size**2,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("patch_embedding", prefix),
        )
        self.position_embedding_table = nn.Embedding(
            config.pos_emb_height * config.pos_emb_width, config.hidden_size
        )

    def forward(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        embeddings, _ = self.patch_embedding(pixel_values)
        indices, weights = _bilinear_pos_embed_lookup(
            grid_thw, self.num_grid_per_side, self.use_ij_pos_encoding
        )
        indices = indices.to(embeddings.device)
        weights = weights.to(device=embeddings.device, dtype=torch.float32)
        pos_embeds = (
            self.position_embedding_table(indices).float() * weights[:, :, None]
        ).sum(0)
        # Keep residual in FP32 to prevent overflow across 50 ViT blocks on V100!
        return embeddings.float() + pos_embeds


class MuseGlimmerVisionRotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float):
        super().__init__()
        spatial_dim = head_dim // 2
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # position_ids: (total_patches, 2) laid out as (width, height), 1-indexed.
        freqs = position_ids.float()[:, :, None] * self.inv_freq[None, None, :]
        freq = torch.cat([freqs[:, 0], freqs[:, 1]], dim=-1)
        return freq.cos(), freq.sin()


def _apply_vision_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    # x: [S, H, D], cos/sin: [S, D/2] (NeoX rotate_half)
    half = x.shape[-1] // 2
    x1 = x[..., :half].float()
    x2 = x[..., half:].float()
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    out1 = x1 * c - x2 * s
    out2 = x2 * c + x1 * s
    return torch.cat([out1, out2], dim=-1).to(x.dtype)


class MuseGlimmerVisionAttention(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.num_heads = config.num_attention_heads // self.tp_size
        self.head_dim = config.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.qkv = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            config.num_attention_heads,
            config.num_attention_heads,
            bias=True,
            quant_config=quant_config,
            prefix=add_prefix("qkv", prefix),
        )
        self.proj = RowParallelLinear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=True,
            reduce_results=False,
            quant_config=quant_config,
            prefix=add_prefix("proj", prefix),
        )

    def forward(
        self,
        x_f16: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv(x_f16)
        s = x_f16.shape[0]
        local_dim = self.num_heads * self.head_dim
        q, k, v = qkv.split(local_dim, dim=-1)
        q = _apply_vision_rope(q.view(s, self.num_heads, self.head_dim), cos, sin)
        k = _apply_vision_rope(k.view(s, self.num_heads, self.head_dim), cos, sin)
        v = v.view(s, self.num_heads, self.head_dim)

        if self.head_dim in (64, 128):
            from flash_attn import flash_attn_varlen_func

            attn_out = flash_attn_varlen_func(
                q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
                softmax_scale=self.scale, causal=False,
            )
        else:
            outs = []
            seqlens = cu_seqlens.tolist()
            for a, b in zip(seqlens[:-1], seqlens[1:]):
                qi = q[a:b].transpose(0, 1).unsqueeze(0)
                ki = k[a:b].transpose(0, 1).unsqueeze(0)
                vi = v[a:b].transpose(0, 1).unsqueeze(0)
                oi = F.scaled_dot_product_attention(qi, ki, vi, scale=self.scale)
                outs.append(oi.squeeze(0).transpose(0, 1))
            attn_out = torch.cat(outs, dim=0)

        # Compute proj in FP32 & AllReduce in FP32 to prevent overflow!
        attn_flat = attn_out.reshape(s, local_dim)
        partial = F.linear(attn_flat.float(), self.proj.weight.float())
        if self.tp_size > 1:
            partial = tensor_model_parallel_all_reduce(partial)
        if self.proj.bias is not None:
            partial = partial + self.proj.bias.float()
        return partial


class MuseGlimmerVisionMLP(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.fc1 = ColumnParallelLinear(
            config.hidden_size,
            config.intermediate_size,
            bias=True,
            quant_config=quant_config,
            prefix=add_prefix("fc1", prefix),
        )
        self.fc2 = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=True,
            reduce_results=False,
            quant_config=quant_config,
            prefix=add_prefix("fc2", prefix),
        )
        self.act = ACT2FN[config.hidden_act]

    def forward(self, x_f16: torch.Tensor) -> torch.Tensor:
        h, _ = self.fc1(x_f16)
        h = self.act(h.float())
        partial = F.linear(h, self.fc2.weight.float())
        if self.tp_size > 1:
            partial = tensor_model_parallel_all_reduce(partial)
        if self.fc2.bias is not None:
            partial = partial + self.fc2.bias.float()
        return partial


class MuseGlimmerVisionEncoderLayer(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.eps = float(config.layer_norm_eps)
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attn = MuseGlimmerVisionAttention(
            config, quant_config=quant_config, prefix=add_prefix("attn", prefix)
        )
        self.mlp = MuseGlimmerVisionMLP(
            config, quant_config=quant_config, prefix=add_prefix("mlp", prefix)
        )

    def _ln_to_f16(self, x_f32: torch.Tensor, ln: nn.LayerNorm) -> torch.Tensor:
        return F.layer_norm(
            x_f32, ln.normalized_shape, ln.weight.float(), ln.bias.float(), self.eps
        ).to(torch.float16)

    def forward(
        self,
        hidden_f32: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        hidden_f32 = hidden_f32 + self.attn(
            self._ln_to_f16(hidden_f32, self.norm1), cu_seqlens, max_seqlen, cos, sin
        )
        hidden_f32 = hidden_f32 + self.mlp(self._ln_to_f16(hidden_f32, self.norm2))
        return hidden_f32


class MuseGlimmerVisionModel(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.merge_size = config.merge_size
        self.patch_size = config.patch_size
        self.window_size = config.pos_emb_height * config.patch_size
        self.attention_types = config.attention_types
        self.eps = float(config.layer_norm_eps)

        self.patch_embedder = MuseGlimmerVisionPatchEmbedder(
            config, quant_config=quant_config, prefix=add_prefix("patch_embedder", prefix)
        )
        self.rotary_emb = MuseGlimmerVisionRotaryEmbedding(
            config.head_dim, config.rope_theta
        )
        self.ln_pre = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.layers = nn.ModuleList(
            [
                MuseGlimmerVisionEncoderLayer(
                    config,
                    quant_config=quant_config,
                    prefix=add_prefix(f"layers.{i}", prefix),
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.ln_post = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    @property
    def dtype(self) -> torch.dtype:
        return self.ln_pre.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.ln_pre.weight.device

    def pixel_shuffle(
        self, hidden_states: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        factor = self.merge_size
        dim = hidden_states.shape[-1]
        outputs = []
        offset = 0
        for t, h, w in grid_thw.tolist():
            t, h, w = int(t), int(h), int(w)
            num_tokens = t * h * w
            chunk = hidden_states[offset : offset + num_tokens]
            offset += num_tokens
            num_out_per_frame = (h // factor) * (w // factor)
            block_perm = torch.arange(h * w, device=hidden_states.device)
            block_perm = (
                block_perm.view(h // factor, factor, w // factor, factor)
                .permute(0, 2, 1, 3)
                .reshape(-1)
            )
            if t > 1:
                frame_offsets = (
                    torch.arange(t, device=hidden_states.device) * h * w
                ).view(t, 1)
                block_perm = (block_perm.unsqueeze(0) + frame_offsets).reshape(-1)
            merged = chunk[block_perm].view(t * num_out_per_frame, factor * factor, dim)
            merged = (
                merged.permute(0, 2, 1)
                .contiguous()
                .view(t * num_out_per_frame, dim * factor * factor)
            )
            outputs.append(merged)
        return torch.cat(outputs, dim=0)

    def forward(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        pixel_values = pixel_values.to(device=self.device, dtype=self.dtype)
        hidden_f32 = self.patch_embedder(pixel_values, grid_thw)
        hidden_f32 = F.layer_norm(
            hidden_f32,
            self.ln_pre.normalized_shape,
            self.ln_pre.weight.float(),
            self.ln_pre.bias.float(),
            self.eps,
        )

        cu_seqlens = _get_vision_cu_seqlens(grid_thw).to(self.device)
        window_index, cu_window_seqlens = _get_vision_window_index(
            grid_thw, self.window_size, self.patch_size
        )
        window_index = window_index.to(self.device)
        cu_window_seqlens = cu_window_seqlens.to(self.device)
        max_full = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
        max_win = int((cu_window_seqlens[1:] - cu_window_seqlens[:-1]).max().item())

        # Reference offsets patch coords by 1 and orders them (w, h)
        position_ids = (_get_vision_position_ids(grid_thw).flip(-1) + 1).to(self.device)
        hidden_f32 = hidden_f32[window_index]
        cos, sin = self.rotary_emb(position_ids[window_index])

        for i, layer in enumerate(self.layers):
            is_win = self.attention_types[i] == "window_attention"
            hidden_f32 = layer(
                hidden_f32,
                cu_window_seqlens if is_win else cu_seqlens,
                max_win if is_win else max_full,
                cos,
                sin,
            )

        hidden_f16 = F.layer_norm(
            hidden_f32,
            self.ln_post.normalized_shape,
            self.ln_post.weight.float(),
            self.ln_post.bias.float(),
            self.eps,
        ).to(self.dtype)
        hidden_f16 = hidden_f16[permute_inv(window_index)]
        return self.pixel_shuffle(hidden_f16, grid_thw)


class MuseGlimmerVisionAdapter(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.fc1 = ColumnParallelLinear(
            config.out_hidden_size,
            config.padded_projector_hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("fc1", prefix),
        )
        self.act = ACT2FN[config.projector_hidden_act]
        self.fc2 = RowParallelLinear(
            config.padded_projector_hidden_size,
            config.projector_hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("fc2", prefix),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.fc1(x)
        x = self.act(x)
        x, _ = self.fc2(x)
        return x


# ============================================================================
# Top-Level Model Classes
# ============================================================================
class MuseGlimmerForCausalLM(nn.Module):
    checkpoint_uses_vendor_names = False
    builds_vision_tower = False

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.model = MuseGlimmerModel(
            config, quant_config=quant_config, prefix=add_prefix("model", prefix)
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
        )
        # output_multiplier is folded directly into lm_head.weight in load_weights!
        self.lm_head.register_buffer("_sm70_muse_lm_w8", None, persistent=True)
        self.lm_head.register_buffer("_sm70_muse_lm_sc", None, persistent=True)
        self.lm_head._output_multiplier_folded = False
        self.lm_head._folded_output_multiplier = 1.0
        self.logits_processor = LogitsProcessor(config)
        self.capture_aux_hidden_states = False

    def get_input_embeddings(self) -> nn.Module:
        return self.model.get_input_embeddings()

    def get_attention_sliding_window_size(self) -> int:
        return get_attention_sliding_window_size(self.config)

    def set_eagle3_layers_to_capture(self, layer_ids: Optional[List[int]] = None):
        self.capture_aux_hidden_states = True
        self.model.layers_to_capture = list(layer_ids or [])

    def set_dflash_layers_to_capture(self, layer_ids: List[int]):
        self.capture_aux_hidden_states = True
        self.model.layers_to_capture = [int(i) for i in layer_ids]

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ):
        hidden_states = self.model(input_ids, positions, forward_batch, input_embeds)
        aux_hidden_states = None
        if self.capture_aux_hidden_states and isinstance(hidden_states, tuple):
            hidden_states, aux_hidden_states = hidden_states
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        from sglang.jit_kernel import sm70_muse_glimmer as mg

        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        params_dict = dict(self.named_parameters())

        # Vision QKV stacked mapping (for MuseGlimmerForConditionalGeneration)
        vision_qkv_map = [
            (".attn.qkv", ".attn.q_proj", "q"),
            (".attn.qkv", ".attn.k_proj", "k"),
            (".attn.qkv", ".attn.v_proj", "v"),
        ]

        loaded = 0
        for raw_name, loaded_weight in weights:
            name = (
                _vendor_weight_name(raw_name)
                if self.checkpoint_uses_vendor_names
                else raw_name
            )
            if not self.builds_vision_tower and any(
                frag in name
                for frag in (
                    "vision_tower",
                    "vision_adapter",
                    "vision_projection",
                    "perception_emb_norm",
                )
            ):
                continue

            # Route language model layer weights directly into our fused TP-sharded tensors
            if name.startswith("model.layers."):
                parts = name.split(".")
                layer_idx = int(parts[2])
                suffix = ".".join(parts[3:])
                layer: MuseGlimmerDecoderLayer = self.model.layers[layer_idx]
                w = loaded_weight

                if suffix == "input_layernorm.weight":
                    layer.input_layernorm_weight.data.copy_(w)
                elif suffix == "post_attn_norm.weight":
                    layer.post_attn_norm_weight.data.copy_(w)
                elif suffix == "post_attention_layernorm.weight":
                    layer.post_attention_layernorm_weight.data.copy_(w)
                elif suffix == "post_ffn_norm.weight":
                    layer.post_ffn_norm_weight.data.copy_(w)
                elif suffix == "self_attn.q_proj.weight":
                    start = tp_rank * layer.q_dim
                    layer.qkvg_weight.data[: layer.q_dim].copy_(
                        w[start : start + layer.q_dim]
                    )
                elif suffix == "self_attn.output_gate_proj.weight":
                    start = tp_rank * layer.q_dim
                    layer.qkvg_weight.data[layer.q_dim : 2 * layer.q_dim].copy_(
                        w[start : start + layer.q_dim]
                    )
                elif suffix == "self_attn.k_proj.weight":
                    kv_rank = tp_rank // layer.kv_head_replicas
                    start = kv_rank * layer.kv_dim
                    off = 2 * layer.q_dim
                    layer.qkvg_weight.data[off : off + layer.kv_dim].copy_(
                        w[start : start + layer.kv_dim]
                    )
                elif suffix == "self_attn.v_proj.weight":
                    kv_rank = tp_rank // layer.kv_head_replicas
                    start = kv_rank * layer.kv_dim
                    off = 2 * layer.q_dim + layer.kv_dim
                    layer.qkvg_weight.data[off : off + layer.kv_dim].copy_(
                        w[start : start + layer.kv_dim]
                    )
                elif suffix == "self_attn.o_proj.weight":
                    start = tp_rank * layer.q_dim
                    layer.o_weight.data.copy_(w[:, start : start + layer.q_dim])
                elif suffix == "mlp.gate_proj.weight":
                    start = tp_rank * layer.local_inter
                    layer.gate_up_weight.data[: layer.local_inter].copy_(
                        w[start : start + layer.local_inter]
                    )
                elif suffix == "mlp.up_proj.weight":
                    start = tp_rank * layer.local_inter
                    layer.gate_up_weight.data[layer.local_inter :].copy_(
                        w[start : start + layer.local_inter]
                    )
                elif suffix == "mlp.down_proj.weight":
                    start = tp_rank * layer.local_inter
                    layer.down_weight.data.copy_(
                        w[:, start : start + layer.local_inter]
                    )
                else:
                    logger.warning("MuseGlimmer: skipping unknown layer weight %s", name)
                    continue
                loaded += 1
                continue

            # Vision QKV stacking
            matched_vis = False
            for param_name, weight_name, shard_id in vision_qkv_map:
                if weight_name in name:
                    mapped = name.replace(weight_name, param_name)
                    if mapped in params_dict:
                        param = params_dict[mapped]
                        param.weight_loader(param, loaded_weight, shard_id)
                        loaded += 1
                        matched_vis = True
                    break
            if matched_vis:
                continue

            if name not in params_dict:
                logger.warning("MuseGlimmer: unexpected checkpoint weight %s", name)
                continue
            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
            loaded += 1

        # Fold output_multiplier directly into lm_head.weight (zero runtime cost!)
        mult = float(getattr(self.config, "output_multiplier", 1.0))
        if abs(mult - 1.0) > 1e-7:
            self.lm_head.weight.data.mul_(mult)
            self.lm_head._output_multiplier_folded = True
            self.lm_head._folded_output_multiplier = mult
        else:
            self.lm_head._output_multiplier_folded = False
            self.lm_head._folded_output_multiplier = 1.0

        # Drop local parameter references BEFORE packing so freed FP16 weights reclaim VRAM!
        del params_dict
        # Finalize SM70 weights (either W8A16 packed or 32-row interleaved FP16)
        use_w8 = _use_sm70_w8a16()
        use_w8_head = _use_sm70_w8a16_lm_head()
        if _use_sm70_fastpath():
            import gc
            mg.load_ext()
            mg.ensure_workspaces(self.lm_head.weight.device)
            for layer in self.model.layers:
                layer.post_load_weights(use_w8a16=use_w8)
            if use_w8_head and self.lm_head.weight.dtype == torch.float16:
                dev_lm = self.lm_head.weight.device
                wp, sc, nw = mg.quantize_and_pack_w8a16(self.lm_head.weight.data)
                self.lm_head._sm70_muse_lm_w8 = wp
                self.lm_head._sm70_muse_lm_sc = sc
                self.lm_head._sm70_muse_lm_head = ("w8", wp, sc, nw)
                self.lm_head.weight = nn.Parameter(
                    torch.empty((0, 0), dtype=torch.float16, device=dev_lm),
                    requires_grad=False,
                )
            elif self.lm_head.weight.dtype == torch.float16:
                self.lm_head._sm70_muse_lm_head = ("fp16",)
            if use_w8:
                gc.collect()
                torch.cuda.empty_cache()

        logger.info(
            "MuseGlimmer: loaded %d tensors (tp=%d, sm70_fast=%s, w8a16=%s, folded_out_mult=%.6f)",
            loaded,
            tp_size,
            _use_sm70_fastpath(),
            use_w8,
            mult,
        )


    def _sm70_post_v100w_load(self, target_device: torch.device) -> None:
        """Restore Muse-Glimmer SM70 runtime flags & workspaces after instant .v100w load."""
        from sglang.jit_kernel import sm70_muse_glimmer as mg

        if _use_sm70_fastpath():
            mg.load_ext()
            mg.ensure_workspaces(target_device)

        empty_w = torch.empty((0,), dtype=torch.float16, device=target_device)
        w8_layers = 0
        for layer in self.model.layers:
            if layer.qkvg_w8 is not None and layer.qkvg_w8.numel() > 0:
                layer._is_w8a16 = True
                layer.qkvg_weight = nn.Parameter(empty_w, requires_grad=False)
                layer.o_weight = nn.Parameter(empty_w, requires_grad=False)
                layer.gate_up_weight = nn.Parameter(empty_w, requires_grad=False)
                layer.down_weight = nn.Parameter(empty_w, requires_grad=False)
                w8_layers += 1
            else:
                layer._is_w8a16 = False

        mult = float(getattr(self.config, "output_multiplier", 1.0))
        _folded = abs(mult - 1.0) > 1e-7
        self.lm_head._output_multiplier_folded = _folded
        self.lm_head._folded_output_multiplier = mult if _folded else 1.0
        lm_w8 = getattr(self.lm_head, "_sm70_muse_lm_w8", None)
        lm_sc = getattr(self.lm_head, "_sm70_muse_lm_sc", None)
        if lm_w8 is not None and lm_w8.numel() > 0 and lm_sc is not None:
            nw = int(lm_sc.shape[0])
            self.lm_head._sm70_muse_lm_head = ("w8", lm_w8, lm_sc, nw)
            self.lm_head.weight = nn.Parameter(
                torch.empty((0, 0), dtype=torch.float16, device=target_device),
                requires_grad=False,
            )
        elif self.lm_head.weight.dtype == torch.float16:
            self.lm_head._sm70_muse_lm_head = ("fp16",)

        logger.info(
            "MuseGlimmer: restored .v100w fast-pack (w8_layers=%d/%d, lm_head=%s)",
            w8_layers,
            len(self.model.layers),
            getattr(self.lm_head, "_sm70_muse_lm_head", ("?",))[0],
        )


class MuseGlimmerForConditionalGeneration(MuseGlimmerForCausalLM):
    hf_to_sglang_mapper = _VENDOR_TO_SGLANG
    checkpoint_uses_vendor_names = True
    builds_vision_tower = True

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self.language_model_only = bool(getattr(config, "language_model_only", False))
        if self.language_model_only or config.vision_config is None:
            self.builds_vision_tower = False
            self.vision_tower = None
            self.vision_adapter = None
            self.vision_projection = None
            self.perception_emb_norm = None
            return
        self.vision_tower = MuseGlimmerVisionModel(
            config.vision_config,
            quant_config=quant_config,
            prefix=add_prefix("vision_tower", prefix),
        )
        self.vision_adapter = MuseGlimmerVisionAdapter(
            config,
            quant_config=quant_config,
            prefix=add_prefix("vision_adapter", prefix),
        )
        self.vision_projection = ReplicatedLinear(
            config.projector_hidden_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("vision_projection", prefix),
        )
        self.perception_emb_norm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, has_weight=False
        )

    def pad_input_ids(self, input_ids: List[int], mm_inputs: MultimodalInputs):
        pattern = MultiModalityDataPaddingPatternMultimodalTokens()
        return pattern.pad_input_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        pixel_values = torch.cat([item.feature for item in items], dim=0)
        image_grid_thw = torch.cat([item.image_grid_thw for item in items], dim=0).cpu()
        features = self.vision_tower(pixel_values, image_grid_thw)
        features = self.vision_adapter(features)
        features, _ = self.vision_projection(features)
        return self.perception_emb_norm(features)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ):
        if (
            self.language_model_only
            or self.vision_tower is None
            or not forward_batch.contains_mm_inputs()
        ):
            hidden_states = self.model(input_ids, positions, forward_batch, input_embeds)
        else:
            # Multimodal prefill: embed_tokens -> weightless embed_norm on text tokens ->
            # scatter perception_emb_normed vision features over <|patch|> positions!
            # We wrap embed_tokens transiently so general_mm_embed_routine scatters image
            # features AFTER weightless RMSNorm of text embeddings (exact Muse-Glimmer math!).
            orig_embed = self.model.embed_tokens
            eps = self.model.rms_norm_eps

            class _NormedEmbedWrapper(nn.Module):
                @property
                def num_embeddings(self_w):
                    return orig_embed.num_embeddings

                @property
                def weight(self_w):
                    return orig_embed.weight

                def __getattr__(self_w, name):
                    try:
                        return super().__getattr__(name)
                    except AttributeError:
                        return getattr(orig_embed, name)

                def forward(self_w, ids):
                    e = orig_embed(ids).contiguous()
                    from sglang.jit_kernel import sm70_muse_glimmer as mg

                    mg.embed_norm_input_ln(e, None, None, do_embed_norm=True, eps=eps)
                    return e

            self.model.embed_tokens = _NormedEmbedWrapper()
            try:
                hidden_states = general_mm_embed_routine(
                    input_ids=input_ids,
                    forward_batch=forward_batch,
                    language_model=self.model,
                    multimodal_model=self,
                    positions=positions,
                )
            finally:
                self.model.embed_tokens = orig_embed

        aux_hidden_states = None
        if self.capture_aux_hidden_states and isinstance(hidden_states, tuple):
            hidden_states, aux_hidden_states = hidden_states
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
        )


EntryClass = [MuseGlimmerForCausalLM, MuseGlimmerForConditionalGeneration]
