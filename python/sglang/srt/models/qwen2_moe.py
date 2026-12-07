# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2023-2024 SGLang Team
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

# Adapted from
# https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen2_moe.py
"""Inference-only Qwen2MoE model compatible with HuggingFace weights."""

import logging
import os
from contextlib import nullcontext
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.batch_overlap.two_batch_overlap import model_forward_maybe_tbo
from sglang.srt.distributed import (
    get_moe_data_parallel_world_size,
    get_moe_expert_parallel_world_size,
    get_pp_group,
    get_pp_indices,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from sglang.srt.distributed.parallel_state import (
    get_attn_context_model_parallel_world_size,
)
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.communicator import (
    LayerCommunicator,
    LayerScatterModes,
    ScatterMode,
)
from sglang.srt.layers.dp_attention import (
    get_attention_tp_rank,
    get_attention_tp_size,
    is_dp_attention_enabled,
)
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe import (
    get_moe_a2a_backend,
    should_skip_post_experts_all_reduce,
)
from sglang.srt.layers.moe.ep_moe.layer import get_moe_impl_class
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopK, TopKOutputChecker
from sglang.srt.layers.moe.utils import (
    RoutingMethodType,
    filter_moe_weight_param_global_expert,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
from sglang.srt.layers.utils.cp_utils import (
    cp_all_gather_rerange_output,
    cp_split_and_rebuild_data,
    cp_split_and_rebuild_position,
    is_prefill_context_parallel_enabled,
)
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.cuda_graph_runner import get_is_capture_mode
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.server_args import get_global_server_args
from sglang.srt.utils import (
    add_prefix,
    cpu_has_amx_support,
    get_bool_env_var,
    is_cpu,
    is_cuda,
    is_hip,
    is_npu,
    make_layers,
    use_intel_amx_backend,
)

if is_npu():
    from sglang.srt.hardware_backend.npu.cmo import (
        shared_expert_on_independent_stream,
        wait_share_stream,
    )

from sglang.srt.environ import envs
from sglang.srt.utils.hf_transformers_utils import get_rope_config

logger = logging.getLogger(__name__)

_is_cuda = is_cuda()
_is_cpu = is_cpu()
_is_cpu_amx_available = cpu_has_amx_support()
_is_hip = is_hip()
_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and _is_hip


def can_fuse_shared_expert(
    config: PretrainedConfig,
    quant_config: Optional[QuantizationConfig],
) -> bool:
    """Whether the shared expert may be fused as an extra MoE expert (Qwen3.5 + Aiter).

    Caller must still gate on ``support_shared_expert_fusion`` and ``_use_aiter``.
    """
    if (
        get_global_server_args().disable_shared_experts_fusion is True
        or getattr(config, "shared_expert_intermediate_size", 0) <= 0
        or config.shared_expert_intermediate_size != config.moe_intermediate_size
        or get_moe_a2a_backend().is_deepep()
    ):
        return False

    # If the shared expert is excluded from quantization (stored as FP32 in the
    # checkpoint), fusing it into the quantized MoE weight tensor requires online
    # quantization which is not supported. Disable fusion in this case.
    if quant_config is not None:
        exclude_layers = getattr(quant_config, "exclude_layers", [])
        if any(
            "shared_expert" in layer
            and "shared_expert_gate" not in layer
            and not layer.startswith("mtp.")
            for layer in exclude_layers
        ):
            return False

    return True


class Qwen2MoeMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: Optional[QuantizationConfig] = None,
        reduce_results: bool = True,
        prefix: str = "",
        tp_rank: Optional[int] = None,
        tp_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=add_prefix("down_proj", prefix),
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Only silu is supported for now."
            )
        self.act_fn = SiluAndMul()

    def forward(
        self,
        x,
        should_allreduce_fusion: bool = False,
        use_reduce_scatter: bool = False,
    ):
        fused_act = getattr(self.gate_up_proj, "forward_fused_silu_and_mul", None)
        fused_x = fused_act(x) if fused_act is not None else None
        if fused_x is None:
            gate_up, _ = self.gate_up_proj(x)
            x = self.act_fn(gate_up)
        else:
            x = fused_x
        x, _ = self.down_proj(
            x, skip_all_reduce=should_allreduce_fusion or use_reduce_scatter
        )
        return x


class Qwen2MoeSparseMoeBlock(nn.Module):
    def __init__(
        self,
        layer_id: int,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        alt_stream: Optional[torch.cuda.Stream] = None,
        prefix: str = "",
        is_nextn: bool = False,
        support_shared_expert_fusion: bool = False,
    ):
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.layer_id = layer_id
        self.alt_stream = alt_stream
        if self.tp_size > config.num_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.num_experts}."
            )
        self.num_experts = config.num_experts
        self.num_shared_experts = 0
        self.num_fused_shared_experts = 0
        if hasattr(config, "n_shared_experts"):
            # config defines the number of shared experts
            self.num_shared_experts = config.n_shared_experts
        elif (
            hasattr(config, "shared_expert_intermediate_size")
            and config.shared_expert_intermediate_size > 0
        ):
            # n_shared_experts is not defined, but shared_expert_intermediate_size is defined, so we use 1 as the number of shared experts
            self.num_shared_experts = 1

        self.enable_shared_expert_fusion = False  # default to False
        if _use_aiter:
            # enable shared expert fusion when use aiter
            self.enable_shared_expert_fusion = (
                support_shared_expert_fusion
                and can_fuse_shared_expert(config, quant_config)
            )
        if self.enable_shared_expert_fusion:
            self.num_fused_shared_experts = self.num_shared_experts

        self.topk = TopK(
            top_k=config.num_experts_per_tok,
            renormalize=config.norm_topk_prob,
            layer_id=layer_id,
        )

        self.experts = get_moe_impl_class(quant_config)(
            layer_id=self.layer_id,
            top_k=(
                config.num_experts_per_tok
                if not self.enable_shared_expert_fusion
                else config.num_experts_per_tok + self.num_fused_shared_experts
            ),
            num_experts=(
                config.num_experts + get_global_server_args().ep_num_redundant_experts
                if not self.enable_shared_expert_fusion
                else config.num_experts
                + get_global_server_args().ep_num_redundant_experts
                + self.num_fused_shared_experts
            ),
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            quant_config=quant_config,
            prefix=add_prefix("experts", prefix),
            routing_method_type=RoutingMethodType.RenormalizeNaive,
            num_fused_shared_experts=self.num_fused_shared_experts,
        )

        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.num_experts,
            bias=False,
            quant_config=None,
            prefix=add_prefix("gate", prefix),
        )
        # When enable_shared_expert_fusion, the shared expert runs inside the MoE kernel
        # (via _append_shared_to_topk_output); a separate shared_expert MLP would
        # double-count. If fusion is off (num_fused_shared_experts == 0), keep shared_expert.
        if (
            config.shared_expert_intermediate_size > 0
            and not self.enable_shared_expert_fusion
        ):
            self.shared_expert = Qwen2MoeMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.shared_expert_intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=False,
                prefix=add_prefix("shared_expert", prefix),
                **(
                    dict(tp_rank=0, tp_size=1)
                    if (
                        get_moe_a2a_backend().is_deepep()
                        or get_moe_a2a_backend().is_flashinfer()
                    )
                    else {}
                ),
            )
        else:
            self.shared_expert = None
        if _is_cpu and _is_cpu_amx_available:
            self.shared_expert_gate = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=None,
                prefix=add_prefix("shared_expert_gate", prefix),
            )
        else:
            self.shared_expert_gate = torch.nn.Linear(config.hidden_size, 1, bias=False)

        if get_moe_a2a_backend().is_deepep():
            # TODO: we will support tp < ep in the future
            self.ep_size = get_moe_expert_parallel_world_size()
            self.num_experts = (
                config.num_experts + get_global_server_args().ep_num_redundant_experts
            )
            self.top_k = config.num_experts_per_tok
        self.is_nextn = is_nextn

    def get_moe_weights(self):
        return [
            x.data
            for name, x in self.experts.named_parameters()
            if name not in ["correction_bias"]
            and filter_moe_weight_param_global_expert(
                name, x, self.experts.num_local_experts
            )
        ]

    def _get_shared_expert_weights(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return sigmoid(shared_expert_gate) for fused shared expert weights."""
        if not self.enable_shared_expert_fusion or self.shared_expert_gate is None:
            return None
        shared_out = self.shared_expert_gate(hidden_states)
        shared_logits = shared_out[0] if isinstance(shared_out, tuple) else shared_out
        return F.sigmoid(shared_logits)

    def _append_shared_to_topk_output(
        self,
        topk_output: StandardTopKOutput,
        hidden_states: torch.Tensor,
    ) -> StandardTopKOutput:
        """Append shared expert ids and weights to topk output before fused MoE."""
        if not self.enable_shared_expert_fusion:
            return topk_output
        shared_weights = self._get_shared_expert_weights(hidden_states)
        if shared_weights is None:
            return topk_output

        from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_kernels import (
            fused_append_shared_experts_with_weights,
        )

        fused_topk_ids, fused_topk_weights = fused_append_shared_experts_with_weights(
            topk_output.topk_ids,
            topk_output.topk_weights,
            shared_weights,
            self.num_fused_shared_experts,
            N=self.num_experts,
        )
        return StandardTopKOutput(
            topk_weights=fused_topk_weights,
            topk_ids=fused_topk_ids,
            router_logits=topk_output.router_logits,
        )

    def _forward_shared_experts(
        self, hidden_states: torch.Tensor, defer_gate: bool = False
    ):
        shared_output = None
        shared_gate = None
        if self.shared_expert is not None:
            shared_output = self.shared_expert(hidden_states)
            if self.shared_expert_gate is not None:
                if defer_gate:
                    shared_gate = F.sigmoid(self.shared_expert_gate(hidden_states))
                elif use_intel_amx_backend(self.shared_expert_gate):
                    shared_output = torch.ops.sgl_kernel.fused_linear_sigmoid_mul(
                        hidden_states,
                        self.shared_expert_gate.weight,
                        self.shared_expert_gate.bias,
                        True,
                        shared_output,
                    )
                else:
                    from sglang.jit_kernel.sm70_qwen_fusions import (
                        gate,
                        gate_supported,
                    )

                    if gate_supported(
                        hidden_states,
                        self.shared_expert_gate.weight,
                        shared_output,
                        self.shared_expert_gate.bias,
                    ):
                        shared_output = gate(
                            hidden_states, self.shared_expert_gate.weight, shared_output
                        )
                    else:
                        shared_output = (
                            F.sigmoid(self.shared_expert_gate(hidden_states))
                            * shared_output
                        )

        if defer_gate:
            return shared_output, shared_gate
        return shared_output

    def _forward_deepep(self, hidden_states: torch.Tensor, forward_batch: ForwardBatch):
        enable_dual_stream = (
            is_npu()
            and envs.SGLANG_NPU_USE_MULTI_STREAM.get()
            and forward_batch.forward_mode.is_cuda_graph()
        )
        shared_output = None
        if hidden_states.shape[0] > 0:
            # router_logits: (num_tokens, n_experts)
            router_logits, _ = self.gate(hidden_states)
            if enable_dual_stream:
                shared_output = shared_expert_on_independent_stream(
                    hidden_states.clone(), self._forward_shared_experts
                )
            else:
                shared_output = self._forward_shared_experts(hidden_states)
            topk_output = self.topk(
                hidden_states,
                router_logits,
                num_token_non_padded=forward_batch.num_token_non_padded,
                expert_location_dispatch_info=(
                    ExpertLocationDispatchInfo.init_new(
                        layer_id=self.layer_id,
                    )
                    if not self.is_nextn
                    else None
                ),
            )
        else:
            topk_output = self.topk.empty_topk_output(hidden_states.device)
        final_hidden_states = self.experts(
            hidden_states=hidden_states,
            topk_output=topk_output,
        )
        if enable_dual_stream:
            wait_share_stream()

        if shared_output is not None:
            final_hidden_states.add_(shared_output)

        return final_hidden_states

    def _forward_router_experts(self, hidden_states: torch.Tensor):
        # router_logits: (num_tokens, n_experts)
        router_logits, _ = self.gate(hidden_states)
        topk_output = self.topk(hidden_states, router_logits)
        if self.enable_shared_expert_fusion and TopKOutputChecker.format_is_standard(
            topk_output
        ):
            topk_output = self._append_shared_to_topk_output(topk_output, hidden_states)
        return self.experts(hidden_states, topk_output)

    def forward_normal_dual_stream(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        current_stream = torch.cuda.current_stream()
        self.alt_stream.wait_stream(current_stream)
        shared_input = (
            hidden_states
            if getattr(self.experts.quant_method, "preserves_input", False)
            else hidden_states.clone()
        )
        shared_output = self._forward_shared_experts(shared_input)

        with torch.cuda.stream(self.alt_stream):
            router_output = self._forward_router_experts(hidden_states)

        current_stream.wait_stream(self.alt_stream)

        return router_output, shared_output

    def _maybe_init_sm70_fused_router_shared(self, hidden_states: torch.Tensor) -> bool:
        if getattr(self, "_sm70_fused_rs_checked", False):
            return getattr(self, "_sm70_fused_rs_w", None) is not None
        if torch.cuda.is_current_stream_capturing():
            return False
        self._sm70_fused_rs_checked = True
        self._sm70_fused_rs_w = None
        if os.environ.get("SGLANG_SM70_FUSE_ROUTER_SHARED", "1") == "0":
            return False
        if (
            self.shared_expert is None
            or self.enable_shared_expert_fusion
            or not hidden_states.is_cuda
            or hidden_states.dtype != torch.float16
            or torch.cuda.get_device_capability(hidden_states.device) != (7, 0)
            or getattr(self.gate, "bias", None) is not None
            or getattr(self.shared_expert.gate_up_proj, "bias", None) is not None
        ):
            return False
        tc = getattr(self.topk, "topk_config", None)
        if (
            tc is None
            or tc.top_k != 8
            or not tc.renormalize
            or tc.scoring_func != "softmax"
            or tc.use_grouped_topk
            or tc.correction_bias is not None
            or tc.custom_routing_function is not None
        ):
            return False
        wg = getattr(self.gate, "weight", None)
        ws = getattr(self.shared_expert.gate_up_proj, "weight", None)
        if (
            wg is None
            or ws is None
            or wg.dtype != torch.float16
            or ws.dtype != torch.float16
            or not wg.is_cuda
            or not ws.is_cuda
            or wg.ndim != 2
            or ws.ndim != 2
            or wg.shape[0] != 256
            or ws.shape[0] % 2 != 0
            or wg.shape[1] != ws.shape[1]
        ):
            return False
        from sglang.jit_kernel.sm70_fp8_moe import load_fp8_moe_ext

        ext = load_fp8_moe_ext()
        if ext is None or not hasattr(ext, "topk8_e256_softmax_silu_mul"):
            return False
        n_g, k = wg.shape
        n_s = ws.shape[0]
        wgate = (
            getattr(self.shared_expert_gate, "weight", None)
            if (
                self.shared_expert_gate is not None
                and getattr(self.shared_expert_gate, "bias", None) is None
            )
            else None
        )
        can_fuse_gate = (
            wgate is not None
            and wgate.is_cuda
            and wgate.dtype == torch.float16
            and wgate.ndim == 2
            and wgate.shape == (1, k)
            and hasattr(ext, "topk8_e256_softmax_silu_mul_gate")
        )
        if can_fuse_gate:
            fused = torch.zeros(
                (n_g + n_s + 8, k), dtype=torch.float16, device=wg.device
            )
            fused[:n_g].copy_(wg.data)
            fused[n_g : n_g + n_s].copy_(ws.data)
            fused[n_g + n_s : n_g + n_s + 1].copy_(wgate.data)
            wg.data = fused[:n_g]
            ws.data = fused[n_g : n_g + n_s]
            wgate.data = fused[n_g + n_s : n_g + n_s + 1]
            self._sm70_fused_rs_w = fused
            self._sm70_fused_rs_w_nogate = fused[: n_g + n_s]
            self._sm70_fused_rs_has_gate = True
        else:
            fused = torch.empty((n_g + n_s, k), dtype=torch.float16, device=wg.device)
            fused[:n_g].copy_(wg.data)
            fused[n_g:].copy_(ws.data)
            # Share storage so zero extra VRAM is used and fallback paths stay valid.
            wg.data = fused[:n_g]
            ws.data = fused[n_g:]
            self._sm70_fused_rs_w = fused
            self._sm70_fused_rs_w_nogate = fused
            self._sm70_fused_rs_has_gate = False
        self._sm70_fused_rs_inter = n_s // 2
        return True

    def _forward_sm70_fused_router_shared(
        self,
        hidden_states: torch.Tensor,
        use_reduce_scatter: bool,
    ):
        from sglang.jit_kernel import sm70_dense_gemv as dgemv
        from sglang.jit_kernel.sm70_fp8_moe import (
            clear_pending_sorted_routes,
            set_pending_sorted_routes,
            sm70_topk8_e256_softmax_silu_mul,
            sm70_topk8_e256_softmax_silu_mul_gate,
            sm70_topk8_e256_softmax_silu_mul_sort_v4,
        )
        from sglang.jit_kernel.sm70_qwen_fusions import gate, gate_supported

        _precomputed_shared_gate = None
        _pre_sorted_routes = None
        _m_tok = hidden_states.shape[0]
        if (
            _m_tok >= 5
            and getattr(self, "_sm70_fused_rs_has_gate", False)
        ):
            if dgemv.supported(hidden_states, self._sm70_fused_rs_w):
                fused_out = dgemv.linear(hidden_states, self._sm70_fused_rs_w)
            else:
                fused_out = F.linear(hidden_states, self._sm70_fused_rs_w)
            _res_sort = (
                sm70_topk8_e256_softmax_silu_mul_sort_v4(
                    fused_out, self._sm70_fused_rs_inter
                )
                if (5 <= _m_tok <= 12 and getattr(self.experts, "ep_size", 1) == 1)
                else None
            )
            if _res_sort is not None:
                (
                    topk_weights,
                    topk_ids,
                    shared_inter,
                    _precomputed_shared_gate,
                    _sr,
                    _te,
                    _tt,
                ) = _res_sort
                _pre_sorted_routes = (_sr, _te, _tt)
            else:
                (
                    topk_weights,
                    topk_ids,
                    shared_inter,
                    _precomputed_shared_gate,
                ) = sm70_topk8_e256_softmax_silu_mul_gate(
                    fused_out, self._sm70_fused_rs_inter
                )
        else:
            fused_w = getattr(self, "_sm70_fused_rs_w_nogate", self._sm70_fused_rs_w)
            if dgemv.supported(hidden_states, fused_w):
                fused_out = dgemv.linear(hidden_states, fused_w)
            else:
                fused_out = F.linear(hidden_states, fused_w)
            topk_weights, topk_ids, shared_inter = sm70_topk8_e256_softmax_silu_mul(
                fused_out, self._sm70_fused_rs_inter
            )
        from sglang.jit_kernel.sm70_fp8_moe import (
            clear_pending_shared_down_reduce,
            set_pending_shared_down_reduce,
            sm70_shared_down_gate_add_inplace,
            sm70_shared_gate_add_inplace,
            was_shared_down_reduce_consumed,
        )

        _did_set_moe_rs = False
        _use_fused_gate_add = False
        _use_fused_down_gate_add = False
        shared_output = None
        _wd = getattr(self.shared_expert.down_proj, "weight", None)
        _can_moe_rs = False
        if (
            use_reduce_scatter
            and self.tp_size == 4
            and getattr(self.experts, "ep_size", 1) == 1
            and hidden_states.shape[0] >= 256
            and hidden_states.shape[0] % 4 == 0
        ):
            from sglang.jit_kernel import sm70_nv2_p2p as _nv2

            _can_moe_rs = _nv2.is_moe_rs_allowed() and _nv2.can_moe_sum_add_rs(
                hidden_states.shape[0],
                hidden_states.shape[1],
                hidden_states.dtype,
                hidden_states.device,
            )
        if (
            not _can_moe_rs
            and self.shared_expert_gate is not None
            and getattr(self.shared_expert_gate, "bias", None) is None
            and getattr(self.shared_expert.down_proj, "bias", None) is None
            and not getattr(self.shared_expert.down_proj, "reduce_results", False)
            and _wd is not None
            and _wd.dtype == torch.float16
            and shared_inter.shape[1] in (128, 160, 256, 320, 512)
        ):
            _use_fused_down_gate_add = True
        else:
            shared_output, _ = self.shared_expert.down_proj(
                shared_inter, skip_all_reduce=False
            )
        _pending_shared_gate = _precomputed_shared_gate
        if _can_moe_rs:
            from sglang.jit_kernel import sm70_nv2_p2p as _nv2

            if self.shared_expert_gate is not None and _pending_shared_gate is None:
                if gate_supported(
                    hidden_states,
                    self.shared_expert_gate.weight,
                    shared_output,
                    self.shared_expert_gate.bias,
                ):
                    shared_output = gate(
                        hidden_states, self.shared_expert_gate.weight, shared_output
                    )
                else:
                    _pending_shared_gate = F.sigmoid(
                        self.shared_expert_gate(hidden_states)
                    )
            _nv2.set_pending_moe_rs(shared_output, _pending_shared_gate)
            _did_set_moe_rs = True
        elif _use_fused_down_gate_add:
            pass
        elif _pending_shared_gate is not None:
            pass
        elif (
            self.shared_expert_gate is not None
            and getattr(self.shared_expert_gate, "bias", None) is None
        ):
            _use_fused_gate_add = True
        elif self.shared_expert_gate is not None:
            shared_output = (
                F.sigmoid(self.shared_expert_gate(hidden_states)) * shared_output
            )

        topk_output = StandardTopKOutput(
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            router_logits=fused_out[:, :256],
        )
        _did_set_sd_reduce = False
        if (
            _use_fused_down_gate_add
            and not _did_set_moe_rs
            and 5 <= _m_tok <= 64
            and shared_inter.shape[1] in (128, 256)
            and topk_ids.shape[1] == 8
        ):
            set_pending_shared_down_reduce(
                shared_inter,
                self.shared_expert.down_proj.weight,
                hidden_states,
                self.shared_expert_gate.weight,
                _precomputed_shared_gate,
            )
            _did_set_sd_reduce = True
        if _pre_sorted_routes is not None:
            set_pending_sorted_routes(
                _pre_sorted_routes[0],
                _pre_sorted_routes[1],
                _pre_sorted_routes[2],
                _m_tok,
                8,
                256,
            )
        try:
            final_hidden_states = self.experts(hidden_states, topk_output)
        finally:
            if _did_set_moe_rs:
                from sglang.jit_kernel import sm70_nv2_p2p as _nv2
                _nv2.clear_pending_moe_rs()
            if _did_set_sd_reduce:
                clear_pending_shared_down_reduce()
            if _pre_sorted_routes is not None:
                clear_pending_sorted_routes()
        if _did_set_sd_reduce and was_shared_down_reduce_consumed():
            return final_hidden_states, None, False
        if _use_fused_down_gate_add:
            if sm70_shared_down_gate_add_inplace(
                final_hidden_states,
                shared_inter,
                self.shared_expert.down_proj.weight,
                hidden_states,
                self.shared_expert_gate.weight,
                _precomputed_shared_gate,
            ):
                return final_hidden_states, None, False
            shared_output, _ = self.shared_expert.down_proj(
                shared_inter, skip_all_reduce=False
            )
            _use_fused_gate_add = True
        if _use_fused_gate_add:
            if sm70_shared_gate_add_inplace(
                final_hidden_states,
                hidden_states,
                self.shared_expert_gate.weight,
                shared_output,
            ):
                return final_hidden_states, None, False
            shared_output = (
                F.sigmoid(self.shared_expert_gate(hidden_states)) * shared_output
            )
        if _pending_shared_gate is not None and shared_output is not None and not (
            _did_set_moe_rs and final_hidden_states.shape[0] * 4 == hidden_states.shape[0]
        ):
            shared_output = _pending_shared_gate * shared_output
        return final_hidden_states, shared_output, _did_set_moe_rs

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: Optional[ForwardBatch] = None,
        use_reduce_scatter: bool = False,
        should_allreduce_fusion: bool = False,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)

        if get_moe_a2a_backend().is_deepep():
            return self._forward_deepep(hidden_states, forward_batch)

        if hidden_states.shape[0] == 0:
            # M=0 guard for idle DP ranks: skip shared_experts and gate
            # (which crash on empty tensors in FP4 GEMM), but still call
            # self.experts() to participate in alltoall collective.
            shared_output = None
            topk_output = self.topk.empty_topk_output(hidden_states.device)
            final_hidden_states = self.experts(hidden_states, topk_output)
        elif (hidden_states.shape[0] <= 512 or os.environ.get("SGLANG_SM70_FUSE_ROUTER_SHARED_PREFILL", "1") != "0") and self._maybe_init_sm70_fused_router_shared(hidden_states):
            final_hidden_states, shared_output, _did_set_moe_rs = (
                self._forward_sm70_fused_router_shared(hidden_states, use_reduce_scatter)
            )
            if _did_set_moe_rs and final_hidden_states.shape[0] * 4 == num_tokens:
                return final_hidden_states
        elif self.alt_stream is not None and get_is_capture_mode():
            final_hidden_states, shared_output = self.forward_normal_dual_stream(
                hidden_states
            )
        else:
            _can_nv2_rs = False
            if (
                use_reduce_scatter
                and self.tp_size == 4
                and getattr(self.experts, "ep_size", 1) == 1
                and hidden_states.is_cuda
                and hidden_states.dtype == torch.float16
                and hidden_states.shape[0] >= 256
                and hidden_states.shape[0] % 4 == 0
            ):
                from sglang.jit_kernel import sm70_nv2_p2p as _nv2

                if _nv2.is_moe_rs_allowed() and _nv2.can_moe_sum_add_rs(
                    hidden_states.shape[0], hidden_dim, hidden_states.dtype, hidden_states.device
                ):
                    _can_nv2_rs = True
            _deferred_gate = None
            if _can_nv2_rs:
                shared_output, _deferred_gate = self._forward_shared_experts(
                    hidden_states, defer_gate=True
                )
                _nv2.set_pending_moe_rs(shared_output, _deferred_gate)
                _did_set_moe_rs = True
            else:
                shared_output = self._forward_shared_experts(hidden_states)
                _did_set_moe_rs = False
            try:
                final_hidden_states = self._forward_router_experts(hidden_states)
            finally:
                if _did_set_moe_rs:
                    from sglang.jit_kernel import sm70_nv2_p2p as _nv2
                    _nv2.clear_pending_moe_rs()
            if _did_set_moe_rs and final_hidden_states.shape[0] * 4 == num_tokens:
                return final_hidden_states
            if _deferred_gate is not None and shared_output is not None:
                shared_output = _deferred_gate * shared_output

        if shared_output is not None:
            final_hidden_states += shared_output
        if (
            self.tp_size > 1
            and not should_skip_post_experts_all_reduce(
                is_tp_path=True,
                use_reduce_scatter=use_reduce_scatter,
                should_allreduce_fusion=should_allreduce_fusion,
            )
            and not get_moe_a2a_backend().is_flashinfer()
        ):
            final_hidden_states = tensor_model_parallel_all_reduce(final_hidden_states)

        # Debug removed - was causing issues during CUDA graph capture

        return final_hidden_states.view(num_tokens, hidden_dim)


class Qwen2MoeAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        layer_id: int = 0,
        rope_theta: float = 10000,
        rope_scaling: Optional[Dict[str, Any]] = None,
        max_position_embeddings: int = 8192,
        qkv_bias: int = True,
        quant_config: Optional[QuantizationConfig] = None,
        dual_chunk_attention_config: Optional[dict[str, Any]] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size

        attn_tp_rank = get_attention_tp_rank()
        attn_tp_size = get_attention_tp_size()

        self.total_num_heads = num_heads
        assert self.total_num_heads % attn_tp_size == 0
        self.num_heads = self.total_num_heads // attn_tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= attn_tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % attn_tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert attn_tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // attn_tp_size)
        self.head_dim = hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
            quant_config=quant_config,
            tp_rank=attn_tp_rank,
            tp_size=attn_tp_size,
            prefix=add_prefix("qkv_proj", prefix),
        )

        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            tp_rank=attn_tp_rank,
            tp_size=attn_tp_size,
            reduce_results=False,
            prefix=add_prefix("o_proj", prefix),
        )

        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position_embeddings,
            base=rope_theta,
            rope_scaling=rope_scaling,
            dual_chunk_attention_config=dual_chunk_attention_config,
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
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v, forward_batch)
        output, _ = self.o_proj(attn_output)
        return output


class Qwen2MoeDecoderLayer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        start_layer: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.start_layer = start_layer
        rope_theta, rope_scaling = get_rope_config(config)
        max_position_embeddings = getattr(config, "max_position_embeddings", 8192)
        qkv_bias = getattr(config, "qkv_bias", True)
        dual_chunk_attention_config = getattr(
            config, "dual_chunk_attention_config", None
        )
        self.self_attn = Qwen2MoeAttention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            layer_id=layer_id,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=max_position_embeddings,
            quant_config=quant_config,
            dual_chunk_attention_config=dual_chunk_attention_config,
            qkv_bias=qkv_bias,
            prefix=add_prefix("self_attn", prefix),
        )

        self.layer_id = layer_id

        self.attn_tp_size = get_attention_tp_size()
        self.attn_tp_rank = get_attention_tp_rank()

        # Qwen2MoE all layers are sparse and have no nextn now
        self.is_layer_sparse = True
        is_previous_layer_sparse = True
        is_next_layer_sparse = True

        self.layer_scatter_modes = LayerScatterModes.init_new(
            layer_id=layer_id,
            num_layers=config.num_hidden_layers,
            is_layer_sparse=self.is_layer_sparse,
            is_previous_layer_sparse=is_previous_layer_sparse,
            is_next_layer_sparse=is_next_layer_sparse,
        )

        if self.is_layer_sparse:
            self.mlp = Qwen2MoeSparseMoeBlock(
                layer_id=layer_id,
                config=config,
                quant_config=quant_config,
                alt_stream=alt_stream,
                prefix=add_prefix("mlp", prefix),
            )
        else:
            self.mlp = Qwen2MoeMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.layer_communicator = LayerCommunicator(
            layer_scatter_modes=self.layer_scatter_modes,
            input_layernorm=self.input_layernorm,
            post_attention_layernorm=self.post_attention_layernorm,
            allow_reduce_scatter=True,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        residual: Optional[torch.Tensor],
        captured_last_layer_outputs: Optional[List[torch.Tensor]] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        hidden_states, residual = (
            self.layer_communicator.prepare_attn_and_capture_last_layer_outputs(
                hidden_states,
                residual,
                forward_batch,
                captured_last_layer_outputs=captured_last_layer_outputs,
                **kwargs,
            )
        )

        if hidden_states.shape[0] != 0:
            hidden_states = self.self_attn(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )

        hidden_states, residual = self.layer_communicator.prepare_mlp(
            hidden_states, residual, forward_batch
        )

        # For DP with padding, reduce scatter can be used instead of all-reduce.
        use_reduce_scatter = self.layer_communicator.should_use_reduce_scatter(
            forward_batch
        )

        hidden_states = self.mlp(hidden_states, forward_batch, use_reduce_scatter)

        hidden_states, residual = self.layer_communicator.postprocess_layer(
            hidden_states, residual, forward_batch
        )

        return hidden_states, residual


class Qwen2MoeModel(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        decoder_layer_type: type[nn.Module] = Qwen2MoeDecoderLayer,
        alt_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.pp_group = get_pp_group()

        self.moe_dp_size = get_moe_data_parallel_world_size()
        self.attn_cp_size = get_attn_context_model_parallel_world_size()

        if self.pp_group.is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                use_attn_tp_group=is_dp_attention_enabled(),
                quant_config=quant_config,
                prefix=add_prefix("embed_tokens", prefix),
            )
        else:
            self.embed_tokens = PPMissingLayer()

        # Use the provided decoder layer type or default to Qwen2MoeDecoderLayer
        decoder_layer_type = decoder_layer_type or Qwen2MoeDecoderLayer
        pp_start_layer, _ = get_pp_indices(
            config.num_hidden_layers,
            self.pp_group.rank_in_group,
            self.pp_group.world_size,
        )
        self.layers, self.start_layer, self.end_layer = make_layers(
            config.num_hidden_layers,
            lambda idx, prefix: decoder_layer_type(
                layer_id=idx,
                start_layer=pp_start_layer,
                config=config,
                quant_config=quant_config,
                prefix=prefix,
                alt_stream=alt_stream,
            ),
            pp_rank=self.pp_group.rank_in_group,
            pp_size=self.pp_group.world_size,
            prefix=add_prefix("layers", prefix),
        )
        if self.pp_group.is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer(return_tuple=True)

        # For EAGLE3 support
        self.layers_to_capture = []

    def set_eagle3_layers_to_capture(self, layers_to_capture: List[int]):
        self.layers_to_capture = layers_to_capture
        for layer_id in self.layers_to_capture:
            setattr(self.layers[layer_id], "_is_layer_to_capture", True)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[torch.Tensor, PPProxyTensors]:
        if self.pp_group.is_first_rank:
            if input_embeds is None:
                hidden_states = self.embed_tokens(input_ids)
            else:
                hidden_states = input_embeds
            residual = None
        else:
            assert pp_proxy_tensors is not None
            hidden_states = pp_proxy_tensors["hidden_states"]
            residual = pp_proxy_tensors["residual"]

        if (
            is_prefill_context_parallel_enabled()
            and forward_batch.forward_mode.is_context_parallel_extend()
            and forward_batch.attn_cp_metadata is not None
        ):
            if self.pp_group.is_first_rank:
                hidden_states = cp_split_and_rebuild_data(forward_batch, hidden_states)
            positions = cp_split_and_rebuild_position(forward_batch, positions)

        aux_hidden_states = []
        if forward_batch.can_run_tbo:
            hidden_states, residual = model_forward_maybe_tbo(
                layers=self.layers,
                enable_tbo=True,
                input_data_scatter_mode=ScatterMode.model_input_output(),
                positions=positions,
                forward_batch=forward_batch,
                hidden_states=hidden_states,
                residual=residual,
            )
        else:
            for i in range(self.start_layer, self.end_layer):
                ctx = (
                    nullcontext()
                    if not get_global_server_args().disable_piecewise_cuda_graph
                    else get_global_expert_distribution_recorder().with_current_layer(i)
                )
                with ctx:
                    layer = self.layers[i]
                    hidden_states, residual = layer(
                        positions,
                        hidden_states,
                        forward_batch,
                        residual,
                        captured_last_layer_outputs=(
                            aux_hidden_states
                            if getattr(layer, "_is_layer_to_capture", False)
                            else None
                        ),
                    )

        if not self.pp_group.is_last_rank:
            return PPProxyTensors(
                {
                    "hidden_states": hidden_states,
                    "residual": residual,
                }
            )
        else:
            if hidden_states.shape[0] != 0:
                if residual is None:
                    hidden_states = self.norm(hidden_states)
                else:
                    hidden_states, _ = self.norm(hidden_states, residual)

        if (
            self.pp_group.is_last_rank
            and is_prefill_context_parallel_enabled()
            and forward_batch.forward_mode.is_context_parallel_extend()
            and forward_batch.attn_cp_metadata is not None
        ):
            hidden_states = cp_all_gather_rerange_output(
                hidden_states,
                self.attn_cp_size,
                forward_batch,
                torch.cuda.current_stream(),
            )

        if len(aux_hidden_states) == 0:
            return hidden_states

        return hidden_states, aux_hidden_states


class Qwen2MoeForCausalLM(nn.Module):
    fall_back_to_pt_during_load = False

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.pp_group = get_pp_group()
        self.config = config
        self.quant_config = quant_config
        alt_stream = torch.cuda.Stream() if _is_cuda else None
        self.model = Qwen2MoeModel(
            config,
            quant_config,
            prefix=add_prefix("model", prefix),
            alt_stream=alt_stream,
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
            use_attn_tp_group=get_global_server_args().enable_dp_lm_head,
        )
        self.logits_processor = LogitsProcessor(config)
        # For EAGLE3 support
        self.capture_aux_hidden_states = False

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> torch.Tensor:
        hidden_states = self.model(
            input_ids,
            positions,
            forward_batch,
            input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states
        if self.pp_group.is_last_rank:
            return self.logits_processor(
                input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
            )
        else:
            return hidden_states

    @torch.no_grad()
    def forward_split_prefill(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        split_interval: Tuple[int, int],  # [start, end) 0-based
        input_embeds: torch.Tensor = None,
    ):
        start, end = split_interval
        # embed
        if start == 0:
            if input_embeds is None:
                forward_batch.hidden_states = self.model.embed_tokens(input_ids)
            else:
                forward_batch.hidden_states = input_embeds

        # decoder layer
        for i in range(start, end):
            with get_global_expert_distribution_recorder().with_current_layer(i):
                layer = self.model.layers[i]
                forward_batch.hidden_states, forward_batch.residual = layer(
                    positions,
                    forward_batch.hidden_states,
                    forward_batch,
                    forward_batch.residual,
                )

        if end == self.model.config.num_hidden_layers:
            # norm
            hidden_states, _ = self.model.norm(
                forward_batch.hidden_states, forward_batch.residual
            )
            forward_batch.hidden_states = hidden_states
            # logits process
            result = self.logits_processor(
                input_ids, forward_batch.hidden_states, self.lm_head, forward_batch
            )
        else:
            result = None

        return result

    @property
    def start_layer(self):
        return self.model.start_layer

    @property
    def end_layer(self):
        return self.model.end_layer

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.num_experts,
        )

        params_dict = dict(self.named_parameters())
        for name, loaded_weight in weights:
            layer_id = get_layer_id(name)
            if (
                layer_id is not None
                and hasattr(self.model, "start_layer")
                and (
                    layer_id < self.model.start_layer
                    or layer_id >= self.model.end_layer
                )
            ):
                continue
            if "rotary_emb.inv_freq" in name:
                continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                # Skip non-stacked layers and experts (experts handled below).
                if weight_name not in name:
                    continue
                # We have mlp.experts[0].gate_proj in the checkpoint.
                # Since we handle the experts below in expert_params_mapping,
                # we need to skip here BEFORE we update the name, otherwise
                # name will be updated to mlp.experts[0].gate_up_proj, which
                # will then be updated below in expert_params_mapping
                # for mlp.experts[0].gate_gate_up_proj, which breaks load.
                if "mlp.experts" in name:
                    continue
                name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if name not in params_dict:
                    continue

                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    name = name.replace(weight_name, param_name)
                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    weight_loader(
                        param,
                        loaded_weight,
                        name,
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )
                    break
                else:
                    # Skip loading extra bias for GPTQ models.
                    if name.endswith(".bias") and name not in params_dict:
                        continue
                    if name not in params_dict:
                        continue

                    if name in params_dict.keys():
                        param = params_dict[name]
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, loaded_weight)
                    else:
                        logger.warning(f"Parameter {name} not found in params_dict")

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        return ModelConfigForExpertLocation(
            num_layers=config.num_hidden_layers,
            num_logical_experts=config.num_experts,
            num_groups=None,
        )

    def set_eagle3_layers_to_capture(self, layer_ids: Optional[List[int]] = None):
        if not self.pp_group.is_last_rank:
            return

        self.capture_aux_hidden_states = True
        if layer_ids is None:
            num_layers = self.config.num_hidden_layers
            self.model.set_eagle3_layers_to_capture(
                [
                    2,
                    num_layers // 2,
                    num_layers - 3,
                ]
            )  # Specific layers for EAGLE3 support
        else:
            self.model.set_eagle3_layers_to_capture([val + 1 for val in layer_ids])


EntryClass = Qwen2MoeForCausalLM
