"""V100 FP16 MoE runner backed by TurboMind s884h kernels."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import torch
from torch.nn.parameter import Parameter

from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod

logger = logging.getLogger(__name__)

_DEFAULT_OPS_PATH = (
    Path(__file__).resolve().parents[3] / "jit_kernel" / "_sm70_turbomind_v100.so"
)
_OPS_LOAD_ATTEMPTED = False
_OPS_AVAILABLE = False
_LOGGED_CONFIGS: set[tuple[int, int, int, int]] = set()


def _load_sm70_ops() -> bool:
    global _OPS_AVAILABLE, _OPS_LOAD_ATTEMPTED
    if _OPS_LOAD_ATTEMPTED:
        return _OPS_AVAILABLE
    _OPS_LOAD_ATTEMPTED = True
    ops_path = Path(
        os.environ.get("SGLANG_SM70_TURBOMIND_OPS_PATH", _DEFAULT_OPS_PATH)
    )
    try:
        torch.ops.load_library(str(ops_path))
        ops = torch.ops.sglang_sm70_turbomind
        required = (
            hasattr(ops, "f16_prepare")
            and hasattr(ops, "f16_moe_build_ptrs")
            and hasattr(ops, "f16_moe_gemm")
            and hasattr(ops, "moe_permute_with_scratch")
            and hasattr(ops, "moe_unpermute")
            and hasattr(ops, "moe_permute_sort_workspace_size")
        )
        if not required:
            raise RuntimeError("one or more required SM70 MoE operators are absent")
    except Exception as exc:
        logger.warning("SM70 FP16 MoE operators unavailable: %s", exc)
        return False
    _OPS_AVAILABLE = True
    return _OPS_AVAILABLE


def can_use_sm70_fp16_moe(params_dtype: torch.dtype) -> bool:
    # Default on after model-level decode, long-prefill, and DFlash validation.
    if os.environ.get("SGLANG_SM70_FP16_MOE", "1") == "0":
        return False
    if params_dtype != torch.float16 or not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability()[0] != 7:
        return False
    from sglang.jit_kernel import sm70_fp16_moe_v100 as _native_moe

    if _native_moe.enabled() and _native_moe._load_ext() is not None:
        return True
    return _load_sm70_ops()


class SM70FP16MoEMethod(UnquantizedFusedMoEMethod):
    """Batched FP16 expert GEMMs specialized for V100."""

    def __init__(self):
        from sglang.jit_kernel import sm70_fp16_moe_v100 as _native_moe

        self._native_ok = _native_moe.enabled() and _native_moe._load_ext() is not None
        if not self._native_ok and not _load_sm70_ops():
            raise RuntimeError("SM70 FP16 MoE operators are unavailable")
        super().__init__(use_triton_kernels=False)

    def create_moe_runner(self, layer, moe_runner_config):
        self.moe_runner_config = moe_runner_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        num_experts, w13_n, hidden_size = layer.w13_weight.shape
        intermediate_size = w13_n // 2
        top_k = self.moe_runner_config.top_k

        from sglang.jit_kernel import sm70_fp16_moe_v100 as _native_moe

        if _native_moe.can_use_native_fp16_moe(
            num_experts, hidden_size, intermediate_size, top_k
        ):
            layer.w13_weight = Parameter(
                layer.w13_weight.data.contiguous(), requires_grad=False
            )
            layer.w2_weight = Parameter(
                layer.w2_weight.data.contiguous(), requires_grad=False
            )
            layer.sm70_native_fp16_moe = True
            self.preserves_input = True
            layer.sm70_num_experts = num_experts
            layer.sm70_hidden_size = hidden_size
            layer.sm70_intermediate_size = intermediate_size
            layer.sm70_top_k = top_k
            self._allocate_native_buffers(layer, 64)
            config = (num_experts, hidden_size, intermediate_size, top_k)
            if config not in _LOGGED_CONFIGS:
                _LOGGED_CONFIGS.add(config)
                logger.info(
                    "SM70 FP16 MoE: using native Volta direct/paired-2 decode + "
                    "hmma.884 grouped prefill (experts=%d hidden=%d intermediate=%d topk=%d)",
                    *config,
                )
            return

        if not _load_sm70_ops():
            raise RuntimeError("SM70 FP16 MoE TurboMind operators are unavailable")
        layer.sm70_native_fp16_moe = False
        # TurboMind's gated epilogue expects gate/up rows interleaved.
        gate, up = (
            layer.w13_weight[:, :intermediate_size],
            layer.w13_weight[:, intermediate_size:],
        )
        w13 = torch.stack((gate, up), dim=2).reshape(-1, hidden_size)
        layer.w13_weight = None
        del gate, up
        torch.cuda.empty_cache()
        ops = torch.ops.sglang_sm70_turbomind
        r13 = ops.f16_prepare(w13)
        del w13
        w13_k_ld = int(r13[1][0].item())
        w13_tm = r13[0].reshape(num_experts, 2 * intermediate_size, hidden_size)
        del r13
        layer.w13_tm_weight = Parameter(w13_tm, requires_grad=False)
        torch.cuda.empty_cache()

        w2 = layer.w2_weight.reshape(-1, intermediate_size)
        layer.w2_weight = None
        torch.cuda.empty_cache()
        r2 = ops.f16_prepare(w2)
        del w2
        w2_k_ld = int(r2[1][0].item())
        w2_tm = r2[0].reshape(num_experts, hidden_size, intermediate_size)
        del r2
        layer.w2_tm_weight = Parameter(w2_tm, requires_grad=False)
        torch.cuda.empty_cache()

        layer.w13_weight_ptrs = Parameter(
            ops.f16_moe_build_ptrs(
                layer.w13_tm_weight, w13_k_ld, num_experts
            )[0],
            requires_grad=False,
        )
        layer.w2_weight_ptrs = Parameter(
            ops.f16_moe_build_ptrs(
                layer.w2_tm_weight, w2_k_ld, num_experts
            )[0],
            requires_grad=False,
        )

        layer.sm70_num_experts = num_experts
        layer.sm70_hidden_size = hidden_size
        layer.sm70_intermediate_size = intermediate_size
        layer.sm70_top_k = self.moe_runner_config.top_k
        layer.sm70_w13_k_ld = w13_k_ld
        layer.sm70_w2_k_ld = w2_k_ld
        self._allocate_buffers(layer, 32)
        config = (num_experts, hidden_size, intermediate_size, layer.sm70_top_k)
        if config not in _LOGGED_CONFIGS:
            _LOGGED_CONFIGS.add(config)
            logger.info(
                "SM70 FP16 MoE: using TurboMind batched GEMM "
                "(experts=%d hidden=%d intermediate=%d topk=%d)",
                *config,
            )

    @staticmethod
    def _allocate_native_buffers(layer: torch.nn.Module, max_m: int) -> None:
        h, i, k = (
            layer.sm70_hidden_size,
            layer.sm70_intermediate_size,
            layer.sm70_top_k,
        )
        slots = max_m * k
        device = layer.w13_weight.device
        layer.sm70_native_scratch = {
            "max_m": max_m,
            "activated": torch.empty((slots, i), dtype=torch.float16, device=device),
            "output": torch.empty((max_m, h), dtype=torch.float16, device=device),
            "pairs": torch.empty((slots, 3), dtype=torch.int32, device=device),
            "pair_count": torch.empty((1,), dtype=torch.int32, device=device),
            "down_out": torch.empty((slots, h), dtype=torch.float16, device=device),
        }

    @staticmethod
    def _allocate_buffers(layer: torch.nn.Module, max_tokens: int) -> None:
        e, h, i, k = (
            layer.sm70_num_experts,
            layer.sm70_hidden_size,
            layer.sm70_intermediate_size,
            layer.sm70_top_k,
        )
        slots = max_tokens * k
        device = layer.w13_tm_weight.device
        layer.sm70_max_tokens = max_tokens
        layer.sm70_output = torch.empty(
            max_tokens, h, dtype=torch.float16, device=device
        )
        layer.sm70_permuted = torch.empty(
            slots, h, dtype=torch.float16, device=device
        )
        layer.sm70_gate_up = torch.empty(
            slots, i, dtype=torch.float16, device=device
        )
        layer.sm70_sorted_output = torch.empty(
            slots, h, dtype=torch.float16, device=device
        )
        layer.sm70_offsets64 = torch.empty(e + 1, dtype=torch.int64, device=device)
        layer.sm70_offsets32 = torch.empty(e + 1, dtype=torch.int32, device=device)
        layer.sm70_inverse = torch.empty(
            max_tokens, k, dtype=torch.int32, device=device
        )
        layer.sm70_ids32 = torch.empty(max_tokens, k, dtype=torch.int32, device=device)
        layer.sm70_token_expert = torch.arange(
            slots, dtype=torch.int32, device=device
        ).view(max_tokens, k)
        layer.sm70_permuted_idx = torch.empty(slots, dtype=torch.int32, device=device)
        workspace_size = (
            torch.ops.sglang_sm70_turbomind.moe_permute_sort_workspace_size(
                slots, e
            )
        )
        layer.sm70_sort_workspace = torch.empty(
            workspace_size, dtype=torch.int8, device=device
        )
        layer.sm70_permuted_experts = torch.empty(
            max_tokens, k, dtype=torch.int32, device=device
        )
        layer.sm70_sorted_rows = torch.empty(
            max_tokens, k, dtype=torch.int32, device=device
        )
        layer.sm70_ids_for_sort = torch.empty(
            max_tokens, k, dtype=torch.int32, device=device
        )

    def apply(self, layer, dispatch_output):
        x = dispatch_output.hidden_states
        topk = dispatch_output.topk_output
        if getattr(layer, "sm70_native_fp16_moe", False):
            from sglang.jit_kernel import sm70_fp16_moe_v100 as _native_moe

            is_ep = getattr(layer, "moe_ep_size", 1) > 1 or (
                self.moe_runner_config.num_experts != layer.sm70_num_experts
            )
            out = _native_moe.run_fp16_moe(
                x,
                layer.w13_weight,
                layer.w2_weight,
                topk.topk_ids,
                topk.topk_weights,
                is_ep=is_ep,
                scratch=getattr(layer, "sm70_native_scratch", None),
            )
            return StandardCombineInput(hidden_states=out)

        tokens = x.shape[0]
        k = layer.sm70_top_k
        slots = tokens * k
        if tokens <= layer.sm70_max_tokens:
            output = layer.sm70_output[:tokens]
            permuted = layer.sm70_permuted[:slots]
            gate_up = layer.sm70_gate_up[:slots]
            sorted_output = layer.sm70_sorted_output[:slots]
            offsets64 = layer.sm70_offsets64
            offsets32 = layer.sm70_offsets32
            inverse = layer.sm70_inverse[:tokens]
            ids32 = layer.sm70_ids32[:tokens]
            token_expert = layer.sm70_token_expert[:tokens]
            permuted_idx = layer.sm70_permuted_idx[:slots]
            sort_workspace = layer.sm70_sort_workspace
            permuted_experts = layer.sm70_permuted_experts[:tokens]
            sorted_rows = layer.sm70_sorted_rows[:tokens]
            ids_for_sort = layer.sm70_ids_for_sort[:tokens]
        else:
            # Prefill workspaces must be transient. Retaining one large buffer
            # set per MoE layer exhausts VRAM before the first request.
            device = x.device
            h, i, e = (
                layer.sm70_hidden_size,
                layer.sm70_intermediate_size,
                layer.sm70_num_experts,
            )
            output = torch.empty(tokens, h, dtype=torch.float16, device=device)
            permuted = torch.empty(slots, h, dtype=torch.float16, device=device)
            gate_up = torch.empty(slots, i, dtype=torch.float16, device=device)
            sorted_output = torch.empty(slots, h, dtype=torch.float16, device=device)
            offsets64 = torch.empty(e + 1, dtype=torch.int64, device=device)
            offsets32 = torch.empty(e + 1, dtype=torch.int32, device=device)
            inverse = torch.empty(tokens, k, dtype=torch.int32, device=device)
            ids32 = torch.empty(tokens, k, dtype=torch.int32, device=device)
            token_expert = torch.arange(
                slots, dtype=torch.int32, device=device
            ).view(tokens, k)
            permuted_idx = torch.empty(slots, dtype=torch.int32, device=device)
            workspace_size = (
                torch.ops.sglang_sm70_turbomind.moe_permute_sort_workspace_size(
                    slots, e
                )
            )
            sort_workspace = torch.empty(
                workspace_size, dtype=torch.int8, device=device
            )
            permuted_experts = torch.empty(
                tokens, k, dtype=torch.int32, device=device
            )
            sorted_rows = torch.empty(tokens, k, dtype=torch.int32, device=device)
            ids_for_sort = torch.empty(tokens, k, dtype=torch.int32, device=device)
        output.zero_()
        if slots == 0:
            return StandardCombineInput(hidden_states=output)

        topk_weights = topk.topk_weights
        if getattr(layer, "moe_ep_size", 1) > 1 or (
            self.moe_runner_config.num_experts != layer.sm70_num_experts
        ):
            local_mask = topk.topk_ids >= 0
            ids32.copy_(torch.where(local_mask, topk.topk_ids, 0))
            topk_weights = torch.where(local_mask, topk_weights, 0.0)
        else:
            ids32.copy_(topk.topk_ids)
        ops = torch.ops.sglang_sm70_turbomind
        ops.moe_permute_with_scratch(
            x,
            ids32,
            token_expert,
            None,
            layer.sm70_num_experts,
            layer.sm70_num_experts,
            k,
            permuted,
            offsets64,
            inverse,
            permuted_idx,
            sort_workspace,
            permuted_experts,
            sorted_rows,
            ids_for_sort,
        )
        offsets32.copy_(offsets64)

        ops.f16_moe_gemm(
            gate_up,
            permuted,
            offsets32,
            layer.w13_weight_ptrs,
            layer.sm70_num_experts,
            layer.sm70_hidden_size,
            2 * layer.sm70_intermediate_size,
            True,
        )
        ops.f16_moe_gemm(
            sorted_output,
            gate_up,
            offsets32,
            layer.w2_weight_ptrs,
            layer.sm70_num_experts,
            layer.sm70_intermediate_size,
            layer.sm70_hidden_size,
            False,
        )
        from sglang.jit_kernel import sm70_nv2_p2p as _nv2

        rs_active, rs_shared = _nv2.pop_pending_moe_rs()
        if rs_active and _nv2.can_moe_sum_add_rs(
            tokens, layer.sm70_hidden_size, sorted_output.dtype, x.device
        ):
            out_local = _nv2.moe_unpermute_add_reduce_scatter_f16(
                sorted_output, topk_weights, inverse, rs_shared
            )
            return StandardCombineInput(hidden_states=out_local)

        ops.moe_unpermute(
            sorted_output,
            topk_weights,
            inverse,
            offsets64,
            k,
            output,
        )
        return StandardCombineInput(hidden_states=output)
