from typing import Optional, Tuple, Union

import torch

from sglang.srt.layers.attention.fla.fused_gdn_gating import fused_gdn_gating
from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.layers.attention.linear.utils import (
    LinearAttnKernelBackend,
    get_linear_attn_decode_backend,
    get_linear_attn_prefill_backend,
)
from sglang.srt.layers.attention.mamba.causal_conv1d_triton import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.utils import is_cpu, is_cuda, is_npu
from sglang.srt.utils.common import rank0_log

if not is_cpu():
    from sglang.srt.layers.attention.fla.chunk_delta_h import (
        CHUNK_SIZE as FLA_CHUNK_SIZE,
    )

if is_cuda():
    from sglang.srt.layers.attention.mamba.causal_conv1d import (
        causal_conv1d_fn as causal_conv1d_fn_cuda,
    )

    causal_conv1d_fn = causal_conv1d_fn_cuda
elif is_npu():
    from sgl_kernel_npu.fla.fused_gdn_gating import fused_gdn_gating_npu
    from sgl_kernel_npu.mamba.causal_conv1d import (
        causal_conv1d_fn_npu,
        causal_conv1d_update_npu,
    )

    fused_gdn_gating = fused_gdn_gating_npu
    causal_conv1d_fn = causal_conv1d_fn_npu
    causal_conv1d_update = causal_conv1d_update_npu
elif is_cpu():
    from sgl_kernel.mamba import causal_conv1d_fn_cpu, causal_conv1d_update_cpu

    causal_conv1d_fn = causal_conv1d_fn_cpu
    causal_conv1d_update = causal_conv1d_update_cpu
    fused_gdn_gating = torch.ops.sgl_kernel.fused_gdn_gating_cpu


class GDNKernelDispatcher:
    """Dispatches GDN kernel calls to the appropriate backend per mode."""

    def __init__(
        self,
        decode_backend: LinearAttnKernelBackend,
        prefill_backend: LinearAttnKernelBackend,
    ):
        triton_kernel = TritonGDNKernel()

        cutedsl_kernel = None
        tilelang_kernel = None
        if decode_backend.is_triton():
            self.decode_kernel = triton_kernel
        elif decode_backend.is_tilelang():
            if not is_cuda():
                raise ValueError("GDN TileLang backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.gdn_tilelang import (
                TileLangGDNKernel,
            )

            tilelang_kernel = TileLangGDNKernel()
            self.decode_kernel = tilelang_kernel
        elif decode_backend.is_cutedsl():
            if not is_cuda():
                raise ValueError("GDN CuTe DSL backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.gdn_cutedsl import (
                CuteDSLGDNKernel,
            )

            cutedsl_kernel = CuteDSLGDNKernel()
            self.decode_kernel = cutedsl_kernel
        elif decode_backend.is_flashinfer():
            if not is_cuda():
                raise ValueError("FlashInfer GDN backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
                FlashInferGDNKernel,
            )

            flashinfer_kernel = FlashInferGDNKernel()
            self.decode_kernel = flashinfer_kernel
        else:
            raise ValueError(f"Unsupported GDN decode backend: {decode_backend}")

        if prefill_backend.is_triton():
            self.extend_kernel = triton_kernel
        elif prefill_backend.is_tilelang():
            if not is_cuda():
                raise ValueError("GDN TileLang backend requires CUDA")
            if tilelang_kernel is None:
                from sglang.srt.layers.attention.linear.kernels.gdn_tilelang import (
                    TileLangGDNKernel,
                )

                tilelang_kernel = TileLangGDNKernel()
            self.extend_kernel = tilelang_kernel
        elif prefill_backend.is_cutedsl():
            if not is_cuda():
                raise ValueError("GDN CuTe DSL backend requires CUDA")
            # Reuse the CuteDSL kernel if already created for decode
            if cutedsl_kernel is None:
                from sglang.srt.layers.attention.linear.kernels.gdn_cutedsl import (
                    CuteDSLGDNKernel,
                )

                cutedsl_kernel = CuteDSLGDNKernel()
            # The CuteDSL prefill kernel only exists on SM100+ (Blackwell).
            # On SM90 (Hopper) fall back to Triton so users can pick
            # `cutedsl` uniformly across hardware.
            if cutedsl_kernel.supports_prefill:
                self.extend_kernel = cutedsl_kernel
            else:
                rank0_log(
                    "CuTe DSL GDN prefill is not supported on this GPU "
                    "(requires SM100+). Falling back to Triton for prefill."
                )
                self.extend_kernel = triton_kernel
        elif prefill_backend.is_flashinfer():
            if not is_cuda():
                raise ValueError("FlashInfer GDN backend requires CUDA")
            # Reuse the FlashInfer kernel if already created for decode
            if decode_backend.is_flashinfer():
                self.extend_kernel = flashinfer_kernel
            else:
                from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
                    FlashInferGDNKernel,
                )

                flashinfer_kernel = FlashInferGDNKernel()
                self.extend_kernel = flashinfer_kernel
        else:
            raise ValueError(f"Unsupported GDN prefill backend: {prefill_backend}")

        # Verify kernel: use FlashInfer only when the selected FlashInfer kernel
        # supports MTP verify. On SM100+ FlashInfer GDN decode is supported, but
        # its MTP verify path is not, so keep Triton as the verify fallback.
        if (
            decode_backend.is_flashinfer() or prefill_backend.is_flashinfer()
        ) and flashinfer_kernel.supports_target_verify:
            self.verify_kernel = flashinfer_kernel
        else:
            self.verify_kernel = triton_kernel

        self.supports_packed_decode = getattr(
            self.decode_kernel, "supports_packed_decode", False
        )
        self.supports_packed_extend = getattr(
            self.extend_kernel, "supports_packed_extend", False
        )

        rank0_log(
            f"GDN kernel dispatcher: decode={self.decode_kernel.__class__.__name__}, "
            f"extend={self.extend_kernel.__class__.__name__}, "
            f"verify={self.verify_kernel.__class__.__name__} "
            f"packed_decode={self.supports_packed_decode} "
            f"packed_extend={self.supports_packed_extend}"
        )

    def packed_decode(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        num_v_heads: int,
        head_v_dim: int,
        **kwargs,
    ) -> Optional[torch.Tensor]:
        """Attempt packed decode. Returns output tensor or None if
        the decode kernel does not support packed decode."""
        if not self.supports_packed_decode:
            return None
        return self.decode_kernel.packed_decode(
            mixed_qkv,
            a,
            b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            num_v_heads=num_v_heads,
            head_v_dim=head_v_dim,
            **kwargs,
        )

    def packed_extend(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> Optional[tuple]:
        """Run a direct packed prefill when the selected kernel supports it."""
        if not self.supports_packed_extend:
            return None
        return self.extend_kernel.packed_extend(
            mixed_qkv,
            a,
            b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            **kwargs,
        )

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        return self.decode_kernel.decode(
            q,
            k,
            v,
            a,
            b,
            A_log=A_log,
            dt_bias=dt_bias,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            **kwargs,
        )

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> tuple:
        return self.extend_kernel.extend(
            q,
            k,
            v,
            g,
            beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            **kwargs,
        )

    def target_verify(
        self,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        return self.verify_kernel.target_verify(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            **kwargs,
        )


class GDNAttnBackend(MambaAttnBackendBase):
    """Attention backend for GDN (Gated Delta Network) linear attention."""

    def __init__(self, model_runner: ModelRunner):
        super().__init__(model_runner)
        self.conv_states_shape = (
            model_runner.req_to_token_pool.mamba_pool.mamba_cache.conv[0].shape
        )
        if not is_cpu() and not is_npu():
            assert (
                self.conv_states_shape[-1] < FLA_CHUNK_SIZE
            ), f"{self.conv_states_shape[-1]=} should be less than {FLA_CHUNK_SIZE}"

        decode_backend = get_linear_attn_decode_backend()
        prefill_backend = get_linear_attn_prefill_backend()
        self.kernel_dispatcher = GDNKernelDispatcher(decode_backend, prefill_backend)
        self.verify_intermediate_state_indices = torch.arange(
            self.req_to_token_pool.size, dtype=torch.int32, device=model_runner.device
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        super().init_forward_metadata(forward_batch)
        if self.forward_metadata.has_mamba_track_mask:
            self.forward_metadata.mamba_track_mask_indices = (
                forward_batch.mamba_track_mask.nonzero(as_tuple=True)[0]
            )
            self.forward_metadata.conv_states_mask_indices = (
                forward_batch.mamba_track_indices[
                    self.forward_metadata.mamba_track_mask_indices
                ]
            )

    def forward_decode(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        layer_cache = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]
        ssm_states = layer_cache.temporal
        query_start_loc = self.forward_metadata.query_start_loc
        cache_indices = self.forward_metadata.mamba_cache_indices

        assert isinstance(mixed_qkv, torch.Tensor)
        mixed_qkv = causal_conv1d_update(
            mixed_qkv,
            conv_states,
            layer.conv_weights,
            layer.bias,
            layer.activation,
            conv_state_indices=cache_indices,
        )

        if getattr(layer, "num_householder", 1) > 1:
            from sglang.jit_kernel.sm70_nemochonk_ops import gdp_decode_3hh

            core_attn_out = gdp_decode_3hh(
                mixed_qkv=mixed_qkv,
                decay=a,
                beta=b,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                scale=layer.head_k_dim**-0.5,
                lower_bound=getattr(layer, "decay_lower_bound", None),
            )
            self._track_mamba_state_decode(
                forward_batch, conv_states, ssm_states, cache_indices
            )
            return core_attn_out

        # Skip split + reshape + separate gating kernel by consuming
        # the packed mixed_qkv directly in a single fused Triton kernel.
        if self.kernel_dispatcher.supports_packed_decode:
            core_attn_out = self.kernel_dispatcher.packed_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                scale=layer.head_k_dim**-0.5,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                num_v_heads=layer.num_v_heads,
                head_v_dim=layer.head_v_dim,
            )
            self._track_mamba_state_decode(
                forward_batch, conv_states, ssm_states, cache_indices
            )
            return core_attn_out

        query, key, value = torch.split(
            mixed_qkv,
            [layer.q_dim, layer.k_dim, layer.v_dim],
            dim=-1,
        )
        # Reshape from [bs, h*d] to [1, bs, h, d]
        bs = forward_batch.batch_size
        query = query.view(1, bs, layer.num_q_heads, layer.head_q_dim)
        key = key.view(1, bs, layer.num_k_heads, layer.head_k_dim)
        value = value.view(1, bs, layer.num_v_heads, layer.head_v_dim)

        core_attn_out = self.kernel_dispatcher.decode(
            q=query,
            k=key,
            v=value,
            a=a,
            b=b,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
        )

        self._track_mamba_state_decode(
            forward_batch, conv_states, ssm_states, cache_indices
        )

        return core_attn_out

    def forward_extend(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        assert isinstance(mixed_qkv, torch.Tensor)
        seq_len = mixed_qkv.shape[0]

        is_target_verify = forward_batch.forward_mode.is_target_verify()
        forward_metadata = self.forward_metadata

        query_start_loc = forward_metadata.query_start_loc
        cache_indices = forward_metadata.mamba_cache_indices
        retrieve_next_token = forward_metadata.retrieve_next_token
        retrieve_next_sibling = forward_metadata.retrieve_next_sibling
        retrieve_parent_token = forward_metadata.retrieve_parent_token

        mamba_cache_params = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        conv_states = mamba_cache_params.conv[0]
        ssm_states = mamba_cache_params.temporal
        if is_target_verify:
            assert isinstance(mamba_cache_params, MambaPool.SpeculativeState)
            intermediate_state_cache = mamba_cache_params.intermediate_ssm
            intermediate_conv_window_cache = (
                mamba_cache_params.intermediate_conv_window[0]
            )
            intermediate_state_indices = self.verify_intermediate_state_indices
        else:
            has_initial_states = forward_batch.extend_prefix_lens > 0

        if is_target_verify:
            batch_size = seq_len // forward_batch.spec_info.draft_token_num
            draft_token_num = forward_batch.spec_info.draft_token_num
            if draft_token_num == 1 and getattr(layer, "num_householder", 1) > 1:
                mixed_qkv = causal_conv1d_update(
                    mixed_qkv,
                    conv_states,
                    layer.conv_weights,
                    layer.bias,
                    layer.activation,
                    conv_state_indices=cache_indices[:batch_size],
                )
                from sglang.jit_kernel.sm70_nemochonk_ops import gdp_decode_3hh

                core_attn_out = gdp_decode_3hh(
                    mixed_qkv=mixed_qkv,
                    decay=a,
                    beta=b,
                    A_log=layer.A_log,
                    dt_bias=layer.dt_bias,
                    ssm_states=ssm_states,
                    cache_indices=cache_indices[:batch_size],
                    scale=layer.head_k_dim**-0.5,
                    lower_bound=getattr(layer, "decay_lower_bound", None),
                )
                self._track_mamba_state_decode(
                    forward_batch, conv_states, ssm_states, cache_indices[:batch_size]
                )
                return core_attn_out
            if (
                retrieve_parent_token is None
                and retrieve_next_token is None
                and retrieve_next_sibling is None
                and layer.num_q_heads == layer.num_k_heads
                and layer.head_q_dim == 128
                and layer.head_k_dim == 128
                and layer.head_v_dim == 128
            ):
                from sglang.jit_kernel import sm70_gdn_decode as _sm70_gdn

                _norm_req = _sm70_gdn.get_pending_verify_norm()
                if _norm_req is not None:
                    _z_n, _nw_n, _eps_n, _sig_n = _norm_req
                    if _sm70_gdn.can_verify_conv_norm_g1(
                        mixed_qkv,
                        conv_states,
                        layer.conv_weights,
                        layer.bias,
                        intermediate_conv_window_cache,
                        layer.activation,
                        a,
                        b,
                        layer.A_log,
                        layer.dt_bias,
                        ssm_states,
                        cache_indices,
                        intermediate_state_cache,
                        intermediate_state_indices,
                        _z_n,
                        _nw_n,
                        layer.num_k_heads,
                        layer.num_v_heads,
                        batch_size,
                        draft_token_num,
                    ):
                        core_attn_out = _sm70_gdn.verify_conv_norm_g1(
                            mixed_qkv,
                            conv_states,
                            layer.conv_weights,
                            layer.bias,
                            intermediate_conv_window_cache,
                            layer.activation,
                            a,
                            b,
                            layer.A_log,
                            layer.dt_bias,
                            ssm_states,
                            cache_indices,
                            intermediate_state_cache,
                            intermediate_state_indices,
                            _z_n,
                            _nw_n,
                            scale=layer.head_k_dim**-0.5,
                            softplus_beta=1.0,
                            softplus_threshold=20.0,
                            norm_eps=_eps_n,
                            H=layer.num_k_heads,
                            HV=layer.num_v_heads,
                            N=batch_size,
                            T_step=draft_token_num,
                            use_sigmoid=_sig_n,
                        )
                        _sm70_gdn.mark_pending_verify_norm_done()
                        return core_attn_out
                if _sm70_gdn.can_verify_conv_mw(
                    mixed_qkv,
                    conv_states,
                    layer.conv_weights,
                    layer.bias,
                    intermediate_conv_window_cache,
                    layer.activation,
                    a,
                    b,
                    layer.A_log,
                    layer.dt_bias,
                    ssm_states,
                    cache_indices,
                    intermediate_state_cache,
                    intermediate_state_indices,
                    layer.num_k_heads,
                    layer.num_v_heads,
                    batch_size,
                    draft_token_num,
                ):
                    return _sm70_gdn.verify_conv_mw(
                        mixed_qkv,
                        conv_states,
                        layer.conv_weights,
                        layer.bias,
                        intermediate_conv_window_cache,
                        layer.activation,
                        a,
                        b,
                        layer.A_log,
                        layer.dt_bias,
                        ssm_states,
                        cache_indices,
                        intermediate_state_cache,
                        intermediate_state_indices,
                        scale=layer.head_k_dim**-0.5,
                        softplus_beta=1.0,
                        softplus_threshold=20.0,
                        H=layer.num_k_heads,
                        HV=layer.num_v_heads,
                        N=batch_size,
                        T_step=draft_token_num,
                    )
            mixed_qkv_reshaped = mixed_qkv.view(
                batch_size, draft_token_num, -1
            ).transpose(1, 2)
            mixed_qkv_processed = causal_conv1d_update(
                mixed_qkv_reshaped,
                conv_states,
                layer.conv_weights,
                layer.bias,
                layer.activation,
                conv_state_indices=cache_indices[:batch_size],
                intermediate_conv_window=intermediate_conv_window_cache,
                intermediate_state_indices=intermediate_state_indices[:batch_size],
                retrieve_next_token=retrieve_next_token,
                retrieve_next_sibling=retrieve_next_sibling,
                retrieve_parent_token=retrieve_parent_token,
            )
            mixed_qkv = mixed_qkv_processed.transpose(1, 2).view(seq_len, -1)
            if (
                retrieve_parent_token is None
                and layer.num_q_heads == layer.num_k_heads
                and layer.head_q_dim == 128
                and layer.head_k_dim == 128
                and layer.head_v_dim == 128
            ):
                from sglang.jit_kernel import sm70_gdn_decode as _sm70_gdn

                _norm_req = _sm70_gdn.get_pending_verify_norm()
                if _norm_req is not None:
                    _z_n, _nw_n, _eps_n, _sig_n = _norm_req
                    if _sm70_gdn.can_verify_norm_g1(
                        mixed_qkv,
                        a,
                        b,
                        layer.A_log,
                        layer.dt_bias,
                        ssm_states,
                        cache_indices,
                        intermediate_state_cache,
                        intermediate_state_indices,
                        _z_n,
                        _nw_n,
                        layer.num_k_heads,
                        layer.num_v_heads,
                        batch_size,
                        draft_token_num,
                    ):
                        core_attn_out = _sm70_gdn.verify_norm_g1(
                            mixed_qkv,
                            a,
                            b,
                            layer.A_log,
                            layer.dt_bias,
                            ssm_states,
                            cache_indices,
                            intermediate_state_cache,
                            intermediate_state_indices,
                            _z_n,
                            _nw_n,
                            scale=layer.head_k_dim**-0.5,
                            softplus_beta=1.0,
                            softplus_threshold=20.0,
                            norm_eps=_eps_n,
                            H=layer.num_k_heads,
                            HV=layer.num_v_heads,
                            N=batch_size,
                            T_step=draft_token_num,
                            use_sigmoid=_sig_n,
                        )
                        _sm70_gdn.mark_pending_verify_norm_done()
                        return core_attn_out
        else:
            if forward_metadata.has_mamba_track_mask:
                mixed_qkv_to_track = mixed_qkv.transpose(0, 1)[
                    :, forward_metadata.track_conv_indices
                ].transpose(0, 1)
                conv_states[forward_metadata.conv_states_mask_indices] = (
                    mixed_qkv_to_track
                )

            from sglang.jit_kernel import sm70_gdn_decode as _sm70_gdn

            if _sm70_gdn.can_causal_conv1d_fwd(
                mixed_qkv,
                layer.conv_weights,
                layer.bias,
                conv_states,
                layer.activation,
                forward_batch.extend_seq_lens_cpu,
            ):
                mixed_qkv = _sm70_gdn.causal_conv1d_fwd(
                    mixed_qkv,
                    layer.conv_weights,
                    layer.bias,
                    conv_states,
                    query_start_loc,
                    forward_batch.extend_seq_lens_cpu,
                    cache_indices=cache_indices,
                    has_initial_state=has_initial_states,
                    activation=layer.activation,
                )[:seq_len]
            else:
                mixed_qkv = causal_conv1d_fn(
                    mixed_qkv.transpose(0, 1),
                    layer.conv_weights,
                    layer.bias,
                    activation=layer.activation,
                    conv_states=conv_states,
                    has_initial_state=has_initial_states,
                    cache_indices=cache_indices,
                    query_start_loc=query_start_loc,
                    seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
                ).transpose(0, 1)[:seq_len]

        if getattr(layer, "num_householder", 1) > 1:
            hh = int(layer.num_householder)
            if is_target_verify:
                from sglang.jit_kernel.sm70_nemochonk_ops import gdp_verify_3hh

                core_attn_out = gdp_verify_3hh(
                    mixed_qkv=mixed_qkv,
                    decay=a,
                    beta=b,
                    A_log=layer.A_log,
                    dt_bias=layer.dt_bias,
                    ssm_states=ssm_states,
                    inter_ssm=intermediate_state_cache,
                    cache_indices=cache_indices[:batch_size],
                    inter_indices=intermediate_state_indices[:batch_size] if intermediate_state_indices is not None else None,
                    k_steps=draft_token_num,
                    scale=layer.head_k_dim**-0.5,
                    lower_bound=getattr(layer, "decay_lower_bound", None),
                    disable_state_update=True,
                )
                return core_attn_out

            # Prefill: expand each token into `hh` consecutive GDN steps:
            #   only step 0 applies decay `g`, steps 1..hh-1 have g=0;
            #   only step hh-1 reads out with `q`.
            import torch.nn.functional as _F

            T = mixed_qkv.shape[0]
            lb = getattr(layer, "decay_lower_bound", None)
            _use_sm70_gdp_hmma = (
                hh == 3
                and layer.head_k_dim == 128
                and layer.head_q_dim == 128
                and layer.head_v_dim == 64
                and layer.num_q_heads == layer.num_k_heads
                and layer.num_k_heads == layer.num_v_heads
                and mixed_qkv.is_cuda
                and mixed_qkv.dtype == torch.float16
                and not is_npu()
                and not is_cpu()
                and torch.cuda.get_device_capability(mixed_qkv.device) == (7, 0)
            )
            if _use_sm70_gdp_hmma:
                from sglang.jit_kernel.sm70_nemochonk_ops import (
                    sm70_chunk_delta_h_k128_v64,
                    sm70_chunk_fwd_o_hh3_k128_v64,
                    sm70_chunk_kkt_solve_k128,
                    sm70_gdp_prep_3hh_k128_v64,
                    sm70_recompute_w_u_k128_v64,
                )

                # Cache cu_exp / ci / co ONCE per forward_metadata directly from CPU lengths
                # (eliminates 32x torch.nonzero GPU-CPU stream syncs per prefill chunk!)
                _cached = getattr(forward_metadata, "_sm70_gdp3hh_meta", None)
                if _cached is None:
                    ext_lens_cpu = forward_batch.extend_seq_lens_cpu
                    if ext_lens_cpu is not None:
                        cu_list = [0]
                        ci_list = []
                        co_list = [0]
                        for sid, L_raw in enumerate(ext_lens_cpu):
                            L_exp = int(L_raw) * 3
                            cu_list.append(cu_list[-1] + L_exp)
                            n_ch = (L_exp + FLA_CHUNK_SIZE - 1) // FLA_CHUNK_SIZE if L_exp > 0 else 0
                            for c_id in range(n_ch):
                                ci_list.append((sid, c_id))
                            co_list.append(co_list[-1] + n_ch)
                        dev = mixed_qkv.device
                        cu_exp = torch.tensor(cu_list, dtype=torch.int64, device=dev)
                        ci = (
                            torch.tensor(ci_list, dtype=torch.int64, device=dev)
                            if ci_list
                            else torch.empty((0, 2), dtype=torch.int64, device=dev)
                        )
                        co = torch.tensor(co_list, dtype=torch.int64, device=dev)
                        nt_total = len(ci_list)
                    else:
                        from sglang.srt.layers.attention.fla.index import (
                            prepare_chunk_indices,
                            prepare_chunk_offsets,
                        )

                        cu_exp = (query_start_loc * 3).to(torch.int64)
                        ci = prepare_chunk_indices(cu_exp, FLA_CHUNK_SIZE)
                        co = prepare_chunk_offsets(cu_exp, FLA_CHUNK_SIZE)
                        nt_total = int(ci.shape[0])
                    _cached = (cu_exp, ci, co, nt_total)
                    forward_metadata._sm70_gdp3hh_meta = _cached
                cu_exp, ci, co, nt_total = _cached

                q_norm, ek_norm, ev, eg_cs, eb = sm70_gdp_prep_3hh_k128_v64(
                    mixed_qkv,
                    a,
                    b,
                    layer.A_log.float(),
                    layer.dt_bias.float(),
                    cu_exp,
                    ci,
                    layer.num_v_heads,
                    lower_bound=float(lb) if lb is not None else None,
                )
                A_inv = sm70_chunk_kkt_solve_k128(ek_norm, eg_cs, eb, cu_exp, ci)
                w_wy, u_wy = sm70_recompute_w_u_k128_v64(
                    ek_norm, ev, eb, eg_cs, A_inv, cu_exp, ci
                )
                h_exp, v_new = sm70_chunk_delta_h_k128_v64(
                    ek_norm,
                    w_wy,
                    u_wy,
                    eg_cs,
                    ssm_states,
                    cache_indices,
                    cu_exp,
                    co,
                    nt_total,
                )
                core_attn_out = sm70_chunk_fwd_o_hh3_k128_v64(
                    q_norm,
                    ek_norm,
                    v_new,
                    h_exp,
                    eg_cs,
                    cu_exp,
                    ci,
                    layer.head_k_dim**-0.5,
                )
                last_recurrent_state = None
            else:
                q_raw, k_raw, v_raw = torch.split(
                    mixed_qkv, [layer.q_dim, layer.k_dim, layer.v_dim], dim=-1
                )
                q = q_raw.view(T, layer.num_q_heads, layer.head_q_dim)
                k = k_raw.view(T, layer.num_k_heads, hh, layer.head_k_dim)
                v = v_raw.view(T, layer.num_v_heads, hh, layer.head_v_dim)
                g = -layer.A_log.float().exp().unsqueeze(0) * _F.softplus(
                    a.float() + layer.dt_bias.float().unsqueeze(0)
                )
                if lb is not None:
                    g = g.clamp_min(float(lb))
                beta = b.float().view(T, layer.num_v_heads, hh).sigmoid()

                eg = g.new_zeros(T, hh, layer.num_v_heads)
                eg[:, 0] = g
                ek = k.transpose(1, 2).contiguous().flatten(0, 1).unsqueeze(0)
                ev = v.transpose(1, 2).contiguous().flatten(0, 1).unsqueeze(0)
                eg = eg.flatten(0, 1).unsqueeze(0)
                eb = beta.transpose(1, 2).contiguous().flatten(0, 1).unsqueeze(0)
                eq = q.new_zeros(T, hh, layer.num_q_heads, layer.head_q_dim)
                eq[:, -1] = q
                eq = eq.flatten(0, 1).unsqueeze(0)
                core_exp, last_recurrent_state, h_exp = self.kernel_dispatcher.extend(
                    q=eq,
                    k=ek,
                    v=ev,
                    g=eg,
                    beta=eb,
                    ssm_states=ssm_states,
                    cache_indices=cache_indices,
                    query_start_loc=query_start_loc * hh,
                )
                core_attn_out = core_exp[0].unflatten(0, (T, hh))[:, -1].contiguous()
            if (is_npu() or is_cpu()) and last_recurrent_state is not None:
                ssm_states[cache_indices] = last_recurrent_state.to(
                    ssm_states.dtype, copy=False
                )
            if h_exp is not None and forward_metadata.has_mamba_track_mask:
                # Map expanded chunk boundaries (stride hh per 64-token chunk)
                # back to token-level 64-token chunk boundaries for MambaRadixCache.
                h_flat = h_exp.squeeze(0)
                ext_lens = forward_batch.extend_seq_lens_cpu
                if ext_lens is not None:
                    pick = []
                    exp_off = 0
                    for L in ext_lens:
                        L_int = int(L)
                        n_tok_chunks = (L_int - 1) // FLA_CHUNK_SIZE + 1
                        n_exp_chunks = (L_int * hh - 1) // FLA_CHUNK_SIZE + 1
                        for c in range(n_tok_chunks):
                            pick.append(exp_off + c * hh)
                        exp_off += n_exp_chunks
                    pick_t = torch.tensor(pick, dtype=torch.long, device=h_flat.device)
                    h_tok = h_flat.index_select(0, pick_t).unsqueeze(0)
                    self._track_mamba_state_extend(
                        forward_batch, h_tok, ssm_states, forward_metadata
                    )
            return core_attn_out

        # The TileLang SM70 prefill kernel consumes the convolution output and
        # gates directly. State-tracking prefills still use the chunked path
        # below because they also request 64-token checkpoint states.
        if not is_target_verify and self.kernel_dispatcher.supports_packed_extend:
            sm70_chunk_plan = getattr(forward_metadata, "_sm70_chunk_plan", None)
            if sm70_chunk_plan is None:
                ext_cpu = forward_batch.extend_seq_lens_cpu
                if (
                    ext_cpu is not None
                    and len(ext_cpu) == query_start_loc.numel() - 1
                    and all(int(x) > 0 for x in ext_cpu)
                    and sum(int(x) for x in ext_cpu) == mixed_qkv.shape[0]
                ):
                    n_chunks = [(int(x) + 63) // 64 for x in ext_cpu]
                    if len(n_chunks) == 1:
                        nc = n_chunks[0]
                        ci_cpu = torch.zeros((nc, 2), dtype=torch.int32)
                        ci_cpu[:, 1] = torch.arange(nc, dtype=torch.int32)
                        co_cpu = torch.tensor([0, nc], dtype=torch.int32)
                    else:
                        parts = [torch.arange(n, dtype=torch.int32) for n in n_chunks]
                        idx_c = torch.cat(parts)
                        seq_ids_c = idx_c.eq(0).cumsum(0, dtype=torch.int32) - 1
                        ci_cpu = torch.stack([seq_ids_c, idx_c], dim=1)
                        co_list = [0]
                        acc = 0
                        for n in n_chunks:
                            acc += n
                            co_list.append(acc)
                        co_cpu = torch.tensor(co_list, dtype=torch.int32)
                    sm70_chunk_plan = (
                        ci_cpu.to(device=mixed_qkv.device, non_blocking=True),
                        co_cpu.to(device=mixed_qkv.device, non_blocking=True),
                    )
                    forward_metadata._sm70_chunk_plan = sm70_chunk_plan
            _ci, _co = sm70_chunk_plan if sm70_chunk_plan is not None else (None, None)
            packed_result = self.kernel_dispatcher.packed_extend(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                scale=layer.head_k_dim**-0.5,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                store_checkpoints=forward_metadata.has_mamba_track_mask,
                chunk_indices=_ci,
                chunk_offsets=_co,
            )
            if packed_result is not None:
                core_attn_out, _, h = packed_result
                if h is not None:
                    self._track_mamba_state_extend(
                        forward_batch, h, ssm_states, forward_metadata
                    )
                return core_attn_out

        query, key, value = torch.split(
            mixed_qkv,
            [layer.q_dim, layer.k_dim, layer.v_dim],
            dim=-1,
        )

        actual_seq_len = query.shape[0]
        query = query.view(1, actual_seq_len, layer.num_q_heads, layer.head_q_dim)
        key = key.view(1, actual_seq_len, layer.num_k_heads, layer.head_k_dim)
        value = value.view(1, actual_seq_len, layer.num_v_heads, layer.head_v_dim)

        if is_target_verify:
            core_attn_out = self.kernel_dispatcher.target_verify(
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                q=query,
                k=key,
                v=value,
                a=a,
                b=b,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                intermediate_states_buffer=intermediate_state_cache,
                intermediate_state_indices=intermediate_state_indices,
                cache_steps=forward_batch.spec_info.draft_token_num,
                retrieve_parent_token=retrieve_parent_token,
            )
        else:
            g, beta = fused_gdn_gating(layer.A_log, a, b, layer.dt_bias)
            core_attn_out, last_recurrent_state, h = self.kernel_dispatcher.extend(
                q=query,
                k=key,
                v=value,
                g=g,
                beta=beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
            )

            if (is_npu() or is_cpu()) and last_recurrent_state is not None:
                last_recurrent_state = last_recurrent_state.to(
                    ssm_states.dtype, copy=False
                )
                ssm_states[cache_indices] = last_recurrent_state

            if h is not None:
                self._track_mamba_state_extend(
                    forward_batch, h, ssm_states, forward_metadata
                )

        return core_attn_out
