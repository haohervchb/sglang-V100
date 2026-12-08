from typing import Optional

import msgspec
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.jit_kernel.sm70_hmma_gemm import (
    hc_mix as sm70_hmma_hc_mix,
    hc_mix_supported as sm70_hmma_hc_mix_supported,
)
from sglang.srt.layers.hc_mix_triton import (
    fused_hc_mix,
    fused_hc_mix_supported,
    sm70_hc_down_gemv_silu,
    sm70_hc_down_gemv_silu_supported,
    sm70_hc_up_gemv_reduce,
)


class HyperConnectionConfig(msgspec.Struct, frozen=True):
    hc_count: int = 4
    hidden_size: int = 64
    params_dtype: torch.dtype = torch.bfloat16
    mtp_hc: bool = False
    hc_lowrank: int = 16
    rms_norm_eps: float = 1e-6
    hc_per_branch_norm: bool = False


class GroupedGemmaRMSNorm(nn.Module):
    def __init__(
        self, hidden_size: int, eps: float = 1e-6, group_size: Optional[int] = None
    ):
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})"
            )
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps
        self.group_size = group_size
        self.weight.weight_loader = self._weight_loader
        # The JIT kernel requires group_size to be a multiple of 512; this is
        # init-static, so resolve it once here (device/dtype stay per-call).
        effective_group_size = group_size if group_size is not None else hidden_size
        self._jit_group_size = (
            effective_group_size if effective_group_size % 512 == 0 else None
        )

    def _weight_loader(self, param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        assert param.size() == loaded_weight.size()
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._jit_group_size is not None
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            from sglang.srt.layers.grouped_gemma_rmsnorm import (
                grouped_gemma_rmsnorm,
            )

            return grouped_gemma_rmsnorm(
                x, self.weight, self._jit_group_size, self.variance_epsilon
            )
        input_dtype = x.dtype
        x_float = x.float()
        if self.group_size is None:
            variance = x_float.pow(2).mean(dim=-1, keepdim=True)
            x_norm = x_float * torch.rsqrt(variance + self.variance_epsilon)
        else:
            x_grouped = x_float.reshape(
                *x_float.shape[:-1],
                x_float.shape[-1] // self.group_size,
                self.group_size,
            )
            variance = x_grouped.pow(2).mean(dim=-1, keepdim=True)
            x_norm = (
                x_grouped * torch.rsqrt(variance + self.variance_epsilon)
            ).flatten(-2)
        return (x_norm * (1.0 + self.weight.float())).to(input_dtype)


class HyperConnectionBase(nn.Module):
    def __init__(
        self,
        config: HyperConnectionConfig,
        use_mix: bool = True,
        use_combine: bool = True,
        role: Optional[str] = None,
    ):
        super().__init__()

        self.config = config
        self.hc_count = config.hc_count
        if config.mtp_hc and role is not None and "mtp" in role:
            self.hc_count = self.hc_count + 1
        self.hidden_size = config.hidden_size
        self.params_dtype = config.params_dtype

    def mix(self, hyper_input: torch.Tensor):
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        mixed_input = hyper_input.view(
            *hyper_input.shape[:-1], self.hc_count, self.hidden_size
        ).mean(dim=-2)
        return mixed_input, hyper_input

    def combine(
        self, block_output: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        assert residual.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size
        residual_reshaped = residual.view(
            *residual.shape[:-1], self.hc_count, self.hidden_size
        )
        combined_output = residual_reshaped + block_output.unsqueeze(-2)
        combined_output = combined_output.view(
            *residual.shape[:-1], self.hc_count * self.hidden_size
        )
        return combined_output


class GatedResidual(HyperConnectionBase):
    def __init__(
        self,
        config: HyperConnectionConfig,
        use_mix: bool = True,
        use_combine: bool = True,
        role: Optional[str] = None,
    ):
        super().__init__(config, use_mix, use_combine, role)

        norm_dim = (
            self.config.hidden_size * self.hc_count
            if self.config.hc_per_branch_norm
            else self.config.hidden_size
        )
        norm_group_size = (
            self.config.hidden_size if self.config.hc_per_branch_norm else None
        )
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_dim, eps=self.config.rms_norm_eps, group_size=norm_group_size
        )

        if use_mix:
            self.input_mix_weight_down = nn.Linear(
                self.hidden_size * self.hc_count,
                self.config.hc_lowrank,
                bias=False,
                device=torch.cuda.current_device(),
                dtype=config.params_dtype,
            )
            self.input_mix_weight_up = nn.Linear(
                self.config.hc_lowrank,
                self.hc_count * self.hidden_size,
                bias=False,
                device=torch.cuda.current_device(),
                dtype=config.params_dtype,
            )
            from sglang.srt.environ import envs

            lowrank = self.config.hc_lowrank
            self._jit_mix_ok = (
                envs.SGLANG_HC_MIX_CUDA.get()
                and torch.cuda.is_available()
                # The CuTe split-K pair is tcgen05 (sm_100 family) only; the
                # default-on env must not route Hopper/Ada to it.
                and torch.cuda.get_device_capability()[0] == 10
                and (self.hc_count * self.hidden_size) % 2048 == 0
                and self.hidden_size % 8 == 0
                and lowrank > 0
                and lowrank % 8 == 0
            )
            self._mix_up_weight_padded = None

        if use_combine:
            self.block_inject_weight = nn.Linear(
                self.hidden_size * self.hc_count,
                self.hc_count,
                bias=False,
                device=torch.cuda.current_device(),
                dtype=config.params_dtype,
            )
            # The JIT combine kernel requires hidden_size % 8 == 0 and
            # hc_count * hidden_size % 2048 == 0; this is init-static, so
            # resolve it once here (device/dtype stay per-call).
            self._jit_combine_ok = (
                self.hidden_size % 8 == 0
                and (self.hc_count * self.hidden_size) % 2048 == 0
            )
            from sglang.srt.environ import envs

            vecs = self.hc_count * self.hidden_size // 8
            self._split_combine_ok = (
                envs.SGLANG_HC_COMBINE_SPLIT.get()
                and self._jit_combine_ok
                and vecs % (8 * 160) == 0
                and (self.hidden_size // 8) % (vecs // 8) == 0
            )

        def _mix_compute(
            hyper_input_normed: torch.Tensor,
            input_mix_weight_down: torch.Tensor,
            input_mix_weight_up: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            input_mix_weight = F.silu(
                F.linear(hyper_input_normed, input_mix_weight_down) / hc
            )
            input_mix_weight = F.linear(input_mix_weight, input_mix_weight_up)
            input_mix_weight = torch.sigmoid(input_mix_weight)
            input_mix_weight = input_mix_weight.unflatten(-1, (hc, hs))
            output = (
                input_mix_weight * hyper_input_normed.unflatten(-1, (hc, hs))
            ).mean(dim=-2)
            return output

        def _combine_compute(
            block_output: torch.Tensor,
            residual: torch.Tensor,
            normed_residual: torch.Tensor,
            block_inject_weight: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            R = residual.unflatten(-1, (hc, hs))
            block_inject_weight_out = 2 * torch.sigmoid(
                F.linear(normed_residual, block_inject_weight) / hc
            )
            injection = block_output.unsqueeze(-2) * block_inject_weight_out.unsqueeze(
                -1
            )
            return (R + injection).flatten(-2)

        self._mix_compute = torch.compile(_mix_compute)
        self._combine_compute = torch.compile(_combine_compute)
        self._sm70_branch_hc_eligible = False
        self._sm70_branch_sharded = False
        self._sm70_branch_arena_idx = -1

    def _sm70_branch_hc_post_load(self) -> bool:
        import os
        from sglang.jit_kernel import sm70_nv2_p2p as nv2

        if (
            not self._sm70_branch_hc_eligible
            or self._sm70_branch_sharded
            or os.environ.get("SGLANG_SM70_BRANCH_HC", "1") != "1"
            or not nv2.is_initialized()
            or self.hc_count != 4
            or (self.hidden_size, self.config.hc_lowrank) not in ((2560, 320), (2048, 256))
        ):
            return False
        h = self.hidden_size
        d = self.config.hc_lowrank
        w_down = getattr(self, "input_mix_weight_down", None)
        w_up = getattr(self, "input_mix_weight_up", None)
        if (
            w_down is None
            or w_up is None
            or w_down.weight.dtype != torch.float16
            or w_up.weight.dtype != torch.float16
            or not w_down.weight.is_cuda
            or w_down.weight.shape != (d, 4 * h)
            or w_up.weight.shape != (4 * h, d)
        ):
            return False

        rank = nv2._NV2_RANK
        dev = w_down.weight.device
        c0 = rank * h
        c1 = c0 + h

        w_up_r = w_up.weight.data[c0:c1, :].contiguous()
        gamma_r = self.hc_norm.weight.data[c0:c1].contiguous()
        if hasattr(self, "block_inject_weight") and self.block_inject_weight is not None:
            dg = torch.zeros((d + 8, h), dtype=torch.float16, device=dev)
            dg[:d].copy_(w_down.weight.data[:, c0:c1])
            dg[d : d + 4].copy_(self.block_inject_weight.weight.data[:, c0:c1])
            self._branch_w_down_gate_r = nn.Parameter(dg, requires_grad=False)
            self._branch_w_down_r = self._branch_w_down_gate_r[:d]
        else:
            w_down_r = w_down.weight.data[:, c0:c1].contiguous()
            self._branch_w_down_gate_r = nn.Parameter(w_down_r, requires_grad=False)
            self._branch_w_down_r = self._branch_w_down_gate_r

        self._branch_w_up_r = nn.Parameter(w_up_r, requires_grad=False)
        self.register_buffer("_branch_gamma_r", gamma_r)

        # Free full replicated FP16 weights across post-PLE HC blocks unless
        # full weights are retained for non-SP fallback (e.g. MTP prefill M > 512).
        if not getattr(self, "_sm70_branch_hc_keep_full", False):
            w_down.weight.data = torch.empty(0, device="cpu", dtype=torch.float16)
            w_up.weight.data = torch.empty(0, device="cpu", dtype=torch.float16)
        self._sm70_branch_sharded = True
        return True

    def mix_branch(self, res_r: torch.Tensor, normed_r: torch.Tensor):
        hmma = getattr(self, "_cached_hmma_mod", None)
        if hmma is None:
            from sglang.jit_kernel import sm70_hmma_gemm as hmma
            from sglang.jit_kernel import sm70_nv2_p2p as nv2
            self._cached_hmma_mod = hmma
            self._cached_nv2_mod = nv2
            self._cached_need_gate = hasattr(self, "block_inject_weight") and self.block_inject_weight is not None
            self._cached_fused_du = (
                os.environ.get("SGLANG_SM70_BRANCH_HC_FUSED_DU", "1") != "0"
                and hasattr(nv2, "branch_hc_down_up_hmma_push_ar_f16")
            )
            self._cached_hc_m64 = os.environ.get("SGLANG_SM70_BRANCH_HC_M64", "1") != "0"
        else:
            nv2 = self._cached_nv2_mod

        m = res_r.shape[0]
        if m == 0:
            return res_r.new_empty((0, self.hidden_size), dtype=self.params_dtype), (res_r, None)
        need_gate = self._cached_need_gate
        hc_lowrank = self.config.hc_lowrank
        if (
            4 <= m <= 64
            and self.hidden_size == 2048
            and hc_lowrank == 256
            and self._cached_fused_du
        ):
            mixed, gate_r = nv2.branch_hc_down_up_hmma_push_ar_f16(
                normed_r, self._branch_w_down_gate_r, self._branch_w_up_r, need_gate
            )
        elif m <= 8:
            down_silu, gate_r = nv2.branch_hc_down_gate_gemv_push_ar_f16(
                normed_r, self._branch_w_down_gate_r, need_gate, hc_lowrank=hc_lowrank
            )
            mixed = nv2.branch_hc_up_mul_push_ar_gemv_f16(
                down_silu, self._branch_w_up_r, normed_r
            )
        else:
            if m <= 128 and hmma.supported(normed_r, self._branch_w_down_gate_r):
                dg_part = hmma.linear(normed_r, self._branch_w_down_gate_r)
            else:
                dg_part = F.linear(normed_r, self._branch_w_down_gate_r)
            down_silu, gate_r = nv2.push_ar_hc_down_gate_f16(
                dg_part, need_gate, hc_lowrank=hc_lowrank
            )
            if (
                m <= 64
                and self.hidden_size == 2048
                and hc_lowrank == 256
                and self._cached_hc_m64
            ):
                mixed = nv2.branch_hc_up_mul_push_ar_gemv_f16(
                    down_silu, self._branch_w_up_r, normed_r
                )
            else:
                if m <= 128 and hmma.supported(down_silu, self._branch_w_up_r):
                    up_r = hmma.linear(down_silu, self._branch_w_up_r)
                else:
                    up_r = F.linear(down_silu, self._branch_w_up_r)
                mixed = nv2.branch_hc_sig_mul_push_ar_f16(up_r, normed_r)
        return mixed, (res_r, gate_r)

    def _sm70_w8a16_post_load(self) -> None:
        from sglang.jit_kernel.sm70_w8a16_dense import (
            preinit_w8a16_runtime,
            quantize_w8a16_weight,
            w8a16_dense_enabled,
        )

        if not w8a16_dense_enabled() or self._sm70_branch_sharded:
            return
        w_down = getattr(self, "input_mix_weight_down", None)
        w_up = getattr(self, "input_mix_weight_up", None)
        if (
            w_down is None
            or w_up is None
            or w_down.weight.dtype != torch.float16
            or w_up.weight.dtype != torch.float16
            or not w_down.weight.is_cuda
            or (w_down.weight.shape[1] % 64 != 0)
            or (w_up.weight.shape[1] % 64 != 0)
        ):
            return
        old_wd, old_wu = w_down.weight, w_up.weight
        preinit_w8a16_runtime(old_wd.device)
        wd_u8, sd = quantize_w8a16_weight(old_wd.data)
        wu_u8, su = quantize_w8a16_weight(old_wu.data)
        w_down.weight = nn.Parameter(wd_u8, requires_grad=False)
        w_up.weight = nn.Parameter(wu_u8, requires_grad=False)
        self.register_buffer("input_mix_weight_down_scale", sd)
        self.register_buffer("input_mix_weight_up_scale", su)
        old_wd.data = torch.empty(0, device="cpu")
        old_wu.data = torch.empty(0, device="cpu")

    def mix(self, hyper_input: torch.Tensor, normed_input: torch.Tensor | None = None, all_gather_sp: bool = False):
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        if hyper_input.shape[0] == 0:
            mixed_input = hyper_input.new_empty(
                (*hyper_input.shape[:-1], self.hidden_size), dtype=self.params_dtype
            )
            return mixed_input, (hyper_input, hyper_input)

        if normed_input is not None:
            assert normed_input.shape == hyper_input.shape
            hyper_input_normed = normed_input
        elif self.config.hc_per_branch_norm:
            hyper_input_normed = self.hc_norm(hyper_input)
        else:
            hyper_input_normed = self.hc_norm(
                hyper_input.unflatten(-1, (self.hc_count, self.hidden_size))
            ).flatten(-2)
        gate_partials = None
        _hc_weight_slot = -1
        if self._sm70_branch_sharded and not getattr(self, "_sm70_branch_hc_keep_full", False):
            from sglang.jit_kernel import sm70_nv2_p2p as nv2

            w_down_w, w_up_w, _hc_weight_slot = nv2.acquire_hc_weights(
                self._sm70_branch_arena_idx,
                self._branch_w_down_r,
                self._branch_w_up_r,
            )
        else:
            w_down_w = self.input_mix_weight_down.weight
            w_up_w = self.input_mix_weight_up.weight

        if (
            w_down_w.dtype == torch.uint8
            and hasattr(self, "input_mix_weight_down_scale")
            and hasattr(self, "input_mix_weight_up_scale")
        ):
            from sglang.jit_kernel.sm70_w8a16_dense import w8a16_hc_mix

            mixed_input = w8a16_hc_mix(
                hyper_input_normed,
                w_down_w,
                self.input_mix_weight_down_scale,
                w_up_w,
                self.input_mix_weight_up_scale,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif sm70_hc_down_gemv_silu_supported(
            hyper_input_normed,
            w_down_w,
            w_up_w,
        ):
            from sglang.jit_kernel.sm70_hc_mix import gate_supported, hc_down_with_gate

            if getattr(self, "_split_combine_ok", False) and gate_supported(
                hyper_input_normed, self.block_inject_weight.weight
            ):
                activated_mix_weight_down_out, gate_partials = hc_down_with_gate(
                    hyper_input_normed,
                    w_down_w,
                    self.block_inject_weight.weight,
                )
            else:
                activated_mix_weight_down_out = sm70_hc_down_gemv_silu(
                    hyper_input_normed,
                    w_down_w,
                    self.hc_count,
                )
            mixed_input = sm70_hc_up_gemv_reduce(
                activated_mix_weight_down_out,
                hyper_input_normed,
                w_up_w,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif (
            self._jit_mix_ok
            and not self._sm70_branch_sharded
            and hyper_input_normed.is_cuda
            and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
            and hyper_input_normed.shape[0] <= 24
        ):
            from sglang.srt.layers.elementwise.hc_mix import (
                hc_mix,
                permute_pad_up_weight,
            )

            if self._mix_up_weight_padded is None:
                self._mix_up_weight_padded = permute_pad_up_weight(
                    w_up_w, self.hc_count
                )
            mixed_input = hc_mix(
                hyper_input_normed,
                w_down_w.data,
                self._mix_up_weight_padded,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif 5 <= hyper_input_normed.shape[0] <= 64 and sm70_hmma_hc_mix_supported(
            hyper_input_normed,
            w_down_w,
            w_up_w,
            self.hc_count,
            self.hidden_size,
        ):
            mixed_input = sm70_hmma_hc_mix(
                hyper_input_normed,
                w_down_w,
                w_up_w,
            ).to(self.params_dtype)
        elif fused_hc_mix_supported(
            hyper_input_normed,
            w_down_w,
            w_up_w,
        ):
            mixed_input = fused_hc_mix(
                hyper_input_normed,
                w_down_w,
                w_up_w,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        else:
            from sglang.jit_kernel import sm70_nv2_p2p as _nv2

            if all_gather_sp and _nv2.can_hc_sig_mul_mean_all_gather(
                hyper_input_normed, self.hc_count, self.hidden_size
            ):
                _down = F.silu(
                    F.linear(hyper_input_normed, w_down_w).mul_(1.0 / self.hc_count)
                )
                _up = F.linear(_down, w_up_w)
                _inj_w = self.block_inject_weight.weight
                if (
                    self.hidden_size == 2048
                    and _inj_w.is_cuda
                    and _inj_w.dtype == torch.float16
                    and _inj_w.is_contiguous()
                    and _inj_w.shape == (4, 4 * 2048)
                    and hasattr(_nv2._EXT, "nv2_hc_sig_mul_mean_push_ag_gate_f16")
                ):
                    mixed_input, gate_partials = _nv2.hc_sig_mul_mean_all_gather_gate_f16(
                        _up, hyper_input_normed, _inj_w, self.hidden_size
                    )
                    mixed_input = mixed_input.to(self.params_dtype)
                else:
                    mixed_input = _nv2.hc_sig_mul_mean_all_gather_f16(
                        _up, hyper_input_normed, self.hidden_size
                    ).to(self.params_dtype)
            elif _nv2.can_hc_sig_mul_mean(
                hyper_input_normed, hyper_input_normed, self.hc_count, self.hidden_size
            ):
                _down = F.silu(
                    F.linear(hyper_input_normed, w_down_w).mul_(1.0 / self.hc_count)
                )
                _up = F.linear(_down, w_up_w)
                mixed_input = _nv2.hc_sig_mul_mean_f16(
                    _up, hyper_input_normed, self.hidden_size
                ).to(self.params_dtype)
            else:
                mixed_input = self._mix_compute(
                    hyper_input_normed,
                    w_down_w,
                    w_up_w,
                    self.hc_count,
                    self.hidden_size,
                ).to(self.params_dtype)
        if _hc_weight_slot >= 0:
            from sglang.jit_kernel import sm70_nv2_p2p as nv2

            nv2.release_hc_weights(_hc_weight_slot)
        if gate_partials is not None:
            return mixed_input, (hyper_input, hyper_input_normed, gate_partials)
        return mixed_input, (hyper_input, hyper_input_normed)

    def combine_and_norm(self, block_output, residuals, next_norm):
        from sglang.jit_kernel.sm70_hc_combine_norm import combine_norm, supported

        if supported(self, block_output, residuals, next_norm):
            return combine_norm(self, block_output, residuals, next_norm)
        if (
            len(residuals) == 3
            and getattr(next_norm, "group_size", None) == self.hidden_size
            and residuals[2].ndim == 2
            and residuals[2].shape == (block_output.shape[0], self.hc_count)
            and residuals[2].dtype == torch.float16
            and residuals[2].is_contiguous()
        ):
            from sglang.jit_kernel import sm70_nv2_p2p as _nv2

            if (
                _nv2.can_hc_combine_norm_large_m(
                    block_output,
                    residuals[0],
                    residuals[1],
                    self.block_inject_weight.weight,
                    next_norm.weight,
                    self.hc_count,
                    self.hidden_size,
                )
                and hasattr(_nv2._EXT, "hc_combine_norm_precomputed_gate_f16")
            ):
                return _nv2.hc_combine_norm_precomputed_gate_f16(
                    block_output,
                    residuals[0],
                    residuals[2],
                    next_norm.weight,
                    next_norm.variance_epsilon,
                )
        if (
            len(residuals) == 2
            and getattr(next_norm, "group_size", None) == self.hidden_size
        ):
            from sglang.jit_kernel import sm70_nv2_p2p as _nv2

            if _nv2.can_hc_combine_norm_large_m(
                block_output,
                residuals[0],
                residuals[1],
                self.block_inject_weight.weight,
                next_norm.weight,
                self.hc_count,
                self.hidden_size,
            ):
                return _nv2.hc_combine_norm_large_m_f16(
                    block_output,
                    residuals[0],
                    residuals[1],
                    self.block_inject_weight.weight,
                    next_norm.weight,
                    next_norm.variance_epsilon,
                )
        return None

    def combine(self, block_output: torch.Tensor, residuals) -> torch.Tensor:
        if len(residuals) == 3:
            if (
                residuals[2].ndim == 2
                and residuals[2].shape == (block_output.shape[0], self.hc_count)
                and block_output.shape[0] > 4
            ):
                m = block_output.shape[0]
                a = (2.0 * torch.sigmoid(residuals[2].float() * 0.25)).to(block_output.dtype)
                return (
                    residuals[0].view(m, self.hc_count, self.hidden_size)
                    + a.unsqueeze(-1) * block_output.unsqueeze(1)
                ).view(m, self.hc_count * self.hidden_size)
            from sglang.jit_kernel.sm70_hc_mix import hc_apply_gate

            return hc_apply_gate(block_output, residuals[0], residuals[2])
        hyper_input, hyper_input_normed = residuals
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size
        if block_output.shape[0] == 0:
            return hyper_input.to(self.params_dtype)

        if (
            self._jit_combine_ok
            and block_output.is_cuda
            and block_output.dtype in (torch.bfloat16, torch.float16)
            and hyper_input.dtype == block_output.dtype
            and hyper_input_normed.dtype == block_output.dtype
            and self.block_inject_weight.weight.dtype == block_output.dtype
        ):
            if self._split_combine_ok and block_output.shape[0] <= 32:
                from sglang.srt.layers.elementwise.hc_combine import (
                    hc_combine_split,
                )

                return hc_combine_split(
                    block_output,
                    hyper_input,
                    hyper_input_normed,
                    self.block_inject_weight.weight.data,
                    self.hc_count,
                    self.hidden_size,
                )
            from sglang.srt.layers.elementwise.hc_combine import hc_combine

            return hc_combine(
                block_output,
                hyper_input,
                hyper_input_normed,
                self.block_inject_weight.weight,
                self.hc_count,
                self.hidden_size,
            )

        updated_residuals = self._combine_compute(
            block_output,
            hyper_input,
            hyper_input_normed,
            self.block_inject_weight.weight,
            self.hc_count,
            self.hidden_size,
        ).to(self.params_dtype)
        return updated_residuals


HYPERCONNECTION_CLASS_DICT = {
    "hyperconnection_average": HyperConnectionBase,
    "gated_residual_simple": GatedResidual,
}
