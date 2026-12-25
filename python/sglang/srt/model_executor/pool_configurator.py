"""Memory pool configurators for profiling and sizing KV cache pools.

Each model architecture has its own configurator that computes pool sizes
from available GPU memory using a unified coeff+bias model:

    available_bytes = max_tokens * coeff + bias
    max_tokens = (available_bytes - bias) / coeff

Two entry points, same core computation:
- calculate_pool_sizes(available_bytes, page_size): profiling path
- calculate_pool_sizes_from_max_tokens(max_tokens, page_size): constraint path
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.configs.model_config import (
    get_dsa_index_head_dim,
    is_deepseek_dsa,
    is_deepseek_v4,
)
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import get_attention_tp_size
from sglang.srt.mem_cache.deepseek_v4_memory_pool import get_compress_state_ring_size
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.srt.utils.common import is_float4_e2m1fn_x2


@dataclass
class MemoryPoolConfig:
    """Resolved memory pool config, shared between target and draft workers."""

    max_total_num_tokens: int
    max_running_requests: Optional[int] = None
    full_max_total_num_tokens: Optional[int] = None
    swa_max_total_num_tokens: Optional[int] = None

    # DSV4 compressed-attention pool sizes (target only; draft workers leave at 0).
    c4_max_total_num_tokens: int = 0
    c128_max_total_num_tokens: int = 0
    c4_state_pool_size: int = 0
    c128_state_pool_size: int = 0

    mem_fraction_static: Optional[float] = None

    def __post_init__(self):
        if self.max_total_num_tokens <= 0:
            msg = "Not enough memory. Please try to increase --mem-fraction-static."
            if self.mem_fraction_static is not None:
                msg += f" Current value: mem_fraction_static={self.mem_fraction_static}"
            raise RuntimeError(msg)


if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)


class MemoryPoolConfigurator:
    """Base class for memory pool configurators.

    Subclasses compute pool sizes for their architecture via coeff+bias model.
    Both entry points return MemoryPoolConfig (with max_running_requests=None,
    to be filled by the consumer).
    """

    def calculate_pool_sizes(
        self, available_bytes: int, page_size: int
    ) -> MemoryPoolConfig:
        """Profiling path: compute pool sizes from available bytes."""
        raise NotImplementedError

    def calculate_pool_sizes_from_max_tokens(
        self, max_total_num_tokens: int, page_size: int
    ) -> MemoryPoolConfig:
        """Constraint path: recalculate pool sizes from a constrained max_tokens."""
        raise NotImplementedError


class DefaultPoolConfigurator(MemoryPoolConfigurator):
    """Configurator for standard models: MHA, MLA, DSA, FP4.

    coeff = cell_size (bytes per token across all layers)
    bias = 0
    """

    def __init__(self, mr: ModelRunner):
        # Determine effective number of layers for KV cache
        if mambaish := mr.mambaish_config:
            effective_layer_ids = [
                i
                for i in mambaish.full_attention_layer_ids
                if mr.start_layer <= i < mr.end_layer
            ]
            num_layers = len(effective_layer_ids)
        else:
            num_layers = mr.num_effective_layers

        self._gpu_bias_bytes = 0
        self._max_host_kv_tokens: Optional[int] = None
        self._sm70_host_kv = self._is_sm70_qsa_host_kv_active(mr, num_layers)
        self._cell_size = self._compute_cell_size(mr, num_layers)

        # DFLASH: scale cell_size to account for draft model KV cache
        # (skip when SM70 active host-KV offloads DFlash2 draft KV to pinned Host RAM too)
        if (
            mr.spec_algorithm.is_dflash_family()
            and not mr.is_draft_worker
            and not self._sm70_host_kv
        ):
            from sglang.srt.speculative.dflash_utils import (
                scale_kv_cell_size_per_token_for_dflash,
            )

            draft_num_layers = mr.dflash_draft_num_layers
            if (
                draft_num_layers is not None
                and int(draft_num_layers) > 0
                and int(num_layers) > 0
            ):
                draft_cell_size = None
                if mr.spec_algorithm.is_dspark():
                    draft_kv_dtype = mr.kv_cache_dtype
                    if (
                        torch.cuda.is_available()
                        and torch.cuda.get_device_capability()[0] == 7
                    ):
                        # The SM70 DSpark runner keeps its small draft cache in
                        # native FP16 even when the target cache is FP8.
                        draft_kv_dtype = torch.float16
                    draft_cell_size = (
                        int(mr.dflash_draft_num_kv_heads)
                        * (
                            int(mr.dflash_draft_head_dim)
                            + int(mr.dflash_draft_v_head_dim)
                        )
                        * int(draft_num_layers)
                        * torch._utils._element_size(draft_kv_dtype)
                    )
                self._cell_size = scale_kv_cell_size_per_token_for_dflash(
                    target_cell_size_per_token=self._cell_size,
                    target_num_layers=int(num_layers),
                    draft_num_layers=int(draft_num_layers),
                    draft_cell_size_per_token=draft_cell_size,
                )

    @staticmethod
    def _is_sm70_qsa_host_kv_active(mr: ModelRunner, num_layers: int) -> bool:
        import os

        if os.environ.get("SGLANG_SM70_QSA_HOST_KV", "0") != "1":
            return False
        if mr.is_draft_worker or mr.use_mla_backend or num_layers <= 0:
            return False
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 7:
            return False
        tp_size = get_attention_tp_size()
        if mr.model_config.get_num_kv_heads(tp_size) != 1:
            return False
        if mr.kv_cache_dtype not in (torch.float8_e5m2, torch.float16):
            return False
        from sglang.srt.layers.attention.qsa.config import (
            QSA_VARIANT_COMPRESSED,
            QSA_VARIANT_TOKENWISE,
            parse_qsa_profile,
        )

        qsa_profile = parse_qsa_profile(mr.model_config.hf_config)
        return qsa_profile is not None and qsa_profile.variant in (
            QSA_VARIANT_COMPRESSED,
            QSA_VARIANT_TOKENWISE,
        )

    def _compute_cell_size(self, mr: ModelRunner, num_layers: int) -> int:
        """Compute per-token KV cache cost in bytes. Subclasses can override."""
        # args to config cell size
        model_config = mr.model_config
        kv_cache_dtype = mr.kv_cache_dtype

        kv_size = torch._utils._element_size(kv_cache_dtype)
        tp_size = get_attention_tp_size()

        if mr.use_mla_backend:
            cell_size = (
                (model_config.kv_lora_rank + model_config.qk_rope_head_dim)
                * num_layers
                * kv_size
            )
            if is_float4_e2m1fn_x2(kv_cache_dtype):
                # kv_scale_buffer
                scale_block_size = 16
                cell_size = (cell_size // 2) + (
                    (
                        (model_config.kv_lora_rank + model_config.qk_rope_head_dim)
                        // scale_block_size
                    )
                    * num_layers
                    * kv_size
                )

            # Add indexer KV cache overhead for DSA models (DeepSeek V3.2)
            if is_deepseek_dsa(model_config.hf_config):
                index_head_dim = get_dsa_index_head_dim(model_config.hf_config)
                indexer_size_per_token = (
                    index_head_dim
                    + index_head_dim // DSATokenToKVPool.quant_block_size * 4
                )
                element_size = torch._utils._element_size(
                    DSATokenToKVPool.index_k_with_scale_buffer_dtype
                )
                cell_size += indexer_size_per_token * num_layers * element_size
        else:
            cell_size = (
                model_config.get_num_kv_heads(tp_size)
                * (model_config.head_dim + model_config.v_head_dim)
                * num_layers
                * kv_size
            )

            if is_float4_e2m1fn_x2(kv_cache_dtype):
                # kv_scale_buffer
                scale_block_size = 16
                n = model_config.get_num_kv_heads(tp_size)
                k = model_config.head_dim
                cell_size = (cell_size // 2) + (
                    (n * k * num_layers * 2 * kv_size) // scale_block_size
                )

            # Account for Qwen QSA indexer K-cache overhead (stays FP16/BF16 even
            # when full-attention KV uses FP8, so neglecting it under-budgets VRAM
            # by ~1.3 GB on 2M-token FP8 pools).
            if not mr.is_draft_worker:
                from sglang.srt.layers.attention.qsa.config import (
                    QSA_VARIANT_COMPRESSED,
                    QSA_VARIANT_TOKENWISE,
                    parse_qsa_profile,
                )

                qsa_profile = parse_qsa_profile(model_config.hf_config)
                if qsa_profile is not None:
                    from sglang.srt.mem_cache.qsa_kv_pool import (
                        QSATokenToKVPool,
                        QwenDSATokenToKVPool,
                    )

                    if qsa_profile.variant == QSA_VARIANT_COMPRESSED:
                        qsa_idx_bytes = QSATokenToKVPool.qsa_bytes_per_token(
                            kv_heads=qsa_profile.kv_heads,
                            head_dim=qsa_profile.head_dim,
                            compress_ratio=qsa_profile.compress_ratio,
                            num_layers=num_layers,
                        )
                        if self._sm70_host_kv:
                            import os

                            target_gpu_toks = int(os.environ.get("SGLANG_SM70_QSA_GPU_CACHE_TOKENS", "32768"))
                            target_gpu_bytes = (
                                target_gpu_toks
                                * model_config.get_num_kv_heads(tp_size)
                                * (model_config.head_dim + model_config.v_head_dim)
                                * num_layers
                                * kv_size
                            )
                            draft_gpu_bytes = 0
                            host_bytes_per_tok = cell_size
                            if mr.spec_algorithm.is_dflash_family() and mr.dflash_draft_num_layers:
                                draft_gpu_toks = int(os.environ.get("SGLANG_SM70_DFLASH_GPU_CACHE_TOKENS", "8192"))
                                d_layers = int(mr.dflash_draft_num_layers)
                                d_dim = int(mr.dflash_draft_head_dim or 128)
                                d_vdim = int(mr.dflash_draft_v_head_dim or d_dim)
                                d_kvh = int(mr.dflash_draft_num_kv_heads or 1)
                                draft_gpu_bytes = draft_gpu_toks * d_kvh * (d_dim + d_vdim) * d_layers * kv_size
                                host_bytes_per_tok += d_kvh * (d_dim + d_vdim) * d_layers * kv_size
                            self._gpu_bias_bytes = target_gpu_bytes + draft_gpu_bytes + (16 << 20)
                            env_cap = int(os.environ.get("SGLANG_SM70_QSA_HOST_KV_MAX_TOKENS", "1064960"))
                            try:
                                import psutil, resource
                                avail_ram = int(psutil.virtual_memory().available)
                                safe_host_budget = max(0, avail_ram - (16 << 30))
                                soft_ml, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
                                if soft_ml != resource.RLIM_INFINITY and soft_ml > 0:
                                    rank_budget = min(safe_host_budget // max(1, tp_size), int(soft_ml * 0.85))
                                else:
                                    rank_budget = safe_host_budget // max(1, tp_size)
                                if host_bytes_per_tok > 0 and rank_budget > 0:
                                    ram_cap = (rank_budget // host_bytes_per_tok) // 16 * 16
                                    if ram_cap >= 65536 and ram_cap < env_cap:
                                        logger.warning(
                                            "SM70 QSA Host-KV: clamping max_tokens %d -> %d to fit available Host RAM/memlock (%.1f GiB/rank budget).",
                                            env_cap, ram_cap, rank_budget / (1 << 30),
                                        )
                                        env_cap = ram_cap
                            except Exception:
                                pass
                            self._max_host_kv_tokens = env_cap
                            logger.info(
                                "SM70 QSA Host-KV sizing: GPU cell=%d B/tok (indexer only), GPU cache bias=%.1f MiB, Host RAM=%d B/tok/rank, max_tokens_cap=%d.",
                                qsa_idx_bytes,
                                self._gpu_bias_bytes / (1024 * 1024),
                                host_bytes_per_tok,
                                env_cap,
                            )
                            cell_size = qsa_idx_bytes
                        else:
                            cell_size += qsa_idx_bytes
                    elif qsa_profile.variant == QSA_VARIANT_TOKENWISE:
                        qsa_idx_bytes = QwenDSATokenToKVPool.qsa_bytes_per_token(
                            kv_heads=qsa_profile.kv_heads,
                            head_dim=qsa_profile.head_dim,
                            num_layers=num_layers,
                        )
                        mtp_extra_bytes = 0
                        if (
                            mr.server_args.speculative_algorithm is not None
                            and getattr(model_config.hf_config, "model_type", None) == "mistral_large5"
                        ):
                            # Built-in ML5 MTP-3 has 1 full-attention DSA layer (FP16 KV + FP16 index K)
                            mtp_kv_bytes = (
                                model_config.get_num_kv_heads(tp_size)
                                * (model_config.head_dim + model_config.v_head_dim)
                                * 2
                            )
                            mtp_idx_bytes = QwenDSATokenToKVPool.qsa_bytes_per_token(
                                kv_heads=qsa_profile.kv_heads,
                                head_dim=qsa_profile.head_dim,
                                num_layers=1,
                            )
                            mtp_extra_bytes = mtp_kv_bytes + mtp_idx_bytes
                        if self._sm70_host_kv:
                            import os

                            target_gpu_toks = int(os.environ.get("SGLANG_SM70_QSA_GPU_CACHE_TOKENS", "32768"))
                            target_gpu_bytes = target_gpu_toks * cell_size
                            host_bytes_per_tok = cell_size
                            self._gpu_bias_bytes = target_gpu_bytes + (16 << 20)
                            env_cap = int(os.environ.get("SGLANG_SM70_QSA_HOST_KV_MAX_TOKENS", "1064960"))
                            try:
                                import psutil, resource
                                avail_ram = int(psutil.virtual_memory().available)
                                safe_host_budget = max(0, avail_ram - (16 << 30))
                                soft_ml, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
                                if soft_ml != resource.RLIM_INFINITY and soft_ml > 0:
                                    rank_budget = min(safe_host_budget // max(1, tp_size), int(soft_ml * 0.85))
                                else:
                                    rank_budget = safe_host_budget // max(1, tp_size)
                                if host_bytes_per_tok > 0 and rank_budget > 0:
                                    ram_cap = (rank_budget // host_bytes_per_tok) // 64 * 64
                                    if ram_cap >= 65536 and ram_cap < env_cap:
                                        logger.warning(
                                            "SM70 QSA Host-KV (tokenwise): clamping max_tokens %d -> %d for Host RAM/memlock (%.1f GiB/rank).",
                                            env_cap, ram_cap, rank_budget / (1 << 30),
                                        )
                                        env_cap = ram_cap
                            except Exception:
                                pass
                            self._max_host_kv_tokens = env_cap
                            gpu_cell = qsa_idx_bytes + mtp_extra_bytes
                            logger.info(
                                "SM70 QSA Host-KV (tokenwise) sizing: GPU cell=%d B/tok (idx=%d + mtp=%d), GPU cache bias=%.1f MiB, Host RAM=%d B/tok/rank, max_tokens_cap=%d.",
                                gpu_cell,
                                qsa_idx_bytes,
                                mtp_extra_bytes,
                                self._gpu_bias_bytes / (1024 * 1024),
                                host_bytes_per_tok,
                                env_cap,
                            )
                            cell_size = gpu_cell
                        else:
                            cell_size += qsa_idx_bytes + mtp_extra_bytes

        return cell_size

    def calculate_pool_sizes(
        self, available_bytes: int, page_size: int
    ) -> MemoryPoolConfig:
        usable_bytes = max(0, available_bytes - self._gpu_bias_bytes)
        max_total_num_tokens = usable_bytes // self._cell_size
        if self._max_host_kv_tokens is not None:
            max_total_num_tokens = min(max_total_num_tokens, self._max_host_kv_tokens)
        max_total_num_tokens = max_total_num_tokens // page_size * page_size
        return MemoryPoolConfig(max_total_num_tokens=max_total_num_tokens)

    def calculate_pool_sizes_from_max_tokens(
        self, max_total_num_tokens: int, page_size: int
    ) -> MemoryPoolConfig:
        max_total_num_tokens = max_total_num_tokens // page_size * page_size
        return MemoryPoolConfig(max_total_num_tokens=max_total_num_tokens)


class HybridSWAPoolConfigurator(MemoryPoolConfigurator):
    """Configurator for hybrid sliding window attention models (Gemma2, Command-R, MiMo).

    Splits available memory between full attention and SWA pools.
    Does NOT inherit DefaultPoolConfigurator — different coeff model.
    """

    def __init__(self, mr: ModelRunner):
        model_config = mr.model_config
        kv_cache_dtype = mr.kv_cache_dtype
        kv_size = torch._utils._element_size(kv_cache_dtype)
        tp_size = get_attention_tp_size()

        self._full_layers_num = len(model_config.full_attention_layer_ids)
        self._swa_layers_num = len(model_config.swa_attention_layer_ids)
        assert (
            self._swa_layers_num > 0
        ), "Hybrid SWA model must have at least one SWA layer"

        self._swa_full_tokens_ratio = mr.server_args.swa_full_tokens_ratio

        # Full layer per-token memory (bytes)
        self._full_per_token = (
            model_config.get_num_kv_heads(tp_size)
            * (model_config.head_dim + model_config.v_head_dim)
            * kv_size
        )

        # SWA layer per-token memory (bytes)
        self._swa_per_token = (
            model_config.get_swa_num_kv_heads(tp_size)
            * (model_config.swa_head_dim + model_config.swa_v_head_dim)
            * kv_size
        )

        # Bytes per token of max_total_num_tokens.
        #
        # Hybrid (full_layers > 0): max_total = full_tokens, so cell_size accounts
        # for both pools: F*nf + r*S*ns (where swa_tokens = full_tokens * r).
        #
        # All-SWA (full_layers == 0): max_total = swa_tokens directly. The ratio
        # is meaningless here -- there is no full pool to relate to, and every
        # token beyond the sliding window can be evicted. So cell_size = S*ns,
        # with no ratio factor applied.
        if self._full_layers_num == 0:
            self._cell_size = self._swa_per_token * self._swa_layers_num
        else:
            self._cell_size = (
                self._full_per_token * self._full_layers_num
                + self._swa_full_tokens_ratio
                * self._swa_per_token
                * self._swa_layers_num
            )

        # DFLASH on hybrid SWA targets: account for the draft worker's KV pool
        # (indexed over the same max_total_num_tokens space) so target KV sizing
        # leaves exact VRAM headroom for the draft KV pool!
        if (
            mr.spec_algorithm.is_dflash_family()
            and not mr.is_draft_worker
            and mr.dflash_draft_num_layers
            and int(mr.dflash_draft_num_layers) > 0
        ):
            d_layers = int(mr.dflash_draft_num_layers)
            d_kvh = int(mr.dflash_draft_num_kv_heads or 1)
            d_dim = int(mr.dflash_draft_head_dim or model_config.head_dim)
            d_vdim = int(mr.dflash_draft_v_head_dim or d_dim)
            self._cell_size += d_layers * d_kvh * (d_dim + d_vdim) * kv_size

    def _solve_pool_sizes(
        self, max_total_num_tokens: int, page_size: int
    ) -> MemoryPoolConfig:
        """Core computation: split max_total_num_tokens into full/swa pool sizes."""

        def align_page_size(x: int) -> int:
            return (x // page_size) * page_size

        if self._full_layers_num == 0:
            # All-SWA: no full pool, max_total = actual SWA pool size.
            # Ratio is not applied -- see __init__ comment.
            swa_tokens = align_page_size(max_total_num_tokens)
            logger.info(
                f"Use sliding window memory pool (all SWA). "
                f"swa_layer_tokens={swa_tokens}"
            )
            return MemoryPoolConfig(
                max_total_num_tokens=swa_tokens,
                full_max_total_num_tokens=0,
                swa_max_total_num_tokens=swa_tokens,
            )

        # Hybrid: full_tokens = max_total_num_tokens, swa_tokens = full_tokens * ratio
        full_tokens = align_page_size(max_total_num_tokens)
        swa_tokens = align_page_size(int(full_tokens * self._swa_full_tokens_ratio))

        logger.info(
            f"Use sliding window memory pool. "
            f"full_layer_tokens={full_tokens}, swa_layer_tokens={swa_tokens}"
        )

        return MemoryPoolConfig(
            max_total_num_tokens=full_tokens,
            full_max_total_num_tokens=full_tokens,
            swa_max_total_num_tokens=swa_tokens,
        )

    def calculate_pool_sizes(
        self, available_bytes: int, page_size: int
    ) -> MemoryPoolConfig:
        max_total_num_tokens = int(available_bytes // self._cell_size)
        return self._solve_pool_sizes(max_total_num_tokens, page_size)

    def calculate_pool_sizes_from_max_tokens(
        self, max_total_num_tokens: int, page_size: int
    ) -> MemoryPoolConfig:
        return self._solve_pool_sizes(max_total_num_tokens, page_size)


@dataclass
class _DSV4PoolSizes:
    full_max_total_num_tokens: int
    swa_max_total_num_tokens: int
    c4_max_total_num_tokens: int
    c128_max_total_num_tokens: int
    c4_state_pool_size: int
    c128_state_pool_size: int


class DSV4PoolConfigurator(MemoryPoolConfigurator):
    """Configurator for DSV4 compressed-attention models.

    Splits available memory across full / swa / c4 / c128 + c4_state / c128_state
    pools. coeff is bytes_per_full_token (inflated by (T+D)/T when speculative
    decode reserves a draft worker, mirroring dflash's cell_size scaling); bias = 0.
    """

    def __init__(self, mr: ModelRunner):
        cfg = mr.model_config
        self.qk_nope_head_dim = cfg.qk_nope_head_dim
        self.qk_rope_head_dim = cfg.qk_rope_head_dim
        self.indexer_head_dim = cfg.index_head_dim
        # PP-local slice; matches DeepSeekV4TokenToKVPool's stage_ratios.
        self.compression_ratios = cfg.compress_ratios[mr.start_layer : mr.end_layer]
        if mr.pp_size > 1:
            logger.info(
                f"DSV4 pool PP slice: rank={mr.pp_group.rank_in_group} "
                f"layers=[{mr.start_layer},{mr.end_layer}) "
                f"local={len(self.compression_ratios)}/{len(cfg.compress_ratios)}"
            )
        self.swa_page_size = cfg.window_size
        self.swa_ratio = mr.server_args.swa_full_tokens_ratio
        self.is_speculative = mr.server_args.speculative_algorithm is not None
        if mr.enable_hisparse:
            from sglang.srt.mem_cache.sparsity import parse_hisparse_config

            self.c4_shrink_factor = parse_hisparse_config(
                mr.server_args
            ).host_to_device_ratio
        else:
            self.c4_shrink_factor = 1
        assert self.c4_shrink_factor >= 1
        if self.c4_shrink_factor > 1:
            logger.info(f"HiSparse c4 host-to-device ratio = {self.c4_shrink_factor}")

        self.c4_ring_size = get_compress_state_ring_size(4, self.is_speculative)
        self.c128_ring_size = get_compress_state_ring_size(128, self.is_speculative)

        self.num_layers_total = len(self.compression_ratios)
        self.num_layers_ca4 = sum(1 for r in self.compression_ratios if r == 4)
        self.num_layers_ca128 = sum(1 for r in self.compression_ratios if r == 128)

        self.bytes_per_full_token = self._get_bytes_per_full_token()
        if self.is_speculative:
            # Reserve memory for the speculative draft worker by inflating
            # per-token bytes by (target+draft)/target. Equivalent to dflash's
            # scale_kv_cell_size_per_token_for_dflash but applied to
            # bytes_per_full_token: tokens = avail / (bpft * (T+D)/T).
            draft_layers = 1
            target_layers = self.num_layers_total
            self.bytes_per_full_token *= (target_layers + draft_layers) / target_layers

        # Online c128 keeps a single in-progress (max, sum, kv) state per index
        # and assumes a strict forward-only schedule. Speculative decode (MTP)
        # would need rollback / replay across draft and verify, which the
        # online path doesn't support yet.
        if envs.SGLANG_OPT_USE_ONLINE_COMPRESS.get():
            assert (
                mr.spec_algorithm.is_none()
            ), "SGLANG_OPT_USE_ONLINE_COMPRESS does not support speculative decode (MTP) yet"
            logger.info("DSV4 compressed attention: online c128 enabled (ring_size=1)")

    def _get_bytes_per_full_token(self) -> float:
        kv_bytes = self.qk_nope_head_dim + self.qk_rope_head_dim * 2 + 8

        quant_block_size = 128
        indexer_bytes = (
            self.indexer_head_dim + self.indexer_head_dim // quant_block_size * 4
        )

        attn_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        state_dtype_size = 4
        c4_state_bytes = 2 * 2 * attn_head_dim * state_dtype_size
        # Online c128 stores (max, sum, kv) per slot (3*head_dim) instead of
        # raw (kv, score) (2*head_dim). Combined with ring_size=1 this still
        # nets a large reduction (~3/256x) but the per-slot bytes go up.
        c128_online = envs.SGLANG_OPT_USE_ONLINE_COMPRESS.get()
        c128_state_bytes = (
            (3 if c128_online else 2 * 1) * attn_head_dim * state_dtype_size
        )
        c4_indexer_state_bytes = 2 * 2 * self.indexer_head_dim * state_dtype_size

        c4_state_ratio = self.c4_ring_size / self.swa_page_size
        c128_state_ratio = self.c128_ring_size / self.swa_page_size

        c4_frac = 1 / (4 * self.c4_shrink_factor)
        return (
            self.swa_ratio * kv_bytes * self.num_layers_total
            + c4_frac * kv_bytes * self.num_layers_ca4
            + 1 / 128 * kv_bytes * self.num_layers_ca128
            + 1 / 4 * indexer_bytes * self.num_layers_ca4
            + self.swa_ratio * c4_state_ratio * c4_state_bytes * self.num_layers_ca4
            + self.swa_ratio
            * c128_state_ratio
            * c128_state_bytes
            * self.num_layers_ca128
            + self.swa_ratio
            * c4_state_ratio
            * c4_indexer_state_bytes
            * self.num_layers_ca4
        )

    def _compute_dsv4_sizes(self, full_token: int, page_size: int) -> _DSV4PoolSizes:
        full_token = full_token // page_size * page_size
        swa_tokens = int(full_token * self.swa_ratio) // page_size * page_size
        return _DSV4PoolSizes(
            full_max_total_num_tokens=full_token,
            swa_max_total_num_tokens=swa_tokens,
            c4_max_total_num_tokens=full_token // (4 * self.c4_shrink_factor),
            c128_max_total_num_tokens=full_token // 128,
            c4_state_pool_size=swa_tokens // self.swa_page_size * self.c4_ring_size,
            c128_state_pool_size=swa_tokens // self.swa_page_size * self.c128_ring_size,
        )

    def _to_config(self, sizes: _DSV4PoolSizes) -> MemoryPoolConfig:
        full = sizes.full_max_total_num_tokens
        swa = sizes.swa_max_total_num_tokens
        logger.info(
            f"DSV4 pool sizes: full={full}, swa={swa}, "
            f"c4={sizes.c4_max_total_num_tokens}, "
            f"c128={sizes.c128_max_total_num_tokens}, "
            f"c4_state={sizes.c4_state_pool_size}, "
            f"c128_state={sizes.c128_state_pool_size}"
        )
        return MemoryPoolConfig(
            max_total_num_tokens=full,
            full_max_total_num_tokens=full,
            swa_max_total_num_tokens=swa,
            c4_max_total_num_tokens=sizes.c4_max_total_num_tokens,
            c128_max_total_num_tokens=sizes.c128_max_total_num_tokens,
            c4_state_pool_size=sizes.c4_state_pool_size,
            c128_state_pool_size=sizes.c128_state_pool_size,
        )

    def calculate_pool_sizes(
        self, available_bytes: int, page_size: int
    ) -> MemoryPoolConfig:
        assert (
            page_size % 128 == 0
        ), "page_size must be multiple of 128 for compressed attention"

        full_token = int(available_bytes / self.bytes_per_full_token)
        sizes = self._compute_dsv4_sizes(full_token, page_size)
        logger.info(
            f"DSV4 memory calculation: "
            f"bytes_per_full_token={self.bytes_per_full_token:.2f}, "
            f"available_bytes={available_bytes / (1 << 30):.2f} GB, "
            f"full_token={sizes.full_max_total_num_tokens}"
        )
        return self._to_config(sizes)

    def calculate_pool_sizes_from_max_tokens(
        self, max_total_num_tokens: int, page_size: int
    ) -> MemoryPoolConfig:
        assert (
            page_size % 128 == 0
        ), "page_size must be multiple of 128 for compressed attention"
        sizes = self._compute_dsv4_sizes(max_total_num_tokens, page_size)
        return self._to_config(sizes)


def create_memory_pool_configurator(
    mr: ModelRunner,
) -> MemoryPoolConfigurator:
    """Factory: select the right configurator for the model architecture."""
    if is_deepseek_v4(mr.model_config.hf_config) and mr.is_hybrid_swa:
        return DSV4PoolConfigurator(mr)
    if mr.is_hybrid_swa:
        return HybridSWAPoolConfigurator(mr)
    # Future: MambaPoolConfigurator
    return DefaultPoolConfigurator(mr)
