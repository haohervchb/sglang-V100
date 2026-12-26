from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Any, List, Optional, Tuple

import torch
import torch.nn.functional as F

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.sampler import apply_custom_logit_processor
from sglang.srt.layers.utils.hash import murmur_hash32
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.penaltylib.repetition_penalty import (
    apply_scaling_penalties,
)
from sglang.srt.speculative.triton_ops.dflash_sampling import (
    chain_speculative_sampling_triton,
    sparse_chain_speculative_sampling_triton,
)
from sglang.srt.utils import is_cuda, is_musa

DEFAULT_DFLASH_MASK_TOKEN = "<|MASK|>"

logger = logging.getLogger(__name__)

_DFLASH_SAMPLING_VERIFY_AVAILABLE = False
_DFLASH_CHAIN_VERIFY_BUFFERS: dict[tuple[Optional[int], int], dict[str, Any]] = {}
_DFLASH_SELECTOR_PROB_BUFFERS: dict[
    tuple[Optional[int], int, int, torch.dtype], dict[str, Any]
] = {}
_DFLASH_SPARSE_NV2_BUFFERS: dict[tuple[Optional[int], int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_DFLASH_SYNC_PACK_BUFFERS: dict[tuple[Optional[int], int], torch.Tensor] = {}
_DFLASH_VERIFY_SKIP_CUSTOM_MASK_BACKENDS = frozenset(
    {
        "FlashInferAttnBackend",
        "FlashInferMLAAttnBackend",
        "FlashAttentionBackend",
        "FlashAttnV100Backend",
        "TileLangFAV100Backend",
        "QwenSparseAttnBackend",
        "TritonAttnBackend",
        "TRTLLMHAAttnBackend",
        "TRTLLMMLABackend",
    }
)


if is_cuda() or is_musa():
    try:
        from sgl_kernel import (
            top_k_renorm_prob,
            top_p_renorm_prob,
            tree_speculative_sampling_target_only,
        )

        _DFLASH_SAMPLING_VERIFY_AVAILABLE = True
    except Exception:
        top_k_renorm_prob = None
        top_p_renorm_prob = None
        tree_speculative_sampling_target_only = None
else:
    top_k_renorm_prob = None
    top_p_renorm_prob = None
    tree_speculative_sampling_target_only = None


def is_dflash_sampling_verify_available() -> bool:
    return _DFLASH_SAMPLING_VERIFY_AVAILABLE


def resolve_dflash_prefill_refill_target(max_running_requests: int) -> int:
    """Choose how many free running-request slots DFlash waits for before refill."""
    override = envs.SGLANG_DFLASH_PREFILL_REFILL_TARGET.get()
    if override is not None:
        return override

    max_running_requests = max(0, int(max_running_requests))
    if max_running_requests < 8:
        return 1
    return min(4, max(2, (max_running_requests + 5) // 6))


def should_delay_dflash_prefill_for_batching(
    *,
    running_bs: int,
    num_allocatable_reqs: int,
    max_running_requests: int,
    prefill_refill_target: int,
) -> bool:
    if running_bs <= 0:
        return False

    target_prefill_bs = int(prefill_refill_target)
    if target_prefill_bs <= 1:
        return False

    target_prefill_bs = min(target_prefill_bs, int(max_running_requests))
    return int(num_allocatable_reqs) < target_prefill_bs


def scale_kv_cell_size_per_token_for_dflash(
    *,
    target_cell_size_per_token: int,
    target_num_layers: int,
    draft_num_layers: int,
    draft_cell_size_per_token: Optional[int] = None,
) -> int:
    """Compute bytes/token budget for combined target+draft KV pools (DFLASH).

    DFLASH runs a separate draft runner with its own KV pool. The target runner's
    token capacity must fit both pools in aggregate.

    Returns:
        Approximate per-token bytes for (target KV + draft KV), expressed as a
        scaled version of `target_cell_size_per_token`, unless an explicit
        `draft_cell_size_per_token` is provided (in which case we sum them).
    """
    if target_cell_size_per_token <= 0:
        raise ValueError(
            "target_cell_size_per_token must be positive, "
            f"got {target_cell_size_per_token}."
        )

    if draft_cell_size_per_token is not None:
        draft_cell_size_per_token = int(draft_cell_size_per_token)
        if draft_cell_size_per_token <= 0:
            raise ValueError(
                "draft_cell_size_per_token must be positive when provided, "
                f"got {draft_cell_size_per_token}."
            )
        return int(target_cell_size_per_token) + int(draft_cell_size_per_token)

    if target_num_layers <= 0 or draft_num_layers <= 0:
        return int(target_cell_size_per_token)

    total_layers = int(target_num_layers) + int(draft_num_layers)
    return (
        int(target_cell_size_per_token) * int(total_layers) + int(target_num_layers) - 1
    ) // int(target_num_layers)


def resolve_dflash_verify_mask_policy(attn_backend: Any) -> tuple[str, bool]:
    backend = attn_backend
    for _ in range(4):
        full_backend = getattr(backend, "full_attn_backend", None)
        if full_backend is None:
            break
        backend = full_backend
    backend_name = type(backend).__name__
    return backend_name, (backend_name not in _DFLASH_VERIFY_SKIP_CUSTOM_MASK_BACKENDS)


def apply_dflash_verify_logits_adjustments(
    *,
    next_token_logits: torch.Tensor,
    sampling_info: Any,
    draft_token_num: int,
) -> None:
    """Apply sampling-time logit adjustments for DFlash verify in place.

    This keeps v1 and v2 verify semantics aligned while letting overlap scheduling
    use the precomputed additive and scaling penalty tensors.  Like EAGLE verify,
    penalties are relaxed: the history at the start of the verify block is applied
    to every row in that block.
    """
    if sampling_info is None:
        return
    if next_token_logits.ndim != 2:
        raise ValueError(
            f"next_token_logits must be 2D, got shape={tuple(next_token_logits.shape)}."
        )
    if draft_token_num <= 0:
        raise ValueError(f"draft_token_num must be positive, got {draft_token_num}.")

    bs = int(sampling_info.temperatures.shape[0])
    if next_token_logits.shape[0] != bs * draft_token_num:
        raise ValueError(
            "next_token_logits row count mismatch for DFlash verify adjustments. "
            f"Expected {bs * draft_token_num}, got {next_token_logits.shape[0]}."
        )

    if sampling_info.has_custom_logit_processor:
        apply_custom_logit_processor(
            next_token_logits,
            sampling_info,
            num_tokens_in_batch=draft_token_num,
        )

    acc_additive_penalties = getattr(sampling_info, "acc_additive_penalties", None)
    acc_scaling_penalties = getattr(sampling_info, "acc_scaling_penalties", None)
    penalizer = getattr(sampling_info, "penalizer_orchestrator", None)
    vocab_mask = getattr(sampling_info, "vocab_mask", None)
    logit_bias = getattr(sampling_info, "logit_bias", None)

    logits_3d: Optional[torch.Tensor] = None

    def get_logits_3d() -> torch.Tensor:
        nonlocal logits_3d
        if logits_3d is None:
            logits_3d = next_token_logits.reshape(bs, draft_token_num, -1)
        return logits_3d

    live_penalties_applied = penalizer is not None and penalizer.is_required
    if live_penalties_applied:
        penalizer.apply(next_token_logits, repeat=draft_token_num)
    elif acc_additive_penalties is not None:
        if (
            acc_additive_penalties.device != next_token_logits.device
            or acc_additive_penalties.dtype != next_token_logits.dtype
        ):
            acc_additive_penalties = acc_additive_penalties.to(
                device=next_token_logits.device,
                dtype=next_token_logits.dtype,
            )
        get_logits_3d().add_(acc_additive_penalties[:, None, :])

    if not live_penalties_applied and acc_scaling_penalties is not None:
        if acc_scaling_penalties.device != next_token_logits.device:
            acc_scaling_penalties = acc_scaling_penalties.to(
                device=next_token_logits.device
            )
        apply_scaling_penalties(get_logits_3d(), acc_scaling_penalties[:, None, :])

    if vocab_mask is not None:
        for step in range(draft_token_num):
            sampling_info.apply_mask_func(
                logits=get_logits_3d()[:, step, :], vocab_mask=vocab_mask
            )

    if logit_bias is not None:
        if (
            logit_bias.device != next_token_logits.device
            or logit_bias.dtype != next_token_logits.dtype
        ):
            logit_bias = logit_bias.to(
                device=next_token_logits.device,
                dtype=next_token_logits.dtype,
            )
        get_logits_3d().add_(logit_bias[:, None, :])


def _min_p_renorm_prob(
    probs: torch.Tensor,
    min_ps: torch.Tensor,
) -> torch.Tensor:
    """Apply min-p filtering and return a normalized distribution."""
    thresholds = probs.amax(dim=-1) * min_ps.reshape(-1)
    filtered = probs.masked_fill(probs < thresholds[:, None], 0.0)
    return filtered / filtered.sum(dim=-1, keepdim=True).clamp_min_(
        torch.finfo(filtered.dtype).tiny
    )


def _dflash_seeded_uniform_samples(
    *,
    sampling_seed: torch.Tensor,
    sampling_positions: torch.Tensor,
    num_samples: int,
) -> torch.Tensor:
    """Generate batch-invariant DFlash coins from request seeds and positions."""
    if sampling_seed.ndim != 1 or sampling_positions.ndim != 1:
        raise ValueError("sampling_seed and sampling_positions must be 1D.")
    if sampling_seed.shape != sampling_positions.shape:
        raise ValueError(
            "sampling_seed and sampling_positions must have matching shapes."
        )
    columns = torch.arange(num_samples, dtype=torch.int64, device=sampling_seed.device)
    hashed = murmur_hash32(
        sampling_seed,
        sampling_positions.to(device=sampling_seed.device),
        columns,
    )
    # Center values in their uint32 bins so log-based sampling never sees 0 or 1.
    return (
        (hashed.to(torch.float64) + 0.5) / (float(torch.iinfo(torch.uint32).max) + 1.0)
    ).to(torch.float32)


def _get_or_create_chain_verify_buffers(
    *,
    bs: int,
    draft_token_num: int,
    device: torch.device,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    key = (device.index, int(draft_token_num))
    cached = _DFLASH_CHAIN_VERIFY_BUFFERS.get(key)
    cap_bs = 0 if cached is None else int(cached["cap_bs"])
    if cap_bs < bs:
        new_cap = max(int(bs), cap_bs * 2 if cap_bs > 0 else int(bs))
        retrieve_index = torch.arange(
            new_cap * draft_token_num, dtype=torch.int64, device=device
        ).view(new_cap, draft_token_num)
        row_next = torch.arange(
            1, draft_token_num + 1, dtype=torch.int64, device=device
        )
        row_next[-1] = -1
        retrieve_next_token = row_next.unsqueeze(0).expand(new_cap, -1).clone()
        retrieve_next_sibling = torch.full(
            (new_cap, draft_token_num), -1, dtype=torch.int64, device=device
        )
        predicts = torch.empty(
            (new_cap * draft_token_num,), dtype=torch.int32, device=device
        )
        accept_index = torch.empty(
            (new_cap, draft_token_num), dtype=torch.int32, device=device
        )
        accept_token_num = torch.empty((new_cap,), dtype=torch.int32, device=device)
        cached = {
            "cap_bs": int(new_cap),
            "retrieve_index": retrieve_index,
            "retrieve_next_token": retrieve_next_token,
            "retrieve_next_sibling": retrieve_next_sibling,
            "predicts": predicts,
            "accept_index": accept_index,
            "accept_token_num": accept_token_num,
        }
        _DFLASH_CHAIN_VERIFY_BUFFERS[key] = cached

    assert cached is not None
    retrieve_index = cached["retrieve_index"][:bs]
    retrieve_next_token = cached["retrieve_next_token"][:bs]
    retrieve_next_sibling = cached["retrieve_next_sibling"][:bs]
    predicts = cached["predicts"][: bs * draft_token_num]
    accept_index = cached["accept_index"][:bs]
    accept_token_num = cached["accept_token_num"][:bs]
    return (
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        predicts,
        accept_index,
        accept_token_num,
    )


def _get_or_create_selector_prob_buffer(
    *,
    bs: int,
    num_rows: int,
    vocab_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Reuse the selector's dense q carrier without clearing the full vocabulary."""
    key = (device.index, int(num_rows), int(vocab_size), dtype)
    cached = _DFLASH_SELECTOR_PROB_BUFFERS.get(key)
    cap_bs = 0 if cached is None else int(cached["cap_bs"])
    if cap_bs < bs:
        new_cap = max(int(bs), cap_bs * 2 if cap_bs > 0 else int(bs))
        cached = {
            "cap_bs": new_cap,
            "buffer": torch.zeros(
                (new_cap, num_rows, vocab_size), dtype=dtype, device=device
            ),
        }
        _DFLASH_SELECTOR_PROB_BUFFERS[key] = cached
    assert cached is not None
    return cached["buffer"][:bs]


def build_target_layer_ids(num_target_layers: int, num_draft_layers: int) -> List[int]:
    """Select target layer indices used to build DFlash context features.

    Args:
        num_target_layers: Number of transformer layers in the runtime target model.
        num_draft_layers: Number of layers in the DFlash draft model.

    Returns:
        A list of 0-based target layer indices of length `num_draft_layers`.

    Notes:
        - DFlash uses hidden states after each selected target layer (HF-style).
        - SGLang captures "before layer i", so the model hook will typically add +1
          when mapping to capture points.
    """
    if num_target_layers <= 0:
        raise ValueError(
            f"num_target_layers must be positive, got {num_target_layers}."
        )
    if num_draft_layers <= 0:
        raise ValueError(f"num_draft_layers must be positive, got {num_draft_layers}.")

    if num_draft_layers == 1:
        return [num_target_layers // 2]

    start = 1
    end = num_target_layers - 3
    if end < start:
        raise ValueError(
            "DFlash layer selection requires num_target_layers >= 4. "
            f"Got num_target_layers={num_target_layers}."
        )

    span = end - start
    return [
        int(round(start + (i * span) / (num_draft_layers - 1)))
        for i in range(num_draft_layers)
    ]


def get_dflash_layer_types(config: Any) -> Optional[Sequence[str]]:
    text_config = _get_text_config(config)
    layer_types = _cfg_get(text_config, "layer_types", _cfg_get(config, "layer_types"))
    if layer_types is None:
        return None
    if isinstance(layer_types, str) or not isinstance(layer_types, Sequence):
        raise ValueError(
            "DFLASH config.layer_types must be a sequence of attention type strings."
        )
    return layer_types


def get_dflash_attention_sliding_window_size(config: Any) -> Optional[int]:
    layer_types = get_dflash_layer_types(config)
    if layer_types is None or "sliding_attention" not in layer_types:
        return None

    text_config = _get_text_config(config)
    sliding_window = _cfg_get(
        text_config, "sliding_window", _cfg_get(config, "sliding_window")
    )
    if sliding_window is None:
        raise ValueError(
            "DFLASH sliding_attention layers require config.sliding_window."
        )

    # Hugging Face includes the current token in sliding_window; SGLang stores
    # only the number of tokens visible to the left.
    return int(sliding_window) - 1


def map_dflash_target_layer_ids_for_capture(
    *,
    target_model_type: Optional[str],
    draft_architectures: list[str],
    layer_ids: list[int],
) -> list[int]:
    """Map checkpoint layer-output ids to an SGLang target's capture boundary."""
    if (
        target_model_type in {"qwen3_5", "qwen3_5_text"}
        and "DFlash2DraftModel" in draft_architectures
    ):
        # Qwen3.5 captures the residual at a layer entrance.  The published
        # DFlash2 ids follow Hugging Face and name the preceding layer output.
        return [layer_id + 1 for layer_id in layer_ids]
    return layer_ids


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def _get_text_config(config: Any) -> Any:
    if config is None:
        return None
    if isinstance(config, dict):
        return config.get("text_config", config)
    text_config = getattr(config, "text_config", None)
    if text_config is not None:
        return text_config
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        try:
            resolved = get_text_config()
            if resolved is not None:
                return resolved
        except TypeError:
            pass
    return config


def _get_dflash_config(config: Any) -> dict:
    if isinstance(config, dict):
        cfg = config.get("dflash_config", None)
    else:
        cfg = getattr(config, "dflash_config", None)
    if cfg is None:
        return {}
    if isinstance(cfg, dict):
        return cfg

    try:
        return dict(cfg)
    except Exception:
        return {}


def _parse_optional_int(
    value: Any,
    *,
    field_name: str,
    min_value: Optional[int] = None,
) -> Optional[int]:
    if value is None:
        return None
    try:
        parsed = int(value)
    except Exception as e:
        raise ValueError(f"Invalid {field_name}={value!r}.") from e
    if min_value is not None and parsed < int(min_value):
        comparator = "positive" if int(min_value) == 1 else f">= {int(min_value)}"
        raise ValueError(f"{field_name} must be {comparator}, got {parsed}.")
    return parsed


@dataclass(frozen=True)
class DFlashDraftConfig:
    num_hidden_layers: Optional[int]
    num_target_layers: Optional[int]
    block_size: Optional[int]
    conv_kernel_size: int
    conv_group_size: int
    selector_rank: int
    selector_top_k: int
    output_multiplier: float
    final_logit_softcapping: Optional[float]
    target_layer_ids: Optional[List[int]]
    mask_token: str
    mask_token_id: Optional[int]

    def require_num_layers(self) -> int:
        if self.num_hidden_layers is None:
            raise ValueError(
                "DFLASH requires draft num_hidden_layers in config. "
                "Got config without num_hidden_layers."
            )
        return int(self.num_hidden_layers)

    def resolve_block_size(self, *, default: Optional[int] = None) -> Optional[int]:
        return self.block_size if self.block_size is not None else default

    def resolve_target_layer_ids(
        self,
        *,
        target_num_layers: int,
        draft_num_layers: Optional[int] = None,
    ) -> List[int]:
        target_num_layers = int(target_num_layers)
        if target_num_layers <= 0:
            raise ValueError(
                f"target_num_layers must be positive, got {target_num_layers}."
            )

        if self.target_layer_ids is None:
            if draft_num_layers is None:
                draft_num_layers = self.require_num_layers()
            return build_target_layer_ids(target_num_layers, int(draft_num_layers))

        resolved = list(self.target_layer_ids)
        if len(resolved) <= 0:
            raise ValueError(
                "DFLASH dflash_config.target_layer_ids must be non-empty. "
                f"Got len(target_layer_ids)={len(resolved)}."
            )
        for idx, val in enumerate(resolved):
            if val < 0 or val >= target_num_layers:
                raise ValueError(
                    "DFLASH target_layer_ids contains an out-of-range layer id. "
                    f"target_layer_ids[{idx}]={val}, target_num_layers={target_num_layers}."
                )
        return resolved


def parse_dflash_draft_config(*, draft_hf_config: Any) -> DFlashDraftConfig:
    """Parse and validate DFLASH draft config fields from HF config/dict."""
    dflash_cfg = _get_dflash_config(draft_hf_config)
    draft_text_config = _get_text_config(draft_hf_config)

    num_hidden_layers = _parse_optional_int(
        _cfg_get(draft_text_config, "num_hidden_layers", None),
        field_name="DFLASH draft num_hidden_layers",
        min_value=1,
    )
    raw_num_target_layers = dflash_cfg.get(
        "num_target_layers",
        _cfg_get(draft_hf_config, "num_target_layers", None),
    )
    num_target_layers = _parse_optional_int(
        raw_num_target_layers,
        field_name="DFLASH draft num_target_layers",
        min_value=1,
    )

    # Keep support for current checkpoints where block_size is top-level.
    raw_block_size = dflash_cfg.get(
        "block_size",
        _cfg_get(draft_hf_config, "block_size", None),
    )
    block_size = _parse_optional_int(
        raw_block_size,
        field_name="DFLASH block_size",
        min_value=1,
    )

    conv_kernel_size = _parse_optional_int(
        dflash_cfg.get("conv_kernel_size", 0),
        field_name="DFLASH conv_kernel_size",
        min_value=0,
    )
    conv_group_size = _parse_optional_int(
        dflash_cfg.get("conv_group_size", 0),
        field_name="DFLASH conv_group_size",
        min_value=0,
    )
    if bool(conv_kernel_size) != bool(conv_group_size):
        raise ValueError(
            "DFLASH grouped convolution needs conv_kernel_size and conv_group_size "
            f"together. Got conv_kernel_size={conv_kernel_size}, "
            f"conv_group_size={conv_group_size}."
        )

    selector_rank = _parse_optional_int(
        dflash_cfg.get("selector_rank", 0),
        field_name="DFLASH selector rank",
        min_value=0,
    )
    selector_top_k = _parse_optional_int(
        dflash_cfg.get("selector_top_k", 0),
        field_name="DFLASH selector top_k",
        min_value=0,
    )
    if bool(selector_rank) != bool(selector_top_k):
        raise ValueError(
            "DFLASH selector needs rank and top_k together. "
            f"Got rank={selector_rank}, top_k={selector_top_k}."
        )

    output_multiplier = float(dflash_cfg.get("output_multiplier", 1.0))
    if output_multiplier <= 0:
        raise ValueError("DFLASH output_multiplier must be positive.")
    softcap = float(dflash_cfg.get("final_logit_softcapping") or 0.0)
    final_logit_softcapping = softcap if softcap > 0 else None

    layer_ids = dflash_cfg.get(
        "target_layer_ids",
        _cfg_get(draft_hf_config, "target_layer_ids", None),
    )
    parsed_target_layer_ids: Optional[List[int]]
    if layer_ids is None:
        parsed_target_layer_ids = None
    else:
        if not isinstance(layer_ids, (list, tuple)):
            raise ValueError(
                "DFLASH dflash_config.target_layer_ids must be a list of ints, "
                f"got type={type(layer_ids).__name__}."
            )
        parsed_target_layer_ids = [int(x) for x in layer_ids]
        if len(parsed_target_layer_ids) <= 0:
            raise ValueError(
                "DFLASH dflash_config.target_layer_ids must be non-empty. "
                f"Got len(target_layer_ids)={len(parsed_target_layer_ids)}."
            )

    mask_token = dflash_cfg.get("mask_token", None)
    if mask_token is None:
        mask_token = DEFAULT_DFLASH_MASK_TOKEN
    if not isinstance(mask_token, str) or not mask_token:
        raise ValueError(
            "DFLASH dflash_config.mask_token must be a non-empty string, "
            f"got {mask_token!r}."
        )

    mask_token_id = dflash_cfg.get("mask_token_id", None)
    if mask_token_id is not None:
        if not isinstance(mask_token_id, Integral) or isinstance(mask_token_id, bool):
            raise ValueError(
                "DFLASH dflash_config.mask_token_id must be an integer, "
                f"got {mask_token_id!r} (type={type(mask_token_id).__name__})."
            )
        mask_token_id = int(mask_token_id)
        if mask_token_id < 0:
            raise ValueError(
                "DFLASH dflash_config.mask_token_id must be non-negative, "
                f"got {mask_token_id}."
            )

    return DFlashDraftConfig(
        num_hidden_layers=num_hidden_layers,
        num_target_layers=num_target_layers,
        block_size=block_size,
        conv_kernel_size=conv_kernel_size,
        conv_group_size=conv_group_size,
        selector_rank=selector_rank,
        selector_top_k=selector_top_k,
        output_multiplier=output_multiplier,
        final_logit_softcapping=final_logit_softcapping,
        target_layer_ids=parsed_target_layer_ids,
        mask_token=mask_token,
        mask_token_id=mask_token_id,
    )


# is_floating_point() is also true for FP8. The DFlash2 selector reads the target
# head as a plain dense matrix, so enumerate the safe storage dtypes explicitly.
_DENSE_HEAD_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def is_dense_head_weight(weight: Any) -> bool:
    return weight is not None and weight.dtype in _DENSE_HEAD_DTYPES


def can_dflash_slice_qkv_weight(qkv_proj: Any) -> Tuple[bool, str]:
    """Validate whether DFlash can slice KV weights from a fused QKV linear layer."""
    quant_method = getattr(qkv_proj, "quant_method", None)
    if not isinstance(quant_method, UnquantizedLinearMethod):
        return (
            False,
            "quantized qkv_proj is not supported for this path "
            f"(quant_method={type(quant_method).__name__})",
        )
    if not hasattr(qkv_proj, "weight"):
        return False, "qkv weight tensor is missing"
    return True, ""


def can_dflash_use_fused_qkv_proj(qkv_proj: Any) -> Tuple[bool, str]:
    """Validate whether a QKV layer is eligible for DFlash fused KV materialization."""
    eligible, reason = can_dflash_slice_qkv_weight(qkv_proj)
    if not eligible:
        return False, reason
    if getattr(qkv_proj, "bias", None) is not None:
        return False, "qkv bias is not supported for fused KV path"
    return True, ""


def compute_dflash_correct_drafts_and_bonus(
    *,
    candidates: torch.Tensor,
    target_predict: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute DFlash accept lengths and bonus tokens (greedy verify rule).

    Args:
        candidates: Token ids proposed by the DFlash draft, including the current token.
            Shape: [bs, block_size]. candidates[:, 0] is the current token.
        target_predict: Token ids predicted by the target model for each position in the block.
            Shape: [bs, block_size]. target_predict[:, t] corresponds to argmax at position t.

    Returns:
        correct_len: int32 tensor [bs], number of accepted *draft* tokens (excluding current token and bonus token).
        bonus: int64 tensor [bs], the target-predicted token at index correct_len (the "bonus" token to append).

    Notes:
        Matches the reference implementation rule:
          accept while candidates[:, 1:] == target_predict[:, :-1] consecutively.
    """
    if candidates.ndim != 2:
        raise ValueError(f"candidates must be 2D, got shape={tuple(candidates.shape)}")
    if target_predict.shape != candidates.shape:
        raise ValueError(
            "target_predict must have the same shape as candidates. "
            f"candidates.shape={tuple(candidates.shape)}, target_predict.shape={tuple(target_predict.shape)}"
        )

    bs, block_size = candidates.shape
    if bs <= 0:
        raise ValueError(f"batch size must be positive, got {bs}.")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}.")

    matches = candidates[:, 1:] == target_predict[:, :-1]
    correct_len = matches.to(torch.int32).cumprod(dim=1).sum(dim=1)
    bonus = target_predict[torch.arange(bs, device=target_predict.device), correct_len]
    return correct_len, bonus.to(torch.int64)


def compute_dflash_sampling_correct_drafts_and_bonus(
    *,
    candidates: torch.Tensor,
    next_token_logits: torch.Tensor,
    sampling_info: Any,
    max_top_k: Optional[int] = None,
    uniform_top_k_value: Optional[int] = None,
    threshold_single: Optional[float] = None,
    threshold_acc: Optional[float] = None,
    uniform_samples: Optional[torch.Tensor] = None,
    uniform_samples_for_final_sampling: Optional[torch.Tensor] = None,
    sampling_positions: Optional[torch.Tensor] = None,
    use_sparse_topk: bool = True,
    selector_candidate_ids: Optional[torch.Tensor] = None,
    selector_q_rows: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute DFlash accept lengths and bonus tokens for non-greedy sampling.

    Plain DFlash uses a zero draft distribution (target-only verification).
    DFlash2 supplies the selector's sparse candidate distribution so rejection
    sampling remains lossless for its sampled candidate path.
    """
    if not _DFLASH_SAMPLING_VERIFY_AVAILABLE:
        raise RuntimeError(
            "DFLASH non-greedy verification is unavailable on this build/device."
        )
    if candidates.ndim != 2:
        raise ValueError(f"candidates must be 2D, got shape={tuple(candidates.shape)}")
    if next_token_logits.ndim != 2:
        raise ValueError(
            f"next_token_logits must be 2D, got shape={tuple(next_token_logits.shape)}."
        )

    bs, draft_token_num = candidates.shape
    if bs <= 0:
        raise ValueError(f"batch size must be positive, got {bs}.")
    if draft_token_num <= 0:
        raise ValueError(f"draft_token_num must be positive, got {draft_token_num}.")
    if next_token_logits.shape[0] != bs * draft_token_num:
        raise ValueError(
            "next_token_logits row count mismatch. "
            f"Expected {bs * draft_token_num}, got {next_token_logits.shape[0]}."
        )
    if candidates.device != next_token_logits.device:
        raise ValueError(
            "candidates and next_token_logits must be on the same device, "
            f"got {candidates.device} and {next_token_logits.device}."
        )
    if (selector_candidate_ids is None) != (selector_q_rows is None):
        raise ValueError(
            "DFlash2 selector_candidate_ids and selector_q_rows must be provided together."
        )
    if selector_candidate_ids is not None:
        expected_prefix = (bs, draft_token_num - 1)
        if (
            selector_candidate_ids.ndim != 3
            or tuple(selector_candidate_ids.shape[:2]) != expected_prefix
        ):
            raise ValueError(
                "DFlash2 selector candidate shape mismatch. "
                f"Expected [bs, {draft_token_num - 1}, top_k], got "
                f"{tuple(selector_candidate_ids.shape)}."
            )
        if selector_q_rows.shape != selector_candidate_ids.shape:
            raise ValueError(
                "DFlash2 selector probability shape mismatch: "
                f"ids={tuple(selector_candidate_ids.shape)}, "
                f"q={tuple(selector_q_rows.shape)}."
            )

    if threshold_single is None:
        from sglang.srt.server_args import get_global_server_args

        threshold_single = get_global_server_args().speculative_accept_threshold_single
    if threshold_acc is None:
        from sglang.srt.server_args import get_global_server_args

        threshold_acc = get_global_server_args().speculative_accept_threshold_acc
    threshold_single = float(threshold_single)
    threshold_acc = max(float(threshold_acc), 1e-9)

    device = next_token_logits.device

    sampling_seed = getattr(sampling_info, "sampling_seed", None)
    seeded_uniform_samples = None
    if sampling_seed is not None and (
        uniform_samples is None or uniform_samples_for_final_sampling is None
    ):
        if sampling_positions is None:
            raise ValueError(
                "sampling_positions is required when deterministic sampling is enabled."
            )
        seeded_uniform_samples = _dflash_seeded_uniform_samples(
            sampling_seed=sampling_seed.to(device=device),
            sampling_positions=sampling_positions.to(device=device),
            num_samples=draft_token_num + 1,
        )

    if uniform_samples is None:
        uniform_samples = (
            seeded_uniform_samples[:, :draft_token_num]
            if seeded_uniform_samples is not None
            else torch.rand((bs, draft_token_num), dtype=torch.float32, device=device)
        )
    else:
        if uniform_samples.shape != (bs, draft_token_num):
            raise ValueError(
                "uniform_samples shape mismatch. "
                f"Expected {(bs, draft_token_num)}, got {tuple(uniform_samples.shape)}."
            )
        uniform_samples = uniform_samples.to(device=device, dtype=torch.float32)

    if uniform_samples_for_final_sampling is None:
        uniform_samples_for_final_sampling = (
            seeded_uniform_samples[:, draft_token_num]
            if seeded_uniform_samples is not None
            else torch.rand((bs,), dtype=torch.float32, device=device)
        )
    else:
        if uniform_samples_for_final_sampling.shape != (bs,):
            raise ValueError(
                "uniform_samples_for_final_sampling shape mismatch. "
                f"Expected {(bs,)}, got {tuple(uniform_samples_for_final_sampling.shape)}."
            )
        uniform_samples_for_final_sampling = uniform_samples_for_final_sampling.to(
            device=device,
            dtype=torch.float32,
        )

    need_top_k = bool(getattr(sampling_info, "need_top_k_sampling", True))
    need_top_p = bool(getattr(sampling_info, "need_top_p_sampling", False))
    need_min_p = bool(getattr(sampling_info, "need_min_p_sampling", False))
    # Build target distribution once over all verify rows.
    expanded_temperature = torch.repeat_interleave(
        sampling_info.temperatures, draft_token_num, dim=0
    )
    scaled_logits = next_token_logits / expanded_temperature
    sparse_topk_applied = False

    if use_sparse_topk and need_top_k:
        repeated_top_ks = torch.repeat_interleave(
            sampling_info.top_ks, draft_token_num, dim=0
        ).to(dtype=torch.int64)
        vocab_size = int(scaled_logits.shape[-1])
        repeated_top_ks.clamp_(min=1, max=vocab_size)
        if max_top_k is None:
            max_top_k = int(repeated_top_ks.max().item())
        else:
            max_top_k = int(max_top_k)
        if max_top_k < 1:
            max_top_k = 1
        elif max_top_k > vocab_size:
            max_top_k = vocab_size

        # Sparse exact path for top-k/top-p (top-k-first semantics), then scatter to dense.
        if 0 < max_top_k < vocab_size:
            topk_logits, topk_indices = torch.topk(scaled_logits, k=max_top_k, dim=-1)
            if uniform_top_k_value is None or int(uniform_top_k_value) != max_top_k:
                ranks = torch.arange(max_top_k, device=device, dtype=torch.int64)[
                    None, :
                ]
                valid = ranks < repeated_top_ks.unsqueeze(1)
                topk_logits = topk_logits.masked_fill(~valid, float("-inf"))

            topk_probs = F.softmax(topk_logits, dim=-1)
            if need_top_p:
                repeated_top_ps = torch.repeat_interleave(
                    sampling_info.top_ps, draft_token_num, dim=0
                )
                topk_probs = top_p_renorm_prob(topk_probs, repeated_top_ps)
            if need_min_p:
                repeated_min_ps = torch.repeat_interleave(
                    sampling_info.min_ps, draft_token_num, dim=0
                )
                topk_probs = _min_p_renorm_prob(topk_probs, repeated_min_ps)

            if (
                selector_candidate_ids is not None
                and max_top_k <= 128
                and int(selector_candidate_ids.shape[-1]) <= 64
            ):
                candidates_i64 = (
                    candidates
                    if candidates.dtype == torch.int64
                    else candidates.to(torch.int64)
                )
                return sparse_chain_speculative_sampling_triton(
                    candidates=candidates_i64,
                    uniform_samples=uniform_samples[:, :-1].contiguous(),
                    uniform_samples_for_final_sampling=uniform_samples_for_final_sampling,
                    target_ids=topk_indices.view(bs, draft_token_num, max_top_k),
                    target_probs=topk_probs.view(bs, draft_token_num, max_top_k),
                    draft_ids=selector_candidate_ids.to(device=device, dtype=torch.int64),
                    draft_probs=selector_q_rows.to(device=device, dtype=torch.float32),
                )
            target_probs = torch.zeros_like(scaled_logits, dtype=topk_probs.dtype)
            target_probs.scatter_(1, topk_indices, topk_probs)
            sparse_topk_applied = True

    if not sparse_topk_applied:
        target_probs = F.softmax(scaled_logits, dim=-1)
        if need_top_k:
            target_probs = top_k_renorm_prob(
                target_probs,
                torch.repeat_interleave(sampling_info.top_ks, draft_token_num, dim=0),
            )
        if need_top_p:
            target_probs = top_p_renorm_prob(
                target_probs,
                torch.repeat_interleave(sampling_info.top_ps, draft_token_num, dim=0),
            )
        if need_min_p:
            target_probs = _min_p_renorm_prob(
                target_probs,
                torch.repeat_interleave(sampling_info.min_ps, draft_token_num, dim=0),
            )
    target_probs = target_probs.view(bs, draft_token_num, -1).contiguous()
    selector_ids_i64 = None
    if selector_candidate_ids is not None:
        selector_ids_i64 = selector_candidate_ids.to(device=device, dtype=torch.int64)
        draft_probs = _get_or_create_selector_prob_buffer(
            bs=bs,
            num_rows=draft_token_num - 1,
            vocab_size=target_probs.shape[-1],
            dtype=target_probs.dtype,
            device=device,
        )
        draft_probs.scatter_(
            -1,
            selector_ids_i64,
            selector_q_rows.to(device=device, dtype=draft_probs.dtype),
        )
    else:
        draft_probs = torch.zeros_like(target_probs)

    (
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        predicts,
        accept_index,
        accept_token_num,
    ) = _get_or_create_chain_verify_buffers(
        bs=bs,
        draft_token_num=draft_token_num,
        device=device,
    )
    candidates_i64 = (
        candidates if candidates.dtype == torch.int64 else candidates.to(torch.int64)
    )
    if selector_candidate_ids is not None:
        assert selector_ids_i64 is not None
        try:
            chain_speculative_sampling_triton(
                predicts=predicts,
                accept_index=accept_index,
                accept_token_num=accept_token_num,
                candidates=candidates_i64,
                retrieve_index=retrieve_index,
                uniform_samples=uniform_samples[:, :-1].contiguous(),
                uniform_samples_for_final_sampling=uniform_samples_for_final_sampling,
                target_probs=target_probs,
                draft_probs=draft_probs,
            )
        finally:
            # Only top-k entries are ever nonzero. Clearing those entries after
            # the verifier avoids a full [batch, gamma, vocab] memset per step.
            draft_probs.scatter_(-1, selector_ids_i64, 0.0)
    else:
        tree_speculative_sampling_target_only(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_token_num,
            candidates=candidates_i64,
            # kwarg LHS retained as `retrive_*` to match sgl_kernel op schema.
            retrive_index=retrieve_index,
            retrive_next_token=retrieve_next_token,
            retrive_next_sibling=retrieve_next_sibling,
            uniform_samples=uniform_samples,
            uniform_samples_for_final_sampling=uniform_samples_for_final_sampling,
            target_probs=target_probs,
            draft_probs=draft_probs,
            threshold_single=threshold_single,
            threshold_acc=threshold_acc,
            deterministic=True,
        )

    # Do not silently turn stale or corrupt kernel output into a valid commit.
    # The clamp keeps the subsequent gather memory-safe while the async assert
    # makes any invariant violation fail the request.
    valid_accept_len = (accept_token_num >= 0) & (accept_token_num < draft_token_num)
    torch._assert_async(
        valid_accept_len.all(),
        "DFLASH sampling kernel returned an invalid accepted-token count.",
    )
    correct_len = accept_token_num.clamp(min=0, max=draft_token_num - 1)
    row_ids = torch.arange(bs, dtype=torch.long, device=device)
    accept_pos = accept_index[row_ids, correct_len.to(torch.long)].to(torch.long)
    bonus = predicts[accept_pos].to(torch.int64)
    return correct_len, bonus


def compute_dflash_sparse_tp_sampling_correct_drafts_and_bonus(
    *,
    candidates: torch.Tensor,
    local_logits: torch.Tensor,
    valid_vocab_cols: int,
    shard_vocab_start: int,
    sampling_info: Any,
    max_top_k: int,
    uniform_top_k_value: Optional[int],
    sampling_positions: Optional[torch.Tensor],
    selector_candidate_ids: torch.Tensor,
    selector_q_rows: torch.Tensor,
    tp_group: Any,
    final_logit_softcapping: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Distributed sparse top-k + sparse speculative sampling without full-vocab AllGather.

    When all batch requests have 1 <= top_k <= 128 and no full-vocab logit
    penalties/masks/biases are active, each TP rank extracts only its local top-k
    from rank-local FP16 logits [M, V_shard], gathers the tiny [4, M, 2*k] payload
    over NVLink P2P, computes softmax/top-p/min-p on k entries, and verifies via
    `sparse_chain_speculative_sampling_triton` — eliminating the full-vocab AllGather,
    full-vocab FP32 cast, full-vocab topk, and 248K-element rejection scan.
    """
    bs, draft_token_num = candidates.shape
    device = local_logits.device
    k = int(max_top_k)
    m_rows = bs * draft_token_num

    sampling_seed = getattr(sampling_info, "sampling_seed", None)
    if sampling_seed is not None:
        if sampling_positions is None:
            raise ValueError(
                "sampling_positions is required when deterministic sampling is enabled."
            )
        seeded = _dflash_seeded_uniform_samples(
            sampling_seed=sampling_seed.to(device=device),
            sampling_positions=sampling_positions.to(device=device),
            num_samples=draft_token_num + 1,
        )
        uniform_samples = seeded[:, : draft_token_num - 1].contiguous()
        uniform_final = seeded[:, draft_token_num].contiguous()
    else:
        uniform_samples = torch.rand(
            (bs, draft_token_num - 1), dtype=torch.float32, device=device
        )
        uniform_final = torch.rand((bs,), dtype=torch.float32, device=device)

    local_slice = local_logits[:, :valid_vocab_cols]
    vals, ids = torch.topk(local_slice, k=k, dim=-1)

    tp_size = int(tp_group.world_size)
    if tp_size == 1:
        topk_vals = vals.float()
        topk_ids = ids.to(torch.int64) + int(shard_vocab_start)
    else:
        gathered_done = False
        if tp_size == 4 and vals.is_cuda:
            from sglang.jit_kernel import sm70_nv2_p2p as _nv2

            if _nv2.is_initialized():
                bkey = (device.index, m_rows, k)
                bufs = _DFLASH_SPARSE_NV2_BUFFERS.get(bkey)
                if bufs is None:
                    packed = torch.empty((m_rows, 2 * k), dtype=torch.int32, device=device)
                    gathered_f16 = torch.empty(
                        (4, m_rows, 4 * k), dtype=torch.float16, device=device
                    )
                    _DFLASH_SPARSE_NV2_BUFFERS[bkey] = (packed, gathered_f16)
                else:
                    packed, gathered_f16 = bufs
                packed[:, :k].copy_(vals.float().view(torch.int32))
                packed[:, k:].copy_(ids.to(torch.int32).add_(int(shard_vocab_start)))
                packed_f16 = packed.view(torch.float16)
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
                    topk_vals, sel = torch.topk(gathered_vals, k=k, dim=-1)
                    topk_ids = torch.gather(gathered_ids, -1, sel).to(torch.int64)
                    gathered_done = True
        if not gathered_done:
            global_ids = ids.to(torch.int64) + int(shard_vocab_start)
            gathered_vals = tp_group.all_gather(vals.float(), dim=-1)
            gathered_ids = tp_group.all_gather(global_ids, dim=-1)
            topk_vals, sel = torch.topk(gathered_vals, k=k, dim=-1)
            topk_ids = torch.gather(gathered_ids, -1, sel)

    if final_logit_softcapping is not None and float(final_logit_softcapping) > 0.0:
        _cap = float(final_logit_softcapping)
        topk_vals = topk_vals.div(_cap).tanh().mul(_cap)

    expanded_temperature = torch.repeat_interleave(
        sampling_info.temperatures, draft_token_num, dim=0
    )
    topk_logits = topk_vals / expanded_temperature
    if uniform_top_k_value is None or int(uniform_top_k_value) != k:
        repeated_top_ks = torch.repeat_interleave(
            sampling_info.top_ks, draft_token_num, dim=0
        ).to(dtype=torch.int64)
        repeated_top_ks.clamp_(min=1, max=k)
        ranks = torch.arange(k, device=device, dtype=torch.int64)[None, :]
        topk_logits = topk_logits.masked_fill(
            ~(ranks < repeated_top_ks.unsqueeze(1)), float("-inf")
        )

    topk_probs = F.softmax(topk_logits, dim=-1)
    if bool(getattr(sampling_info, "need_top_p_sampling", False)):
        repeated_top_ps = torch.repeat_interleave(
            sampling_info.top_ps, draft_token_num, dim=0
        )
        topk_probs = top_p_renorm_prob(topk_probs, repeated_top_ps)
    if bool(getattr(sampling_info, "need_min_p_sampling", False)):
        repeated_min_ps = torch.repeat_interleave(
            sampling_info.min_ps, draft_token_num, dim=0
        )
        topk_probs = _min_p_renorm_prob(topk_probs, repeated_min_ps)

    candidates_i64 = (
        candidates if candidates.dtype == torch.int64 else candidates.to(torch.int64)
    )
    return sparse_chain_speculative_sampling_triton(
        candidates=candidates_i64,
        uniform_samples=uniform_samples,
        uniform_samples_for_final_sampling=uniform_final,
        target_ids=topk_ids.view(bs, draft_token_num, k),
        target_probs=topk_probs.view(bs, draft_token_num, k),
        draft_ids=selector_candidate_ids.to(device=device, dtype=torch.int64),
        draft_probs=selector_q_rows.to(device=device, dtype=torch.float32),
    )


def synchronize_dflash_sampling_results(
    *,
    correct_len: torch.Tensor,
    bonus: torch.Tensor,
    tp_group: Any,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Make non-greedy DFlash verification deterministic across TP ranks.

    Each TP scheduler must commit the same number of tokens and the same bonus
    token.  Sampling locally on every rank is unsafe because RNG state and tiny
    floating-point differences can produce different decisions.  Rank 0 is the
    canonical sampler, matching the synchronization used by EAGLE verification.
    """
    world_size = int(tp_group.world_size)
    if world_size > 1:
        if world_size == 4 and correct_len.is_cuda and bonus.is_cuda:
            from sglang.jit_kernel import sm70_nv2_p2p as _nv2

            if _nv2.is_initialized():
                bs = int(correct_len.numel())
                skey = (correct_len.device.index, bs)
                packed = _DFLASH_SYNC_PACK_BUFFERS.get(skey)
                if packed is None:
                    packed = torch.empty((2 * bs,), dtype=torch.int64, device=correct_len.device)
                    _DFLASH_SYNC_PACK_BUFFERS[skey] = packed
                packed[:bs].copy_(correct_len.to(torch.int64))
                packed[bs:].copy_(bonus.to(torch.int64))
                if _nv2.can_broadcast_rank0(packed):
                    _nv2.broadcast_rank0_inplace(packed)
                    correct_len.copy_(packed[:bs].to(correct_len.dtype))
                    bonus.copy_(packed[bs:].to(bonus.dtype))
                    return correct_len, bonus
        tp_group.broadcast(correct_len, src=0)
        tp_group.broadcast(bonus, src=0)
    return correct_len, bonus


def validate_dflash_request(req: Req, enable_overlap: bool) -> Optional[str]:
    if req.return_logprob:
        return "DFLASH speculative decoding does not support return_logprob yet."

    if enable_overlap and req.return_hidden_states:
        return "DFLASH speculative decoding does not support return_hidden_states yet."

    if (
        req.sampling_params.json_schema is not None
        or req.sampling_params.regex is not None
        or req.sampling_params.ebnf is not None
        or req.sampling_params.structural_tag is not None
    ):
        return (
            "DFLASH speculative decoding does not support "
            "grammar-constrained decoding yet."
        )

    return None
