# Copyright 2026 SGLang-V100 Contributors
# Licensed under the Apache License, Version 2.0 (the "License");
"""Configuration classes for Mistral 5 / NemoChonk (MistralLarge5 & MTP)."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from typing import Any, List, Optional

from transformers import PretrainedConfig

from sglang.srt.configs.mamba_utils import (
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
    mamba2_state_dtype,
)

_HYBRID_MIXER_SYMBOLS: dict[str, str] = {
    "M": "linear_attention",
    "*": "full_attention",
}
_HYBRID_FFN_SYMBOLS: dict[str, str] = {
    "-": "dense",
    "E": "moe",
}


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[str]]:
    """Split a hybrid sublayer pattern into blocks of one mixer + optional FFN."""
    mixers: list[str] = []
    ffns: list[str] = []
    for idx, symbol in enumerate(pattern):
        if symbol in _HYBRID_MIXER_SYMBOLS:
            mixers.append(_HYBRID_MIXER_SYMBOLS[symbol])
            ffns.append("none")
        elif symbol in _HYBRID_FFN_SYMBOLS and ffns and ffns[-1] == "none":
            ffns[-1] = _HYBRID_FFN_SYMBOLS[symbol]
        else:
            raise ValueError(
                f"Unexpected {symbol!r} at position {idx} of hybrid_layer_pattern {pattern!r}"
            )
    return mixers, ffns


def blocks_of_sublayers(pattern: str) -> list[int]:
    """Map each sublayer index in `pattern` to its fused decoder block index."""
    blocks: list[int] = []
    block = -1
    for symbol in pattern:
        if symbol in _HYBRID_MIXER_SYMBOLS:
            block += 1
        blocks.append(block)
    return blocks


@dataclass(frozen=True)
class MistralLarge5LayerSpec:
    layer_idx: int
    mixer_type: str  # "linear_attention" or "full_attention"
    ffn_type: str  # "none", "dense", or "moe"
    use_sparse: bool
    has_indexer: bool

    @property
    def is_linear_attention(self) -> bool:
        return self.mixer_type == "linear_attention"

    @property
    def is_moe(self) -> bool:
        return self.ffn_type == "moe"

    @property
    def has_ffn(self) -> bool:
        return self.ffn_type != "none"


def get_ml5_layer_specs(config: PretrainedConfig) -> list[MistralLarge5LayerSpec]:
    num_layers = int(config.num_hidden_layers)
    layer_types = getattr(config, "layer_types", None)
    ffn_layer_types = getattr(config, "ffn_layer_types", None)
    if layer_types is None or ffn_layer_types is None:
        pattern = getattr(config, "hybrid_layer_pattern", None)
        if pattern is None:
            raise ValueError(
                "MistralLarge5Config requires hybrid_layer_pattern or layer_types/ffn_layer_types"
            )
        layer_types, ffn_layer_types = parse_hybrid_layer_pattern(pattern)
    assert len(layer_types) == num_layers and len(ffn_layer_types) == num_layers
    use_dsa = getattr(config, "index_topk", None) is not None
    index_topk_pattern = getattr(config, "index_topk_pattern", None)

    specs: list[MistralLarge5LayerSpec] = []
    for i in range(num_layers):
        mixer = layer_types[i]
        if not use_dsa or mixer != "full_attention":
            is_sparse = False
            has_indexer = False
        elif index_topk_pattern is not None:
            mode = index_topk_pattern[i]
            is_sparse = mode in ("F", "S")
            has_indexer = mode == "F"
        else:
            is_sparse = True
            has_indexer = True
        specs.append(
            MistralLarge5LayerSpec(
                layer_idx=i,
                mixer_type=mixer,
                ffn_type=ffn_layer_types[i],
                use_sparse=is_sparse,
                has_indexer=has_indexer,
            )
        )
    return specs


class MistralLarge5Config(PretrainedConfig):
    """Configuration for Mistral 5 / NemoChonk hybrid GDP + DSA + LatentMoE models."""

    model_type = "mistral_large5"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 262144,
        hidden_size: int = 3072,
        intermediate_size: int = 12288,
        num_hidden_layers: int = 40,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 1,
        head_dim: int = 256,
        hidden_act: str = "clamped_relu2",
        activation_tanh_clamp_scale: float = 16.0,
        max_position_embeddings: int = 1048576,
        rms_norm_eps: float = 1e-5,
        tie_word_embeddings: bool = False,
        rope_theta: float = 10000.0,
        nope: str = "nope",
        hybrid_layer_pattern: Optional[str] = None,
        layer_types: Optional[List[str]] = None,
        ffn_layer_types: Optional[List[str]] = None,
        # GDP linear attention
        linear_attention_type: str = "gdp",
        linear_num_key_heads: int = 24,
        linear_num_value_heads: int = 24,
        linear_key_head_dim: int = 128,
        linear_value_head_dim: int = 64,
        linear_conv_kernel_dim: int = 4,
        linear_num_householder: int = 3,
        linear_decay_lower_bound: Optional[float] = None,
        # Wide residual
        num_residual_streams: int = 3,
        wide_residual_max_forget: float = 0.1,
        residual_in_fp32: bool = False,
        # Latent shortcut MoE
        n_routed_experts: int = 512,
        num_experts_per_tok: int = 10,
        moe_intermediate_size: int = 4096,
        moe_latent_size: int = 768,
        n_shared_experts: int = 1,
        routed_scaling_factor: float = 3.16,
        n_group: int = 1,
        topk_group: int = 1,
        use_load_balancing_bias: bool = True,
        router_bias_space: str = "score",
        scoring_func: str = "sigmoid",
        norm_topk_prob: bool = True,
        latent_moe_shortcut: bool = True,
        packed_mxfp4_routed_experts: bool = True,
        # DSA sparse attention
        index_topk: Optional[int] = 2048,
        index_n_heads: int = 4,
        index_kv_heads: int = 1,
        index_head_dim: int = 128,
        indexer_norm_eps: float = 1e-6,
        dsa_fp8_indexer: bool = True,
        dsa_fp8_kv_cache: bool = True,
        dsa_fp8_indexer_q_amax_floor: float = 1e-10,
        dsa_fp8_indexer_k_amax_floor: float = 1e-10,
        index_topk_pattern: Optional[List[str]] = None,
        # Output & MTP
        unemb_logits_in_fp32: bool = True,
        mtp_config: Optional[dict[str, Any]] = None,
        mamba_ssm_dtype: str = "float32",
        **kwargs,
    ):
        if hybrid_layer_pattern is not None and (
            layer_types is None or ffn_layer_types is None
        ):
            layer_types, ffn_layer_types = parse_hybrid_layer_pattern(
                hybrid_layer_pattern
            )
            num_hidden_layers = len(layer_types)

        kwargs.setdefault("torch_dtype", "float16")
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.head_dim = int(head_dim)
        self.hidden_act = hidden_act
        self.activation_tanh_clamp_scale = float(activation_tanh_clamp_scale)
        self.max_position_embeddings = int(max_position_embeddings)
        self.rms_norm_eps = float(rms_norm_eps)
        self.rope_theta = float(rope_theta)
        self.nope = nope
        self.hybrid_layer_pattern = hybrid_layer_pattern
        self.layer_types = layer_types or ["linear_attention"] * self.num_hidden_layers
        self.ffn_layer_types = ffn_layer_types or ["none"] * self.num_hidden_layers

        self.linear_attention_type = linear_attention_type
        self.linear_num_key_heads = int(linear_num_key_heads)
        self.linear_num_value_heads = int(linear_num_value_heads)
        self.linear_key_head_dim = int(linear_key_head_dim)
        self.linear_value_head_dim = int(linear_value_head_dim)
        self.linear_conv_kernel_dim = int(linear_conv_kernel_dim)
        self.linear_num_householder = int(linear_num_householder)
        self.linear_decay_lower_bound = linear_decay_lower_bound

        self.num_residual_streams = int(num_residual_streams)
        self.wide_residual_max_forget = float(wide_residual_max_forget)
        self.residual_in_fp32 = bool(residual_in_fp32)

        self.n_routed_experts = int(n_routed_experts)
        self.num_experts = int(n_routed_experts)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.moe_intermediate_size = int(moe_intermediate_size)
        self.moe_latent_size = int(moe_latent_size)
        self.n_shared_experts = int(n_shared_experts)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.n_group = int(n_group)
        self.topk_group = int(topk_group)
        self.use_load_balancing_bias = bool(use_load_balancing_bias)
        self.router_bias_space = str(router_bias_space)
        self.scoring_func = str(scoring_func)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.latent_moe_shortcut = bool(latent_moe_shortcut)
        self.packed_mxfp4_routed_experts = bool(packed_mxfp4_routed_experts)

        self.index_topk = None if index_topk is None else int(index_topk)
        self.index_n_heads = int(index_n_heads)
        self.index_kv_heads = int(index_kv_heads)
        self.index_head_dim = int(index_head_dim)
        self.indexer_norm_eps = float(indexer_norm_eps)
        self.dsa_fp8_indexer = bool(dsa_fp8_indexer)
        self.dsa_fp8_kv_cache = bool(dsa_fp8_kv_cache)
        self.dsa_fp8_indexer_q_amax_floor = float(dsa_fp8_indexer_q_amax_floor)
        self.dsa_fp8_indexer_k_amax_floor = float(dsa_fp8_indexer_k_amax_floor)
        self.index_topk_pattern = index_topk_pattern

        self.unemb_logits_in_fp32 = bool(unemb_logits_in_fp32)
        self.mtp_config = mtp_config
        self.mamba_ssm_dtype = mamba_ssm_dtype
        # Keep GDP SSM state in FP32 by default on SM70 (tiny: 192KB/layer/seq)
        self.force_fp32_ssm_state = os.environ.get("SGLANG_NEMOCHONK_FP16_SSM", "0") != "1"

        # Compatibility aliases for SGLang hybrid/MTP infrastructure
        self.num_nextn_predict_layers = (
            int(mtp_config.get("depth", 3)) if isinstance(mtp_config, dict) else 0
        )

    @property
    def layers_block_type(self) -> List[str]:
        return [
            "attention" if lt == "full_attention" else "linear_attention"
            for lt in self.layer_types
        ]

    @property
    def full_attention_layer_ids(self) -> List[int]:
        return [
            i for i, lt in enumerate(self.layer_types) if lt == "full_attention"
        ]

    @property
    def linear_layer_ids(self) -> List[int]:
        return [
            i for i, lt in enumerate(self.layer_types) if lt == "linear_attention"
        ]

    @property
    def mamba2_cache_params(self) -> Mamba2CacheParams:
        """Exact GDP conv & recurrent state shapes for SGLang MambaPool.

        GDP conv runs over [q (K_h*D_k), k (K_h*H_hh*D_k), v (V_h*H_hh*D_v)]:
          conv_dim = K_h*D_k*(1 + H_hh) + V_h*H_hh*D_v
        With Mamba2StateShape.create:
          intermediate_size = V_h * D_v * H_hh
          n_groups = K_h * (1 + H_hh) // 2   (note 1 + 3 = 4 is even)
          conv_dim = intermediate_size + 2 * n_groups * D_k
        Temporal state shape per rank:
          (V_h // tp, D_v, D_k)
        """
        from sglang.srt.layers.dp_attention import get_attention_tp_size

        hh = self.linear_num_householder
        assert (1 + hh) % 2 == 0, f"GDP requires even 1+num_householder, got {hh}"
        shape = Mamba2StateShape.create(
            tp_world_size=get_attention_tp_size(),
            intermediate_size=self.linear_num_value_heads * self.linear_value_head_dim * hh,
            n_groups=self.linear_num_key_heads * (1 + hh) // 2,
            num_heads=self.linear_num_value_heads,
            head_dim=self.linear_value_head_dim,
            state_size=self.linear_key_head_dim,
            conv_kernel=self.linear_conv_kernel_dim,
        )
        return Mamba2CacheParams(
            shape=shape,
            layers=self.linear_layer_ids,
            dtype=mamba2_state_dtype(self),
        )

    def get_text_config(self, decoder: bool = False) -> "MistralLarge5Config":
        return self


class MistralLarge5MTPConfig(MistralLarge5Config):
    """Configuration for Mistral 5 / NemoChonk built-in sequential MTP-3 draft model."""

    model_type = "mistral_large5_mtp"

    @classmethod
    def from_target(cls, target_config: MistralLarge5Config) -> "MistralLarge5MTPConfig":
        base = target_config.get_text_config()
        mtp = base.mtp_config or {}
        n_layers = int(mtp.get("n_layers", 1))
        depth = int(mtp.get("depth", 3))
        is_moe = bool(mtp.get("is_moe", True))
        norm_strategy = str(mtp.get("norm_strategy", "megatron"))
        shortcut_moe = bool(mtp.get("shortcut_moe", True))

        d = copy.deepcopy(base.to_dict())
        d.pop("mtp_config", None)
        d.pop("hybrid_layer_pattern", None)
        d["model_type"] = cls.model_type
        d["architectures"] = ["MistralLarge5MTP"]
        d["num_hidden_layers"] = n_layers
        d["layer_types"] = ["full_attention"] * n_layers
        d["ffn_layer_types"] = ["moe" if is_moe else "dense"] * n_layers
        d["num_residual_streams"] = 1
        d["latent_moe_shortcut"] = shortcut_moe
        d["mtp_norm_strategy"] = norm_strategy
        d["mtp_depth"] = depth

        dsa = mtp.get("dsa")
        if isinstance(dsa, dict) and dsa.get("topk"):
            d["index_topk"] = int(dsa["topk"])
            d["index_n_heads"] = int(dsa["n_heads"])
            d["index_kv_heads"] = 1
            d["index_head_dim"] = int(dsa["head_dim"])
            d["indexer_norm_eps"] = float(dsa.get("norm_eps", 1e-6))
            d["dsa_fp8_indexer"] = bool(dsa.get("fp8_indexer", True))
            d["dsa_fp8_kv_cache"] = bool(dsa.get("fp8_kv_cache", False))
            d["index_topk_pattern"] = ["F"] * n_layers
        else:
            d["index_topk"] = None
            d["index_topk_pattern"] = ["D"] * n_layers

        return cls.from_dict(d)
