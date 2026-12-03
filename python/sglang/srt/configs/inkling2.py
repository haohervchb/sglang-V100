from __future__ import annotations

from typing import Any, Optional, TypedDict

from transformers import CONFIG_MAPPING, PretrainedConfig

INKLING2_ARCHS = (
    "Inkling2ForConditionalGeneration",
    "Inkling2LoopForConditionalGeneration",
)


class Inkling2LoopConfig(TypedDict):
    core_start: int
    core_end: int
    num_passes: int
    gate_rank: int
    is_varloop: bool


class Inkling2ModelConfig(PretrainedConfig):
    model_type = "inkling2_loop_text"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        *,
        vocab_size: int = 201024,
        unpadded_vocab_size: Optional[int] = None,
        hidden_size: int = 2304,
        intermediate_size: int = 1152,
        num_hidden_layers: int = 24,
        num_attention_heads: int = 24,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        d_rel: int = 16,
        rel_extent: int = 1024,
        local_layer_ids: Optional[list[int]] = None,
        sliding_window_size: int = 1024,
        swa_num_attention_heads: Optional[int] = None,
        swa_num_key_value_heads: Optional[int] = None,
        swa_head_dim: Optional[int] = None,
        rms_norm_eps: float = 1e-6,
        q_bias: bool = False,
        o_bias: bool = False,
        sconv_kernel_size: int = 4,
        n_routed_experts: int = 128,
        n_shared_experts: int = 0,
        num_experts_per_tok: int = 8,
        route_scale: float = 8.0,
        use_gate_bias: bool = True,
        mlp_gate_softcap: float = 4.0,
        mlp_up_softcap: float = 25.0,
        final_logit_softcapping: Optional[float] = 30.0,
        model_max_length: int = 1048576,
        pre_norm_pre_affine: bool = False,
        final_norm_pre_affine: bool = False,
        use_value_norm_no_gamma: bool = True,
        qk_l2_clip_threshold: float = 22.627416997969522,
        rel_l2_clip_threshold: float = 8.0,
        log_scaling_n_floor: Optional[int] = 8192,
        log_scaling_alpha: float = 0.1,
        n_layers_per_attn_res_block: int = 6,
        attn_res_normalize_values: bool = True,
        loop_config: Optional[Inkling2LoopConfig] = None,
        loop_share_cache: bool = False,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.padded_vocab_size = int(vocab_size)
        self.unpadded_vocab_size = int(
            vocab_size if unpadded_vocab_size is None else unpadded_vocab_size
        )
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.head_dim = int(head_dim)
        self.v_head_dim = int(head_dim)
        self.d_rel = int(d_rel)
        self.rel_extent = int(rel_extent)
        self.local_layer_ids = list(local_layer_ids or [])
        self.sliding_window_size = int(sliding_window_size)
        self.sliding_window = int(sliding_window_size)
        self.swa_num_attention_heads = int(
            num_attention_heads
            if swa_num_attention_heads is None
            else swa_num_attention_heads
        )
        self.swa_num_key_value_heads = int(
            num_key_value_heads
            if swa_num_key_value_heads is None
            else swa_num_key_value_heads
        )
        self.swa_head_dim = int(head_dim if swa_head_dim is None else swa_head_dim)
        self.swa_v_head_dim = self.swa_head_dim
        self.rms_norm_eps = float(rms_norm_eps)
        self.q_bias = bool(q_bias)
        self.o_bias = bool(o_bias)
        self.sconv_kernel_size = int(sconv_kernel_size)
        self.n_routed_experts = int(n_routed_experts)
        self.n_shared_experts = int(n_shared_experts)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.route_scale = float(route_scale)
        self.use_gate_bias = bool(use_gate_bias)
        self.mlp_gate_softcap = float(mlp_gate_softcap)
        self.mlp_up_softcap = float(mlp_up_softcap)
        self.final_logit_softcapping = final_logit_softcapping
        self.model_max_length = int(model_max_length)
        self.max_position_embeddings = int(model_max_length)
        self.pre_norm_pre_affine = bool(pre_norm_pre_affine)
        self.final_norm_pre_affine = bool(final_norm_pre_affine)
        self.use_value_norm_no_gamma = bool(use_value_norm_no_gamma)
        self.qk_l2_clip_threshold = float(qk_l2_clip_threshold)
        self.rel_l2_clip_threshold = float(rel_l2_clip_threshold)
        self.log_scaling_n_floor = log_scaling_n_floor
        self.log_scaling_alpha = float(log_scaling_alpha)
        self.n_layers_per_attn_res_block = int(n_layers_per_attn_res_block)
        self.attn_res_normalize_values = bool(attn_res_normalize_values)
        self.loop_config = dict(loop_config) if loop_config is not None else None
        self.loop_share_cache = bool(loop_share_cache)

        self.physical_num_hidden_layers = int(num_hidden_layers)
        kwargs.pop("layer_types", None)
        super().__init__(**kwargs)
        self.physical_num_hidden_layers = int(num_hidden_layers)
        # Set visit-level layer_types and effective num_hidden_layers AFTER super().__init__
        # (so transformers validate_layer_type does not trip on 24 physical vs 48 visit layers).
        self.layer_types = self._compute_layer_types()
        self.num_hidden_layers = len(self.layer_types)

    @property
    def loop_core_layers(self) -> range:
        if self.loop_config is None:
            return range(0)
        return range(int(self.loop_config["core_start"]), int(self.loop_config["core_end"]))

    @property
    def num_layer_visits(self) -> int:
        if self.loop_config is None:
            return self.physical_num_hidden_layers
        extra = int(self.loop_config["num_passes"]) - 1
        return self.physical_num_hidden_layers + extra * len(self.loop_core_layers)

    @property
    def num_attention_layers(self) -> int:
        if self.loop_share_cache or self.loop_config is None:
            return self.physical_num_hidden_layers
        return self.num_layer_visits

    def conv_layer_id(self, layer_id: int, pass_idx: int = 0) -> int:
        if pass_idx == 0:
            return layer_id
        core = self.loop_core_layers
        return self.physical_num_hidden_layers + (pass_idx - 1) * len(core) + (layer_id - core.start)

    def cache_layer_id(self, layer_id: int, pass_idx: int = 0) -> int:
        if self.loop_share_cache:
            return layer_id
        return self.conv_layer_id(layer_id, pass_idx)

    def _compute_layer_types(self) -> list[str]:
        local_set = set(self.local_layer_ids)
        phys_layers = self.physical_num_hidden_layers
        if self.loop_config is None or self.loop_share_cache:
            return [
                "sliding_attention" if i in local_set else "full_attention"
                for i in range(phys_layers)
            ]
        core = self.loop_core_layers
        num_passes = int(self.loop_config["num_passes"])
        total = phys_layers + (num_passes - 1) * len(core)
        out = [""] * total
        for i in range(phys_layers):
            out[i] = "sliding_attention" if i in local_set else "full_attention"
        for pass_idx in range(1, num_passes):
            for layer_id in core:
                cid = phys_layers + (pass_idx - 1) * len(core) + (layer_id - core.start)
                out[cid] = "sliding_attention" if layer_id in local_set else "full_attention"
        return out

    @property
    def swa_attention_layer_ids(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "sliding_attention"]

    @property
    def full_attention_layer_ids(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "full_attention"]


class Inkling2MMConfig(PretrainedConfig):
    model_type = "inkling2"
    keys_to_ignore_at_inference = ["past_key_values"]
    sub_configs = {"text_config": Inkling2ModelConfig}

    def __init__(
        self,
        *,
        text_config: dict[str, Any] | Inkling2ModelConfig | None = None,
        vision_config: Optional[dict[str, Any]] = None,
        mtp_config: Optional[dict[str, Any]] = None,
        tie_word_embeddings: bool = False,
        **kwargs: Any,
    ) -> None:
        self.text_config = (
            text_config
            if isinstance(text_config, Inkling2ModelConfig)
            else Inkling2ModelConfig(**(text_config or {}))
        )
        self.vision_config = vision_config
        self.mtp_config = mtp_config
        # Strip Hub parameter-counting stub; real precision comes from hf_quant_config.json.
        stub = kwargs.get("quantization_config")
        if isinstance(stub, dict) and stub.get("quant_method") in ("modelopt", "fp8"):
            del kwargs["quantization_config"]
        # Image token ID used by chat_template.jinja (<|unused_200054|>)
        self.image_token_id = int(kwargs.pop("image_token_id", 200054))
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    def get_text_config(self, *args: Any, **kwargs: Any) -> Inkling2ModelConfig:
        return self.text_config

    @property
    def vocab_size(self) -> int:
        return self.text_config.vocab_size

    @property
    def hidden_size(self) -> int:
        return self.text_config.hidden_size

    @property
    def num_hidden_layers(self) -> int:
        return self.text_config.num_attention_layers

    @property
    def num_attention_heads(self) -> int:
        return self.text_config.num_attention_heads

    @property
    def num_key_value_heads(self) -> int:
        return self.text_config.num_key_value_heads

    @property
    def head_dim(self) -> int:
        return self.text_config.head_dim


class Inkling2LoopMMConfig(Inkling2MMConfig):
    model_type = "inkling2_loop"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class Inkling2MTPConfig(PretrainedConfig):
    model_type = "inkling2_mtp"

    @classmethod
    def from_target(cls, config: Inkling2MMConfig) -> "Inkling2MTPConfig":
        if config.mtp_config is None:
            raise ValueError("Inkling2 speculative decoding requires mtp_config")
        text = config.text_config
        draft = dict(config.mtp_config)
        draft.setdefault("torch_dtype", "bfloat16")
        num_layers = int(draft["num_hidden_layers"])
        local = list(draft.get("local_layer_ids", []))
        features = list(draft["target_layer_ids"])
        num_visits = text.num_layer_visits
        draft.update(
            architectures=["Inkling2ForConditionalGenerationMTP"],
            vocab_size=text.vocab_size,
            unpadded_vocab_size=text.unpadded_vocab_size,
            padded_vocab_size=text.padded_vocab_size,
            target_num_hidden_layers=text.physical_num_hidden_layers,
            final_logit_softcapping=text.final_logit_softcapping,
            hidden_act="silu",
            tie_word_embeddings=False,
            is_causal=False,
            sample_from_anchor=False,
            is_hybrid_swa=bool(local),
            hybrid_layer_pattern=[int(i in local) for i in range(num_layers)],
            layer_types=[
                "sliding_attention" if i in local else "full_attention"
                for i in range(num_layers)
            ],
            sliding_window=int(draft["sliding_window_size"]),
            dspark_block_size=int(draft["block_size"]) - 1,
            dspark_target_layer_ids=list(features),
            mask_token_id=0,
            dflash_config=dict(
                block_size=int(draft["block_size"]) - 1,
                mask_token_id=0,
                markov_rank=int(draft["markov_rank"]),
                markov_head_type=str(draft["markov_head_type"]),
                num_target_layers=num_visits,
                target_layer_ids=list(features[:-1]),
            ),
        )
        return cls(**draft)


for _mtype, _cls in {
    "inkling2": Inkling2MMConfig,
    "inkling2_loop": Inkling2LoopMMConfig,
    "inkling2_loop_text": Inkling2ModelConfig,
    "inkling2_mtp": Inkling2MTPConfig,
}.items():
    try:
        CONFIG_MAPPING.register(_mtype, _cls)
    except Exception:
        CONFIG_MAPPING._extra_content[_mtype] = _cls
