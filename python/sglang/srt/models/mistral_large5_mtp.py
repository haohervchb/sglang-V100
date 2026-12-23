# SPDX-License-Identifier: Apache-2.0
"""Built-in sequential MTP-3 drafter (`MistralLarge5MTP`) for Mistral 5 / NemoChonk on SM70."""

from __future__ import annotations

import logging
import os
import re
from typing import Iterable, Optional, Set, Tuple

import torch
from torch import nn

from sglang.srt.configs.mistral_large5 import MistralLarge5MTPConfig
from sglang.srt.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import RowParallelLinear
from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.mistral_large5 import (
    ClampedReLU2FeedForward,
    MistralLatentMoE,
    MistralSparseMQAAttention,
    _EXPERT_WEIGHT_RE,
    _map_subname,
)
from sglang.srt.utils import add_prefix

logger = logging.getLogger(__name__)

_MTP_LAYER_RE = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")


def _shard_eagle_inputs(
    inputs_embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    tp_rank: int,
    tp_size: int,
) -> torch.Tensor:
    """Slice `[inputs_embeds, hidden_states]` for this TP rank without a full cat."""
    hidden_size = inputs_embeds.shape[-1]
    total_size = 2 * hidden_size
    assert total_size % tp_size == 0, f"{total_size=} not divisible by {tp_size=}"
    shard_size = total_size // tp_size
    start = tp_rank * shard_size
    end = start + shard_size
    if end <= hidden_size:
        return inputs_embeds[..., start:end].contiguous()
    if start >= hidden_size:
        return hidden_states[..., start - hidden_size : end - hidden_size].contiguous()
    return torch.cat(
        (inputs_embeds[..., start:], hidden_states[..., : end - hidden_size]), dim=-1
    ).contiguous()


class MistralLarge5MTPInputProjection(RowParallelLinear):
    """Project `[norm_e(inputs_embeds), norm_h(hidden_states)]` -> `hidden_size`."""

    def forward(  # type: ignore[override]
        self, inputs_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        if self.input_is_parallel:
            proj_in = _shard_eagle_inputs(
                inputs_embeds, hidden_states, self.tp_rank, self.tp_size
            )
        else:
            proj_in = torch.cat((inputs_embeds, hidden_states), dim=-1)
        out, _ = super().forward(proj_in)
        return out


class MistralLarge5MTPDecoderLayer(nn.Module):
    """Single-residual-stream SparseMQA + Shortcut LatentMoE/Dense MTP block."""

    def __init__(
        self,
        *,
        config: MistralLarge5MTPConfig,
        layer_id: int,
        is_moe: bool,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_id = int(layer_id)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.self_attn = MistralSparseMQAAttention(
            config=config,
            layer_id=layer_id,
            has_indexer=bool(getattr(config, "index_topk", None)),
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
        )
        self.has_shortcut = bool(getattr(config, "latent_moe_shortcut", True))
        if is_moe:
            self.mlp: nn.Module = MistralLatentMoE(
                config=config,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
                has_shortcut=self.has_shortcut,
                uses_wide_residual=False,
            )
        else:
            self.mlp = ClampedReLU2FeedForward(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                clamp_scale=config.activation_tanh_clamp_scale,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
            )

    def _mtp_prune_row_indices(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> Optional[torch.Tensor]:
        if (
            not hidden_states.is_cuda
            or os.environ.get("SGLANG_SM70_MTP_TAIL_PRUNE", "1") != "1"
            or forward_batch.forward_mode.is_idle()
            or getattr(forward_batch, "return_logprob", False)
        ):
            return None
        mode = forward_batch.forward_mode
        if mode.is_extend_without_speculative():
            ext_lens = forward_batch.extend_seq_lens
            if (
                ext_lens is None
                or ext_lens.numel() == 0
                or hidden_states.shape[0] <= ext_lens.numel()
            ):
                return None
            return (torch.cumsum(ext_lens.to(torch.int64), dim=0) - 1).clamp(
                min=0, max=hidden_states.shape[0] - 1
            )
        if mode.is_draft_extend_v2():
            bs = int(forward_batch.batch_size)
            spec_info = getattr(forward_batch, "spec_info", None)
            num_accept = getattr(spec_info, "num_accept_tokens", None)
            front_tokens = int(getattr(spec_info, "num_front_tokens", 0))
            req_ext_lens = getattr(spec_info, "extend_seq_lens_tensor", None)
            if req_ext_lens is None:
                req_ext_lens = forward_batch.extend_seq_lens
            if (
                bs <= 0
                or hidden_states.shape[0] <= bs
                or num_accept is None
                or num_accept.numel() < bs
                or req_ext_lens is None
                or req_ext_lens.numel() < bs
                or front_tokens != 0
            ):
                return None
            num_tok = hidden_states.shape[0]
            ext_cpu = getattr(spec_info, "extend_seq_lens_cpu", None)
            dtn = num_tok // bs
            uniform_dtn = num_tok == bs * dtn and (
                ext_cpu is None
                or (len(ext_cpu) >= bs and all(x == dtn for x in ext_cpu[:bs]))
            )
            if uniform_dtn:
                cache = getattr(self, "_mtp_prune_base_cache", None)
                if cache is None:
                    cache = {}
                    self._mtp_prune_base_cache = cache
                key = (bs, dtn, hidden_states.device)
                base = cache.get(key)
                if base is None:
                    base = (
                        torch.arange(bs, dtype=torch.int64, device=hidden_states.device)
                        * dtn
                        - 1
                    )
                    cache[key] = base
                return (base + num_accept[:bs].to(torch.int64)).clamp(
                    min=0, max=num_tok - 1
                )
            req_ext_lens_i64 = req_ext_lens[:bs].long()
            block_ends = req_ext_lens_i64.cumsum(0) - 1
            return (
                block_ends - req_ext_lens_i64 + num_accept[:bs].to(torch.int64)
            ).clamp(min=0, max=num_tok - 1)
        return None

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        can_prune: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            normed_attn = self.input_layernorm(hidden_states)
        else:
            normed_attn, residual = self.input_layernorm(hidden_states, residual)

        select_row_indices = (
            self._mtp_prune_row_indices(normed_attn, forward_batch)
            if can_prune
            else None
        )

        # Shortcut LatentMoE reads residual BEFORE attention update is added!
        shortcut_in = residual if self.has_shortcut else None
        attn_out = self.self_attn(
            normed_attn,
            positions,
            forward_batch,
            select_row_indices=select_row_indices,
        )
        if select_row_indices is not None:
            residual = residual.index_select(0, select_row_indices)
            if shortcut_in is not None:
                shortcut_in = shortcut_in.index_select(0, select_row_indices)

        normed_ffn, residual = self.post_attention_layernorm(attn_out, residual)

        if isinstance(self.mlp, MistralLatentMoE):
            if self.has_shortcut:
                assert shortcut_in is not None and self.mlp.shortcut_norm is not None
                routed_in = self.mlp.shortcut_norm(shortcut_in)
            else:
                routed_in = normed_ffn
            ffn_out = self.mlp(normed_ffn, routed_in)
        else:
            ffn_out = self.mlp(normed_ffn)
        return ffn_out, residual


class MistralLarge5MTPModel(nn.Module):
    """Inner model container for `MistralLarge5MTP`."""

    def __init__(
        self,
        *,
        config: MistralLarge5MTPConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        hidden_size = config.hidden_size
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()

        # Placeholder replaced by `EAGLEWorkerV2.init_lm_head` with target embed_tokens.
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            hidden_size,
            prefix=add_prefix("embed_tokens", prefix),
        )

        norm_strategy = getattr(config, "mtp_norm_strategy", "megatron")
        self.norm_e: Optional[RMSNorm] = None
        self.norm_h: Optional[RMSNorm] = None
        if norm_strategy == "megatron":
            self.norm_e = RMSNorm(hidden_size, eps=config.rms_norm_eps)
            self.norm_h = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        elif norm_strategy != "eagle":
            raise ValueError(f"Unsupported ML5 MTP norm_strategy={norm_strategy!r}")

        self.eagle_linear = MistralLarge5MTPInputProjection(
            hidden_size * 2,
            hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=add_prefix("eagle_linear", prefix),
        )

        ffn_types = getattr(
            config, "ffn_layer_types", ["moe"] * config.num_hidden_layers
        )
        self.layers = nn.ModuleList(
            [
                MistralLarge5MTPDecoderLayer(
                    config=config,
                    layer_id=i,
                    is_moe=(ffn_types[i] == "moe"),
                    quant_config=quant_config,
                    prefix=add_prefix(f"layers.{i}", prefix),
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        hidden_states: torch.Tensor,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if input_embeds is None:
            input_embeds = self.embed_tokens(input_ids)
        if not forward_batch.forward_mode.is_idle():
            if self.norm_e is not None:
                assert self.norm_h is not None
                input_embeds = self.norm_e(input_embeds)
                hidden_states = self.norm_h(hidden_states)
            x = self.eagle_linear(input_embeds, hidden_states)
        else:
            x = hidden_states

        residual: Optional[torch.Tensor] = None
        can_prune = len(self.layers) == 1
        for layer in self.layers:
            x, residual = layer(
                positions, x, residual, forward_batch, can_prune=can_prune
            )
        if residual is not None:
            x, _ = self.norm(x, residual)
        else:
            x = self.norm(x)
        return x


class MistralLarge5MTP(nn.Module):
    """Built-in sequential MTP-3 drafter for Mistral 5 / NemoChonk on SGLang-V100."""

    # Only read `mtp_*` weights from consolidated safetensors (~1.8 GB vs 63 GB!).
    checkpoint_weight_prefixes = ("mtp_",)
    hot_token_id = None

    def __init__(
        self,
        config: MistralLarge5MTPConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.model = MistralLarge5MTPModel(
            config=config,
            quant_config=quant_config,
            prefix=add_prefix("model", prefix),
        )
        # Placeholder replaced by `EAGLEWorkerV2.init_lm_head` with target lm_head.
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=None,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(config)
        # Free ~804 MB/GPU of throwaway placeholder weights before draft KV pool init;
        # EAGLEWorkerV2.init_lm_head() attaches the target shared weights right after load.
        self.model.embed_tokens.weight = nn.Parameter(
            torch.empty(0, dtype=torch.float16), requires_grad=False
        )
        self.lm_head.weight = nn.Parameter(
            torch.empty(0, dtype=torch.float16), requires_grad=False
        )

    def set_embed(self, embed: torch.nn.Parameter) -> None:
        if hasattr(self.model.embed_tokens, "weight"):
            del self.model.embed_tokens.weight
        self.model.embed_tokens.weight = embed

    def set_embed_and_head(
        self, embed: torch.nn.Parameter, head: torch.nn.Parameter
    ) -> None:
        if hasattr(self.model.embed_tokens, "weight"):
            del self.model.embed_tokens.weight
        if hasattr(self.lm_head, "weight"):
            del self.lm_head.weight
        self.model.embed_tokens.weight = embed
        self.lm_head.weight = head
        # Draft-only W8A16 lm_head copy (201 MB/GPU): 2x faster draft logits,
        # leaving target lm_head 100% untouched FP16 (exact target distribution!).
        try:
            from sglang.jit_kernel.sm70_w8a16_dense import (
                preinit_w8a16_runtime,
                quantize_w8a16_weight,
                w8a16_dense_enabled,
            )

            want_w8_head = os.environ.get(
                "SGLANG_SM70_DRAFT_W8A16_LM_HEAD",
                "1" if w8a16_dense_enabled() else "0",
            ) == "1"
            if (
                want_w8_head
                and head.is_cuda
                and head.dtype == torch.float16
                and head.ndim == 2
                and head.shape[0] % 8 == 0
                and head.shape[1] % 32 == 0
                and torch.cuda.get_device_capability(head.device) == (7, 0)
            ):
                preinit_w8a16_runtime(head.device)
                w_u8, scales = quantize_w8a16_weight(head.data)
                self.lm_head._sm70_w8a16_weight = w_u8
                self.lm_head._sm70_w8a16_scales = scales
                logger.info(
                    "MistralLarge5MTP: enabled draft-only W8A16 lm_head %s (%d MiB)",
                    tuple(w_u8.shape),
                    w_u8.numel() // (1024 * 1024),
                )
        except Exception as exc:
            logger.warning("MistralLarge5MTP: draft W8A16 lm_head skipped: %s", exc)
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        hidden_states = forward_batch.spec_info.hidden_states
        with get_global_expert_distribution_recorder().disable_this_region():
            out_hidden = self.model(
                input_ids=input_ids,
                positions=positions,
                forward_batch=forward_batch,
                hidden_states=hidden_states,
                input_embeds=input_embeds,
            )
        logits_input = forward_batch
        if (
            not forward_batch.forward_mode.is_idle()
            and out_hidden.shape[0] < input_ids.shape[0]
        ):
            logits_meta = LogitsMetadata.from_forward_batch(forward_batch)
            logits_meta.forward_mode = ForwardMode.DECODE
            if logits_meta.next_token_logits_buffer is not None:
                logits_meta.next_token_logits_buffer = (
                    logits_meta.next_token_logits_buffer[: out_hidden.shape[0]]
                )
            logits_input = logits_meta
        return self.logits_processor(
            input_ids, out_hidden, self.lm_head, logits_input
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        params_dict = dict(self.named_parameters())
        loaded: Set[str] = set()
        dsa_qkv_map = {"wq": "q", "wk": "k", "wv": "v"}
        idx_kw_map = {"wk": 0, "weights_proj": 1}
        expert_count = 0

        for raw_name, weight in weights:
            if not raw_name.startswith("mtp_"):
                continue
            if raw_name.endswith((".qscale_weight", ".qscale_act")) or "fake_quantizer" in raw_name:
                continue

            if raw_name == "mtp_linear.weight":
                p = params_dict["model.eagle_linear.weight"]
                getattr(p, "weight_loader", default_weight_loader)(p, weight)
                loaded.add("model.eagle_linear.weight")
                continue
            if raw_name == "mtp_norm.weight":
                p = params_dict["model.norm.weight"]
                default_weight_loader(p, weight)
                loaded.add("model.norm.weight")
                continue
            if raw_name == "mtp_norm_e.weight" and "model.norm_e.weight" in params_dict:
                p = params_dict["model.norm_e.weight"]
                default_weight_loader(p, weight)
                loaded.add("model.norm_e.weight")
                continue
            if raw_name == "mtp_norm_h.weight" and "model.norm_h.weight" in params_dict:
                p = params_dict["model.norm_h.weight"]
                default_weight_loader(p, weight)
                loaded.add("model.norm_h.weight")
                continue

            m = _MTP_LAYER_RE.match(raw_name)
            if m is None:
                logger.warning("Skipping unrecognized ML5 MTP weight: %s", raw_name)
                continue

            layer_idx = int(m.group(1))
            rest = m.group(2)
            layer: MistralLarge5MTPDecoderLayer = self.model.layers[layer_idx]

            # 1. MXFP4 routed experts (2048 tensors per MTP layer)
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

            # 2. DSA stacked weights (wq/wk/wv + indexer wk/weights_proj)
            if mapped_rest.startswith("self_attn."):
                sub = mapped_rest[len("self_attn.") :]
                mod_name, _, leaf = sub.partition(".")
                if mod_name in dsa_qkv_map and leaf == "weight":
                    p = params_dict[f"model.layers.{layer_idx}.self_attn.qkv_proj.weight"]
                    p.weight_loader(p, weight, dsa_qkv_map[mod_name])
                    loaded.add(f"model.layers.{layer_idx}.self_attn.qkv_proj.weight")
                    continue
                if sub.startswith("indexer."):
                    isub = sub[len("indexer.") :]
                    imod, _, ileaf = isub.partition(".")
                    if imod in idx_kw_map and ileaf == "weight":
                        p = params_dict[
                            f"model.layers.{layer_idx}.self_attn.indexer.wk_weights_proj.weight"
                        ]
                        idx_mod = layer.self_attn.indexer
                        if idx_kw_map[imod] == 0:
                            p.data[: idx_mod.head_dim].copy_(weight.to(p.dtype))
                        else:
                            p.data[idx_mod.head_dim :].copy_(weight.to(p.dtype))
                        loaded.add(
                            f"model.layers.{layer_idx}.self_attn.indexer.wk_weights_proj.weight"
                        )
                        continue

            full_name = f"model.layers.{layer_idx}.{mapped_rest}"
            if full_name not in params_dict:
                raise KeyError(f"Unmapped ML5 MTP parameter: raw={raw_name} -> {full_name}")
            param = params_dict[full_name]
            if param.dtype == torch.float32 and weight.dtype != torch.float32:
                weight = weight.float()
            getattr(param, "weight_loader", default_weight_loader)(param, weight)
            loaded.add(full_name)

        # Shared placeholders populated later by EAGLEWorkerV2.init_lm_head()
        shared = {"model.embed_tokens.weight", "lm_head.weight"}
        loaded |= shared
        missing = set(params_dict.keys()) - loaded
        if missing:
            raise ValueError(f"Missing ML5 MTP parameters ({len(missing)}): {sorted(missing)[:20]}")

        dev = self.model.eagle_linear.weight.device
        for layer in self.model.layers:
            if isinstance(layer.mlp, MistralLatentMoE):
                layer.mlp.experts.finalize_weights(dev)

        logger.info(
            "MistralLarge5MTP loaded %d dense params + %d MXFP4 expert tensors (repacked on SM70).",
            len(loaded),
            expert_count,
        )
        return loaded


EntryClass = [MistralLarge5MTP]
