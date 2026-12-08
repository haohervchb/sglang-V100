"""Inference-only Qwen4-Exp (text + VL) on the Qwen3.5 backbone."""

import math
import os
from contextlib import nullcontext
from typing import Any, Iterable, List, Optional, Set, Tuple

import msgspec
import sympy
import torch

_Q4_SM70_CACHE: dict[int, bool] = {}


def _q4_is_sm70(device: torch.device) -> bool:
    idx = device.index if device.index is not None else 0
    v = _Q4_SM70_CACHE.get(idx)
    if v is None:
        v = torch.cuda.get_device_capability(device) == (7, 0)
        _Q4_SM70_CACHE[idx] = v
    return v
import torch.nn.functional as F
import triton
import triton.language as tl
from sglang.srt.configs.qwen4_exp import QWEN4_MODEL_TYPES, Qwen4ExpConfig, Qwen4ExpTextConfig
from sglang.srt.distributed import get_tp_group, tensor_model_parallel_all_reduce
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.layers.communicator import get_attn_tp_context
from sglang.srt.layers.dp_attention import (
    attn_tp_all_gather,
    attn_tp_all_reduce,
    dp_gather_replicate,
    dp_scatter,
    get_attention_dp_size,
    get_attention_tp_rank,
    get_attention_tp_size,
    get_dp_global_num_tokens,
    get_global_dp_buffer,
    get_local_dp_buffer,
    is_allocation_symmetric,
    is_dp_attention_enabled,
)
from sglang.srt.layers.elementwise.sigmoid_mul import fused_sigmoid_mul
from sglang.srt.layers.hyperconnection import (
    GatedResidual,
    HyperConnectionConfig,
)
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.moe import get_moe_a2a_backend, should_use_dp_reduce_scatterv
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.layers.utils import get_layer_id
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_executor.cuda_graph_runner import get_is_capture_mode
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_req_to_token_pool,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen3_5 import (
    Qwen3_5AttentionDecoderLayer,
    Qwen3_5ForCausalLM,
    Qwen3_5LinearDecoderLayer,
)
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.srt.utils import logger
from torch import nn

# Decode/verify-sized batches only: at prefill sizes both chains are compute
# bound and serializing them on one stream is faster than contending.
_QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD = 1024


def _get_ple_forward_mode(forward_batch: ForwardBatch) -> ForwardMode:
    original_mode = getattr(forward_batch, "_original_forward_mode", None)
    if original_mode is not None:
        return original_mode
    return forward_batch.forward_mode


def _get_processed_token_count(
    forward_batch: ForwardBatch, physical_tokens: int
) -> int:
    processed_tokens = forward_batch.num_token_non_padded_cpu
    if processed_tokens is None and forward_batch.extend_seq_lens_cpu is not None:
        processed_tokens = sum(forward_batch.extend_seq_lens_cpu)
    if processed_tokens is None:
        return physical_tokens
    processed_tokens = int(processed_tokens)
    if not 0 <= processed_tokens <= physical_tokens:
        raise RuntimeError(
            f"invalid PLE token counts: {processed_tokens=}, {physical_tokens=}"
        )
    return processed_tokens


class _PLEBatch(msgspec.Struct, frozen=True):
    mode: ForwardMode
    use_decode_fast_path: bool
    use_verify_fast_path: bool
    physical_tokens: int
    processed_tokens: int
    lengths: Optional[torch.Tensor]
    row_width: int
    req_indices: Optional[torch.Tensor]
    token_offsets: Optional[torch.Tensor]
    valid_tokens: Optional[torch.Tensor]
    state_indices: torch.Tensor
    ngram_context: Optional[torch.Tensor]
    ngram_eos_token_id: Optional[int]


def _prepare_ple_batch(
    input_ids: torch.Tensor,
    forward_batch: ForwardBatch,
    *,
    ngram_size: Optional[int],
    ngram_eos_token_id: Optional[int],
) -> Optional[_PLEBatch]:
    """Prepare the token layout and the shared N-gram history once per forward."""

    if getattr(forward_batch, "tbo_parent_token_range", None) is not None:
        raise NotImplementedError("Qwen4 PLE is not compatible with two-batch overlap")
    spec_algorithm = forward_batch.spec_algorithm
    if spec_algorithm is not None and spec_algorithm.is_ngram():
        raise NotImplementedError("Qwen4 PLE does not support NGRAM speculation")
    if (
        forward_batch.spec_info is not None
        and getattr(forward_batch.spec_info, "topk", 1) != 1
    ):
        raise NotImplementedError("Qwen4 PLE speculative decoding supports only topk=1")

    mode = _get_ple_forward_mode(forward_batch)
    get_req_to_token_pool().ple_window_cache = None
    if mode.is_idle():
        return None
    ple_fusion_enabled = bool(envs.SGLANG_ENABLE_QWEN4_PLE_FUSION.get())
    use_decode_fast_path = ple_fusion_enabled and mode.is_decode()
    has_ragged_verify_lens = (
        forward_batch.forward_mode.is_target_verify()
        and forward_batch.extend_seq_lens is not None
    )
    use_verify_fast_path = (
        ple_fusion_enabled and mode.is_target_verify() and not has_ragged_verify_lens
    )

    if input_ids.dim() > 1:
        input_ids = input_ids.reshape(-1)
    physical_tokens = input_ids.shape[0]
    processed_tokens = _get_processed_token_count(forward_batch, physical_tokens)
    tokens = input_ids[:processed_tokens]

    lengths: Optional[torch.Tensor] = None
    req_indices: Optional[torch.Tensor] = None
    token_offsets: Optional[torch.Tensor] = None
    valid_tokens: Optional[torch.Tensor] = None

    if use_verify_fast_path:
        assert forward_batch.spec_info is not None
        row_width = int(forward_batch.spec_info.draft_token_num)
        if row_width <= 0 or processed_tokens % row_width != 0:
            raise RuntimeError(
                "target verify rows must contain complete draft strides: "
                f"{processed_tokens=} {row_width=}"
            )
        sequence_count = processed_tokens // row_width
    else:
        positions = torch.arange(
            processed_tokens, device=tokens.device, dtype=torch.long
        )
        if mode.is_target_verify():
            assert forward_batch.spec_info is not None
            row_width = int(forward_batch.spec_info.draft_token_num)
            if row_width <= 0 or processed_tokens % row_width != 0:
                raise RuntimeError(
                    "target verify rows must contain complete draft strides: "
                    f"{processed_tokens=} {row_width=}"
                )
            sequence_count = processed_tokens // row_width
            # Eager verify can carry a valid length smaller than its fixed row
            # stride.  Ignore the synthetic one-token lengths created when DP
            # attention temporarily rewrites verify as EXTEND.
            lengths = (
                forward_batch.extend_seq_lens[:sequence_count].long()
                if has_ragged_verify_lens
                else torch.full(
                    (sequence_count,),
                    row_width,
                    dtype=torch.long,
                    device=tokens.device,
                )
            )
            if lengths.shape[0] != sequence_count:
                raise RuntimeError(
                    "target verify length metadata does not match its fixed rows: "
                    f"{lengths.shape[0]=} {sequence_count=}"
                )
            req_indices = torch.div(positions, row_width, rounding_mode="floor")
            token_offsets = positions - req_indices * row_width
        elif mode.is_decode():
            lengths = torch.ones(
                processed_tokens, dtype=torch.long, device=tokens.device
            )
            row_width = 1
            req_indices = positions
            token_offsets = torch.zeros_like(positions)
        else:
            if forward_batch.extend_seq_lens is None:
                raise RuntimeError(f"PLE requires sequence lengths in {mode!r}")
            lengths = forward_batch.extend_seq_lens.long()
            extend_seq_lens_cpu = forward_batch.extend_seq_lens_cpu
            row_width = (
                max(extend_seq_lens_cpu, default=0)
                if extend_seq_lens_cpu is not None
                else processed_tokens
            )
            query_start_loc = torch.cat(
                [lengths.new_zeros(1), torch.cumsum(lengths, dim=0)]
            )
            sequence_count = lengths.shape[0]
            req_indices = torch.searchsorted(query_start_loc, positions, right=True) - 1
            if processed_tokens:
                req_indices = req_indices.clamp(min=0, max=sequence_count - 1)
            token_offsets = positions - query_start_loc.index_select(0, req_indices)

        sequence_count = lengths.shape[0]
        if use_decode_fast_path:
            # Decode has one real token position per row.  Retain explicit tensors for
            # the common PLE batch contract without launching an index-select solely
            # to prove that every token offset (zero) is below every length (one).
            valid_tokens = torch.ones(
                processed_tokens, dtype=torch.bool, device=tokens.device
            )
        else:
            valid_tokens = token_offsets < lengths.index_select(0, req_indices)

    state_indices = (
        get_req_to_token_pool()
        .get_mamba_indices(forward_batch.req_pool_indices[:sequence_count])
        .long()
    )

    # CUDA graph padding uses request slot 0, which may belong to a real request.
    # Map padded sequences to the state pools' reserved dummy slot instead.
    out_cache_loc = forward_batch.out_cache_loc
    if use_decode_fast_path:
        if out_cache_loc is not None:
            state_indices = torch.where(
                out_cache_loc[:sequence_count].ne(0),
                state_indices,
                torch.zeros_like(state_indices),
            )
    elif use_verify_fast_path:
        if out_cache_loc is not None:
            valid = (
                out_cache_loc[:processed_tokens]
                .reshape(sequence_count, row_width)
                .ne(0)
                .any(dim=1)
            )
            state_indices = torch.where(
                valid, state_indices, torch.zeros_like(state_indices)
            )
    else:
        assert lengths is not None
        valid = lengths.ne(0)
        if out_cache_loc is not None and mode.is_decode():
            valid = valid & out_cache_loc[:sequence_count].ne(0)
        elif out_cache_loc is not None and mode.is_target_verify():
            valid = valid & out_cache_loc[:processed_tokens].reshape(
                sequence_count, row_width
            ).ne(0).any(dim=1)
        state_indices = torch.where(
            valid, state_indices, torch.zeros_like(state_indices)
        )

    ngram_context = None
    if ngram_size is not None:
        assert ngram_eos_token_id is not None
        if use_decode_fast_path:
            # For decode, rows and tokens are one-to-one and valid_tokens is all
            # true.  The view is exactly the tensor the fill/where/index-put chain
            # would materialize.
            padded = tokens.unsqueeze(1)
        elif use_verify_fast_path:
            # Uniform target_verify: every row has exact width row_width and all
            # tokens are valid.
            padded = tokens.reshape(sequence_count, row_width)
        else:
            padded = tokens.new_full((sequence_count, row_width), ngram_eos_token_id)
            if processed_tokens:
                assert req_indices is not None and token_offsets is not None and valid_tokens is not None
                padded[req_indices, token_offsets] = torch.where(
                    valid_tokens,
                    tokens,
                    tokens.new_full((), ngram_eos_token_id),
                )
        history = get_req_to_token_pool().get_ngram_context(state_indices)
        if history.shape[1] != ngram_size - 1:
            raise RuntimeError(
                "Qwen4 PLE N-gram cache has the wrong context width: "
                f"{history.shape[1]=} {ngram_size=}"
            )
        ngram_context = torch.cat([history, padded], dim=1)

    return _PLEBatch(
        mode=mode,
        use_decode_fast_path=use_decode_fast_path,
        use_verify_fast_path=use_verify_fast_path,
        physical_tokens=physical_tokens,
        processed_tokens=processed_tokens,
        lengths=lengths,
        row_width=row_width,
        req_indices=req_indices,
        token_offsets=token_offsets,
        valid_tokens=valid_tokens,
        state_indices=state_indices,
        ngram_context=ngram_context,
        ngram_eos_token_id=ngram_eos_token_id,
    )


def _commit_ple_batch(batch: Optional[_PLEBatch], forward_batch: ForwardBatch) -> None:
    """Commit the shared N-gram history after every PLE layer consumed it."""

    if batch is None or batch.ngram_context is None or not batch.processed_tokens:
        return

    pool = get_req_to_token_pool()
    context = batch.ngram_context
    context_len = context.shape[1] - batch.row_width
    if batch.mode.is_target_verify():
        step_contexts = context.unfold(1, context_len, 1)[:, 1:]
        if batch.use_verify_fast_path:
            pool.set_ngram_intermediate_context(step_contexts)
            return
        assert batch.valid_tokens is not None and batch.lengths is not None
        valid_steps = batch.valid_tokens.reshape(
            batch.lengths.shape[0], batch.row_width
        )
        pool.set_ngram_intermediate_context(
            torch.where(
                valid_steps.unsqueeze(-1),
                step_contexts,
                torch.full_like(step_contexts, batch.ngram_eos_token_id),
            )
        )
        return

    if batch.use_decode_fast_path:
        # Decode advances every two-token history by exactly one column.  Slicing
        # preserves the int64 values while avoiding arange + gather launches.
        next_context = context[:, batch.row_width :]
        pool.set_ngram_context(batch.state_indices, next_context)
        track = _ple_track_targets(forward_batch, batch)
        if track is not None:
            track_indices, _ = track
            pool.set_ngram_context(track_indices, next_context)
        return

    context_cols = torch.arange(context_len, device=context.device, dtype=torch.long)
    next_context = context.gather(
        1, batch.lengths.unsqueeze(1) + context_cols.unsqueeze(0)
    )
    pool.set_ngram_context(batch.state_indices, next_context)

    track = _ple_track_targets(forward_batch, batch)
    if track is not None:
        track_indices, track_offsets = track
        pool.set_ngram_context(
            track_indices,
            context.gather(1, track_offsets.unsqueeze(1) + context_cols.unsqueeze(0)),
        )


def _ple_track_targets(
    forward_batch: ForwardBatch, batch: _PLEBatch
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Destination slots and gather offsets for the extra-buffer track snapshot.

    With extra_buffer it is the ping-pong track slot — not the request's working
    slot — that `cache_{un,}finished_req` hand to the radix tree, so a side state
    that only writes the working slot gets cached with whatever the track slot's
    previous owner left behind.

    Both PLE side states are laid out `[incoming_state | this chunk's tokens]`, so
    the boundary value is the state's own gather at a smaller offset; callers differ
    only in tensor rank, hence returning offsets rather than doing the gather.
    Masked-off rows route to reserved slot 0 instead of being compacted, so there is
    no host sync and no data-dependent shape and this stays CUDA-graph capturable.

    None when tracking is inactive or its metadata is absent.
    """
    track_indices = forward_batch.mamba_track_indices
    track_mask = forward_batch.mamba_track_mask
    if track_indices is None or track_mask is None:
        return None

    rows = batch.lengths.shape[0]
    track_indices = track_indices[:rows]
    dst = torch.where(track_mask[:rows], track_indices, torch.zeros_like(track_indices))

    if batch.mode.is_decode():
        # One token per step, so the boundary offset is the current one. Decode never
        # carries mamba_track_seqlens, so this path must not consult it.
        return dst, batch.lengths

    aligned = forward_batch.mamba_track_aligned_lens()
    if aligned is None:
        return None

    return dst, aligned[:rows].clamp(min=0).minimum(batch.lengths)


def _pad_token_rows(x: torch.Tensor, total_tokens: int) -> torch.Tensor:
    if x.shape[0] == total_tokens:
        return x
    out = x.new_zeros((total_tokens, *x.shape[1:]))
    out[: x.shape[0]] = x
    return out


def _use_attn_tp_ngram() -> bool:
    return is_dp_attention_enabled() and envs.SGLANG_USE_ATTN_TP_NGRAM.get()


class Qwen4ExpPLEGroupedNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        group_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})"
            )
        self.eps = eps
        self.group_size = group_size
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        # The JIT kernel requires group_size to be a multiple of 512; this is
        # init-static, so resolve it once here (device/dtype stay per-call).
        effective_group_size = group_size if group_size is not None else hidden_size
        self._jit_group_size = (
            effective_group_size if effective_group_size % 512 == 0 else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._jit_group_size is not None
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            from sglang.srt.layers.grouped_gemma_rmsnorm import (
                grouped_gemma_rmsnorm,
            )

            return grouped_gemma_rmsnorm(x, self.weight, self._jit_group_size, self.eps)
        compute_dtype = x.dtype
        x_float = x.float()
        if self.group_size is None:
            variance = x_float.pow(2).mean(dim=-1, keepdim=True)
        else:
            group_shape = x_float.shape[:-1] + (-1, self.group_size)
            variance = x_float.reshape(group_shape).pow(2).mean(dim=-1, keepdim=True)
            variance = variance.expand(group_shape).reshape_as(x_float)
        x_norm = x_float * torch.rsqrt(variance + self.eps)
        weight = self.weight.float() + 1.0
        return (x_norm * weight).to(compute_dtype)


class Qwen4ExpNGramEmbedding(nn.Module):
    _MASK64 = (1 << 64) - 1
    _SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
    _SPLITMIX_M1 = 0xBF58476D1CE4E5B9
    _SPLITMIX_M2 = 0x94D049BB133111EB
    _PRIME_1 = 10007

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        embedding_dim: int,
        ple_layer_index: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.ngram_embed_dim = int(embedding_dim)
        self.ngram_size = int(config.ngram_size)
        self.heads_per_ngram = int(config.heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_layer_index = int(ple_layer_index)
        self.unigram_vocab_size = int(config.vocab_size)
        if self.ngram_size < 2:
            raise ValueError(f"ngram_size must be >= 2, got {self.ngram_size}")
        if self.heads_per_ngram <= 0:
            raise ValueError(f"heads_per_ngram must be > 0, got {self.heads_per_ngram}")
        if self.ngram_embed_dim % self.ngram_heads != 0:
            raise ValueError(
                "ple_embed_dim must be divisible by total ngram heads: "
                f"{self.ngram_embed_dim} % {self.ngram_heads} != 0"
            )
        self.ngram_vocab_size_base = int(config.ngram_vocab_size_base)
        if self.ngram_vocab_size_base <= 0:
            raise ValueError("ngram_vocab_size_base must be > 0")
        self.make_ngram_vocab_size_divisible_by = int(
            config.make_ngram_vocab_size_divisible_by
        )
        self.head_dim_per_ngram = self.ngram_embed_dim // self.ngram_heads
        self.eos_token_id = int(config.eos_token_id)
        self.enable_ple_fusion = envs.SGLANG_ENABLE_QWEN4_PLE_FUSION.get()

        self.register_buffer(
            "layer_multipliers",
            self._build_layer_multipliers(self.ngram_size),
            persistent=True,
        )
        head_vocab_sizes, head_offsets, total_vocab_size = (
            self._build_head_vocab_and_offsets()
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.tensor(head_vocab_sizes, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "ngram_heads_offsets",
            torch.tensor(head_offsets, dtype=torch.long),
            persistent=True,
        )
        padded_vocab_size = (
            (total_vocab_size + self.make_ngram_vocab_size_divisible_by - 1)
            // self.make_ngram_vocab_size_divisible_by
        ) * self.make_ngram_vocab_size_divisible_by
        self.use_attn_tp_ngram = _use_attn_tp_ngram()
        self.gather_dp_tokens = (
            is_dp_attention_enabled()
            and get_attention_dp_size() > 1
            and not self.use_attn_tp_ngram
        )
        self.ngram_embedding = VocabParallelEmbedding(
            padded_vocab_size,
            self.head_dim_per_ngram,
            params_dtype=(
                torch.float8_e4m3fn
                if (quant_config is not None and quant_config.get_name() == "fp8")
                or getattr(config, "ple_embedding_dtype", None) == "float8_e4m3fn"
                else torch.bfloat16
            ),
            output_dtype=torch.get_default_dtype(),
            use_attn_tp_group=self.use_attn_tp_ngram,
        )
        self.ngram_embedding.register_buffer(
            "weight_scale",
            torch.ones(1, dtype=torch.get_default_dtype()),
            persistent=True,
        )

    @classmethod
    def _splitmix64(cls, x: int) -> int:
        x = (x + cls._SPLITMIX_GAMMA) & cls._MASK64
        x = ((x ^ (x >> 30)) * cls._SPLITMIX_M1) & cls._MASK64
        x = ((x ^ (x >> 27)) * cls._SPLITMIX_M2) & cls._MASK64
        return (x ^ (x >> 31)) & cls._MASK64

    def _build_layer_multipliers(self, size: int) -> torch.Tensor:
        seed = int(getattr(self.config, "seed", 1234))
        max_long = (1 << 63) - 1
        m_max = max_long // max(self.unigram_vocab_size, 1)
        half_bound = max(1, m_max // 2)
        values = []
        base_seed = seed + self._PRIME_1 * self.ple_layer_index
        for idx in range(size):
            x0 = (base_seed + self._SPLITMIX_GAMMA * (idx + 1)) & self._MASK64
            mixed = self._splitmix64(x0)
            values.append(int(2 * (mixed % half_bound) + 1))
        return torch.tensor(values, dtype=torch.long)

    @staticmethod
    def _find_nth_prime_after(start: int, n: int) -> int:
        prime = int(start)
        for _ in range(n):
            prime = int(sympy.nextprime(prime))
        return prime

    def _build_head_vocab_and_offsets(self):
        sizes = []
        offsets = []
        total = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
            size = self._find_nth_prime_after(
                self.ngram_vocab_size_base - 1, global_head_idx + 1
            )
            sizes.append(size)
            offsets.append(total)
            total += size
        return sizes, offsets, total

    def _embed_ngram_ids(
        self,
        ngram_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> torch.Tensor:
        lookup_ids, semantic_tokens = self._prepare_embedding_lookup(
            ngram_ids, forward_batch, physical_tokens
        )
        embeddings = self.ngram_embedding(lookup_ids)
        embeddings = embeddings * self.ngram_embedding.weight_scale
        return self._finish_embedding_lookup(
            embeddings, semantic_tokens, forward_batch, physical_tokens
        )

    def _prepare_embedding_lookup(
        self,
        ngram_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> Tuple[torch.Tensor, int]:
        semantic_tokens = ngram_ids.shape[0]
        if not self.gather_dp_tokens:
            return ngram_ids, semantic_tokens

        padded_ngram_ids = _pad_token_rows(ngram_ids, physical_tokens)
        global_tokens = forward_batch.global_dp_buffer_len
        if global_tokens is None:
            raise RuntimeError(
                "global-TP Qwen4 N-gram lookup under DP attention requires a "
                "DP token layout; set SGLANG_USE_ATTN_TP_NGRAM=1 to shard the "
                "table within each attention-TP group"
            )

        global_ngram_ids = ngram_ids.new_empty((global_tokens, *ngram_ids.shape[1:]))
        dp_gather_replicate(
            global_ngram_ids, padded_ngram_ids.contiguous(), forward_batch
        )
        return global_ngram_ids, semantic_tokens

    def _finish_embedding_lookup(
        self,
        embeddings: torch.Tensor,
        semantic_tokens: int,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> torch.Tensor:
        if not self.gather_dp_tokens:
            return embeddings
        local_embeddings = embeddings.new_empty(
            (physical_tokens, *embeddings.shape[1:])
        )
        dp_scatter(local_embeddings, embeddings.contiguous(), forward_batch)
        return local_embeddings[:semantic_tokens]

    def _hash_contexts(
        self, contexts: torch.Tensor, *, decode_sized: bool = False
    ) -> torch.Tensor:
        contexts = contexts.to(torch.long)
        if self.enable_ple_fusion:
            from sglang.srt.layers.qwen4_ple import (
                can_fuse_qwen4_ngram_hash,
                fused_qwen4_ngram_hash,
            )

            ctx_c = contexts if contexts.is_contiguous() else contexts.contiguous()
            if can_fuse_qwen4_ngram_hash(
                ctx_c,
                self.layer_multipliers,
                self.ngram_heads_vocab_sizes,
                self.ngram_heads_offsets,
            ):
                return fused_qwen4_ngram_hash(
                    ctx_c,
                    self.layer_multipliers,
                    self.ngram_heads_vocab_sizes,
                    self.ngram_heads_offsets,
                    self.eos_token_id,
                )

        pool = get_req_to_token_pool()
        cached = pool.ple_window_cache
        if cached is not None and cached[1] is contexts and cached[2] is not None:
            shifted_tokens = cached[2]
            assert len(shifted_tokens) == self.ngram_size
        else:
            shifted_tokens = [contexts]
            for shift in range(1, self.ngram_size):
                shifted_tokens.append(self._shift_right_ignore_eos(contexts, shift))
            if cached is not None and cached[1] is contexts:
                pool.ple_window_cache = (cached[0], contexts, shifted_tokens)

        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            ngram_idx = ngram - 2
            start_idx = ngram_idx * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mix = shifted_tokens[0] * self.layer_multipliers[0]
            for pos in range(1, ngram):
                mix = torch.bitwise_xor(
                    mix, shifted_tokens[pos] * self.layer_multipliers[pos]
                )
            head_vocab_sizes = self.ngram_heads_vocab_sizes[start_idx:end_idx]
            head_offsets = self.ngram_heads_offsets[start_idx:end_idx]
            ngram_ids = torch.remainder(
                mix[:, -1:].unsqueeze(-1), head_vocab_sizes.view(1, 1, -1)
            )
            ngram_ids = ngram_ids + head_offsets.view(1, 1, -1)
            blocks.append(ngram_ids[:, 0])
        return torch.cat(blocks, dim=-1)

    def _shift_right_ignore_eos(self, tensor: torch.Tensor, n: int) -> torch.Tensor:
        if n == 0:
            return tensor
        batch_size, seq_len = tensor.shape
        idx = torch.arange(seq_len, device=tensor.device, dtype=torch.long)
        eos_mask = tensor == self.eos_token_id
        eos_pos = torch.where(eos_mask, idx, -1)
        prev_eos_inclusive = torch.cummax(eos_pos, dim=1).values
        prev_eos = torch.cat(
            [eos_pos.new_full((batch_size, 1), -1), prev_eos_inclusive[:, :-1]],
            dim=1,
        )
        segment_start = prev_eos + 1
        pos_in_segment = idx.unsqueeze(0) - segment_start
        src_idx = idx - n
        gather_idx = torch.clamp(src_idx, min=0).unsqueeze(0).expand(batch_size, -1)
        shifted = tensor.gather(dim=1, index=gather_idx)
        valid_mask = (pos_in_segment >= n) & (src_idx.unsqueeze(0) >= 0)
        return torch.where(valid_mask, shifted, tensor.new_full((), self.eos_token_id))

    def forward_idle(self, forward_batch: ForwardBatch) -> None:
        if not self.gather_dp_tokens:
            return
        input_ids = forward_batch.input_ids.reshape(-1)
        dummy_ids = input_ids.new_zeros((input_ids.shape[0], self.ngram_heads))
        self._embed_ngram_ids(dummy_ids, forward_batch, input_ids.shape[0])

    def forward(
        self,
        batch: _PLEBatch,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        ngram_ids = self.compute_ngram_ids(batch)
        embeddings = self._embed_ngram_ids(
            ngram_ids, forward_batch, batch.physical_tokens
        )
        return embeddings.flatten(start_dim=-2)

    def compute_ngram_ids(self, batch: _PLEBatch) -> torch.Tensor:
        assert batch.ngram_context is not None
        pool = get_req_to_token_pool()
        cached = pool.ple_window_cache
        if cached is not None and cached[0] is batch:
            contexts = cached[1]
        else:
            if batch.use_decode_fast_path:
                contexts = batch.ngram_context
            elif batch.use_verify_fast_path:
                contexts = (
                    batch.ngram_context.unfold(1, self.ngram_size, 1)
                    .reshape(batch.processed_tokens, self.ngram_size)
                    .contiguous()
                )
            else:
                contexts = batch.ngram_context.unfold(1, self.ngram_size, 1)[
                    batch.req_indices, batch.token_offsets
                ]
            contexts = contexts.to(torch.long)
            pool.ple_window_cache = (batch, contexts, None)
        return self._hash_contexts(
            contexts,
            decode_sized=batch.mode.is_decode() or batch.mode.is_target_verify(),
        )


@triton.jit
def _gather_ple_embedding_from_pinned_kernel(
    weight_ptr,
    ids_ptr,
    output_ptr,
    num_rows,
    embedding_dim,
    tp_vocab_start,
    tp_vocab_end,
    is_fp8: tl.constexpr,
    emit_fp16: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # Persistent grid avoids flooding all 80 SM70 SMs with PCIe-stalled CTAs
    # during Layer 0 overlap; predicating loads on in_range also drops 75% of
    # PCIe host reads under TP4 vocab sharding.
    pid = tl.program_id(0)
    grid_size = tl.num_programs(0)
    offsets = tl.arange(0, BLOCK_D)
    mask = offsets < embedding_dim
    out_dtype = tl.float16 if emit_fp16 else tl.bfloat16
    if is_fp8:
        w_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.float8e4b15))
    else:
        w_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    for row_id in range(pid, num_rows, grid_size):
        global_idx = tl.load(ids_ptr + row_id)
        in_range = (global_idx >= tp_vocab_start) & (global_idx < tp_vocab_end)
        local_idx = tl.where(in_range, global_idx - tp_vocab_start, 0)
        load_mask = mask & in_range
        if is_fp8:
            # SM70 has no native fp8 support; route the fp8 bytes through Triton's
            # fp8e4b15 (which is a software decode = E4M3FN value * 2^-8) and undo
            # the 8-bit bias shift to recover the E4M3FN semantics of the table.
            values = tl.load(
                w_ptr + local_idx * embedding_dim + offsets,
                mask=load_mask,
                other=0.0,
            ).to(out_dtype)
            values = values * 256.0
        else:
            values = tl.load(
                w_ptr + local_idx * embedding_dim + offsets,
                mask=load_mask,
                other=0.0,
            ).to(out_dtype)
        tl.store(
            output_ptr + row_id * embedding_dim + offsets,
            tl.where(in_range, values, 0.0),
            mask=mask,
        )


class Qwen4ExpPinnedHostEmbedding(VocabParallelEmbedding):
    """PLE table read directly from pinned host memory.

    The table stays in its checkpoint storage dtype (fp8 with a per-tensor
    weight_scale for fp8 checkpoints, bf16 otherwise); gathers emit bf16.
    """

    _COPIED_ATTRIBUTES = (
        "quant_config",
        "enable_tp",
        "use_attn_tp_group",
        "tp_size",
        "num_embeddings",
        "org_vocab_size",
        "padding_size",
        "num_added_embeddings",
        "use_presharded_weights",
        "org_vocab_size_padded",
        "num_embeddings_padded",
        "shard_indices",
        "embedding_dim",
        "num_embeddings_per_partition",
        "num_org_embeddings_per_partition",
        "num_added_embeddings_per_partition",
    )

    def __init__(self, embedding: VocabParallelEmbedding) -> None:
        nn.Module.__init__(self)
        if not isinstance(embedding.quant_method, UnquantizedEmbeddingMethod):
            raise NotImplementedError(
                "PLE embedding offload requires an unquantized embedding table"
            )
        if embedding.weight.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise TypeError(
                "PLE embedding offload requires bfloat16 or fp8 weights, got "
                f"{embedding.weight.dtype}"
            )
        if embedding.num_added_embeddings:
            raise NotImplementedError(
                "PLE embedding offload does not support added vocabulary rows"
            )
        for name in self._COPIED_ATTRIBUTES:
            setattr(self, name, getattr(embedding, name))
        # The unquantized CUDA post-load hook is a no-op. Exclude this CPU-only
        # table so the generic loader does not stage it back to GPU unnecessarily.
        self.quant_method = None

        source_weight = embedding.weight
        cpu_weight = nn.Parameter(
            torch.empty(
                source_weight.shape,
                dtype=source_weight.dtype,
                device="cpu",
                pin_memory=True,
            ),
            requires_grad=False,
        )
        for name, value in vars(source_weight).items():
            setattr(cpu_weight, name, value)
        cpu_weight.weight_loader = self.weight_loader
        self.register_parameter("weight", cpu_weight)
        # The scale is tiny; keep it with the model instead of offloading it
        # with the table.
        self.register_buffer("weight_scale", embedding.weight_scale, persistent=True)
        del embedding.weight
        self._block_d = triton.next_power_of_2(self.embedding_dim)
        self._emit_dtype = torch.get_default_dtype()

    def allocate_output(
        self, shape: Tuple[int, ...], device: torch.device
    ) -> torch.Tensor:
        allocation_context = nullcontext()
        if self.tp_size > 1:
            allocation_context = use_symmetric_memory(
                get_tp_group(), disabled=not is_allocation_symmetric()
            )
        with allocation_context, torch.inference_mode(False):
            # The gather kernel emits rows in the model's compute dtype
            # regardless of the table dtype.
            return torch.empty(shape, dtype=self._emit_dtype, device=device)

    def gather(
        self, input_ids: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        expected_shape = (*input_ids.shape, self.embedding_dim)
        if out is None:
            output = self.allocate_output(expected_shape, input_ids.device)
        else:
            if tuple(out.shape) != expected_shape:
                raise ValueError(
                    f"invalid PLE prefetch output shape: {tuple(out.shape)} != "
                    f"{expected_shape}"
                )
            if out.dtype != self._emit_dtype or out.device != input_ids.device:
                raise ValueError(
                    "PLE prefetch output must be on the id device with the "
                    f"expected dtype ({self._emit_dtype})"
                )
            output = out

        flat_ids = input_ids.reshape(-1).long()
        num_rows = flat_ids.numel()
        if num_rows:
            # Cap CTAs on small decode/verify gathers so concurrent main-stream
            # Layer 0 kernels retain 72/80 SMs on V100 instead of stalling.
            max_ctas = 8 if num_rows <= 512 else (32 if num_rows <= 4096 else 48)
            _gather_ple_embedding_from_pinned_kernel[(min(num_rows, max_ctas),)](
                self.weight.data_ptr(),
                flat_ids,
                output,
                num_rows,
                embedding_dim=self.embedding_dim,
                tp_vocab_start=self.shard_indices.org_vocab_start_index,
                tp_vocab_end=self.shard_indices.org_vocab_end_index,
                is_fp8=self.weight.dtype == torch.float8_e4m3fn,
                emit_fp16=self._emit_dtype == torch.float16,
                BLOCK_D=self._block_d,
                num_warps=4,
            )
        return output

    def reduce(self, output: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1 and not get_attn_tp_context().input_scattered:
            if self.use_attn_tp_group:
                return attn_tp_all_reduce(output)
            return tensor_model_parallel_all_reduce(output)
        return output

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.reduce(self.gather(input_ids))


class Qwen4ExpPLELayer(nn.Module):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        layer_id: Optional[int] = None,
        ple_layer_index: int = 0,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.ple_embed_dim = config.ple_embed_dim
        self.conv_kernel_size = config.ple_conv_kernel_size
        self.hc_count = config.hc_count
        self.hc_hidden_size = self.hidden_size * self.hc_count
        self.ple_embedding = Qwen4ExpNGramEmbedding(
            config,
            self.ple_embed_dim,
            ple_layer_index=ple_layer_index,
            quant_config=quant_config,
        )
        if config.ple_offload_embedding:
            self.ple_embedding.ngram_embedding = Qwen4ExpPinnedHostEmbedding(
                self.ple_embedding.ngram_embedding
            )
        self.short_conv_dilation = self.ple_embedding.ngram_size
        self.short_conv_state_len = (
            self.conv_kernel_size - 1
        ) * self.short_conv_dilation
        self.conv_channels = self.hc_hidden_size
        self.key_proj = ReplicatedLinear(
            self.ple_embed_dim,
            self.conv_channels,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.key_proj",
        )
        self.value_proj = ReplicatedLinear(
            self.ple_embed_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.value_proj",
        )
        norm_hidden = self.hc_hidden_size
        norm_group = self.hidden_size
        self.norm_key = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.norm_query = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.norm_conv = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_channels,
            out_channels=self.conv_channels,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_channels,
            padding=(self.conv_kernel_size - 1) * self.short_conv_dilation,
            dilation=self.short_conv_dilation,
            bias=False,
        )
        nn.init.zeros_(self.conv1d.weight)
        self._prefetch_stream = (
            torch.cuda.Stream() if config.ple_offload_embedding else None
        )
        self._graph_prefetch_buffers = {}
        self._eager_prefetch_buffer = None
        self._prefetch_state = None

    def _apply_ple_norm(self, norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
        y = norm(x.flatten(-2, -1))
        return y.unflatten(-1, (self.hc_count, self.hidden_size))

    def _short_conv(
        self,
        x: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PLEBatch,
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x
        pool = get_req_to_token_pool()
        conv_state = pool.short_conv_layer_cache(self.layer_id)

        if batch.use_decode_fast_path:
            # Preserve the native depthwise-convolution and SiLU implementations;
            # only remove decode identities around them.  With row_width=1 the
            # padded/transpose path is exactly x.unsqueeze(-1), and every state
            # boundary is the contiguous one-column shift below.
            from sglang.srt.layers.qwen4_ple import (
                can_fuse_qwen4_short_conv_state,
                fused_qwen4_short_conv_state,
            )

            fused_state = can_fuse_qwen4_short_conv_state(
                conv_state, batch.state_indices, x
            )
            if fused_state:
                conv_input = fused_qwen4_short_conv_state(
                    conv_state, batch.state_indices, x
                )
            else:
                state = conv_state.index_select(0, batch.state_indices).to(
                    dtype=x.dtype
                )
                conv_input = torch.cat([state, x.unsqueeze(-1)], dim=-1)
            conv_output = F.conv1d(
                conv_input,
                self.conv1d.weight.to(dtype=x.dtype),
                bias=None,
                dilation=self.short_conv_dilation,
                groups=self.conv_channels,
            ).squeeze(-1)
            next_state = conv_input[:, :, batch.row_width :]
            if not fused_state:
                conv_state[batch.state_indices] = next_state.to(dtype=conv_state.dtype)

            track = _ple_track_targets(forward_batch, batch)
            if track is not None:
                track_indices, _ = track
                conv_state[track_indices] = next_state.to(dtype=conv_state.dtype)
            return F.silu(conv_output)

        if batch.use_verify_fast_path:
            intermediate_cache = pool.short_conv_layer_intermediate_cache(self.layer_id)
            from sglang.srt.layers.qwen4_ple import (
                can_fuse_qwen4_verify_short_conv_silu,
                fused_qwen4_verify_short_conv_silu,
            )

            if can_fuse_qwen4_verify_short_conv_silu(
                conv_state,
                batch.state_indices,
                x,
                self.conv1d.weight,
                batch.row_width,
                self.short_conv_dilation,
                intermediate_cache,
            ):
                return fused_qwen4_verify_short_conv_silu(
                    conv_state=conv_state,
                    state_indices=batch.state_indices,
                    x=x,
                    weight=self.conv1d.weight,
                    row_width=batch.row_width,
                    dilation=self.short_conv_dilation,
                    intermediate_cache=intermediate_cache,
                    valid_tokens=None,
                    all_valid=True,
                )
            # Unfused fallback for uniform target_verify (e.g., non-standard kernel/dilation)
            seq_count = batch.state_indices.shape[0]
            state = conv_state.index_select(0, batch.state_indices).to(dtype=x.dtype)
            padded_seq = x.reshape(seq_count, batch.row_width, self.conv_channels)
            conv_input = torch.cat([state, padded_seq.transpose(1, 2)], dim=-1)
            del padded_seq, state
            conv_output = F.conv1d(
                conv_input,
                self.conv1d.weight.to(dtype=x.dtype),
                bias=None,
                dilation=self.short_conv_dilation,
                groups=self.conv_channels,
            ).transpose(1, 2)
            if intermediate_cache is not None and self.short_conv_state_len:
                intermediate_state = (
                    conv_input.unfold(2, self.short_conv_state_len, 1)[
                        :, :, 1 : batch.row_width + 1
                    ]
                    .permute(0, 2, 1, 3)
                    .contiguous()
                )
                intermediate_cache[:seq_count, : batch.row_width].copy_(
                    intermediate_state.to(dtype=intermediate_cache.dtype)
                )
            del conv_input
            out = conv_output.reshape(x.shape).contiguous()
            del conv_output
            return F.silu(out, inplace=True)

        extend_lens_cpu = (
            forward_batch.extend_seq_lens_cpu
            if not batch.mode.is_target_verify() and not get_is_capture_mode()
            else None
        )
        if (
            extend_lens_cpu is not None
            and len(extend_lens_cpu) == batch.lengths.shape[0]
            and sum(extend_lens_cpu) == x.shape[0]
            and (
                batch.lengths.shape[0] == 1
                or batch.lengths.shape[0] * batch.row_width > 2048
            )
        ):
            # Contiguous extend prefill: avoid allocating padded_seq (B x row_width x C)
            # and process per-request so ragged multi-request 8K chunks never multiply
            # transient VRAM by B.
            weight = self.conv1d.weight.to(dtype=x.dtype)
            track = _ple_track_targets(forward_batch, batch)
            if len(extend_lens_cpu) == 1:
                seq_len = int(extend_lens_cpu[0])
                st = conv_state.index_select(0, batch.state_indices).to(dtype=x.dtype)
                from sglang.srt.layers.qwen4_ple import (
                    can_fuse_qwen4_prefill_short_conv_silu,
                    fused_qwen4_prefill_short_conv_silu,
                )

                if can_fuse_qwen4_prefill_short_conv_silu(
                    x, weight, self.short_conv_state_len, self.short_conv_dilation
                ):
                    out = fused_qwen4_prefill_short_conv_silu(
                        st, x, weight, self.short_conv_dilation
                    )
                    slen = self.short_conv_state_len

                    def _slice_state(off: int) -> torch.Tensor:
                        if off >= slen:
                            return (
                                x[off - slen : off]
                                .transpose(0, 1)
                                .unsqueeze(0)
                                .to(dtype=conv_state.dtype)
                            )
                        take_st = slen - off
                        parts = [st[:, :, slen - take_st :]]
                        if off > 0:
                            parts.append(x[:off].transpose(0, 1).unsqueeze(0))
                        return torch.cat(parts, dim=-1).to(dtype=conv_state.dtype)

                    conv_state[batch.state_indices] = _slice_state(seq_len)
                    if track is not None:
                        tr_idx, tr_off_t = track
                        if seq_len == 0:
                            conv_state[tr_idx] = st.to(dtype=conv_state.dtype)
                        else:
                            pos = tr_off_t[0].long() + torch.arange(
                                slen, device=x.device, dtype=torch.long
                            )
                            from_st = pos < slen
                            st_vals = st[0].index_select(1, pos.clamp(0, slen - 1))
                            x_vals = x.index_select(
                                0, (pos - slen).clamp(0, seq_len - 1)
                            ).transpose(0, 1)
                            conv_state[tr_idx] = (
                                torch.where(from_st.unsqueeze(0), st_vals, x_vals)
                                .unsqueeze(0)
                                .to(dtype=conv_state.dtype)
                            )
                    return out

                conv_in = torch.cat([st, x.transpose(0, 1).unsqueeze(0)], dim=-1)
                del st
                conv_out = F.conv1d(
                    conv_in,
                    weight,
                    bias=None,
                    dilation=self.short_conv_dilation,
                    groups=self.conv_channels,
                )
                conv_state[batch.state_indices] = conv_in[
                    :, :, seq_len : seq_len + self.short_conv_state_len
                ].to(dtype=conv_state.dtype)
                if track is not None:
                    tr_idx, tr_off_t = track
                    slen_t = self.short_conv_state_len
                    pos = tr_off_t[0].long() + torch.arange(
                        slen_t, device=conv_in.device, dtype=torch.long
                    )
                    conv_state[tr_idx] = conv_in.index_select(2, pos).to(
                        dtype=conv_state.dtype
                    )
                del conv_in
                F.silu(conv_out, inplace=True)
                out = conv_out.squeeze(0).transpose(0, 1).contiguous()
                del conv_out
                return out

            out = x.new_empty(x.shape)
            track_offsets_cpu = track[1].tolist() if track is not None else None
            offset = 0
            for i, raw_len in enumerate(extend_lens_cpu):
                seq_len = int(raw_len)
                if seq_len <= 0:
                    continue
                xi = x[offset : offset + seq_len]
                st_idx = batch.state_indices[i : i + 1]
                st = conv_state.index_select(0, st_idx).to(dtype=x.dtype)
                conv_in = torch.cat([st, xi.transpose(0, 1).unsqueeze(0)], dim=-1)
                del st
                conv_out = F.conv1d(
                    conv_in,
                    weight,
                    bias=None,
                    dilation=self.short_conv_dilation,
                    groups=self.conv_channels,
                )
                conv_state[st_idx] = conv_in[
                    :, :, seq_len : seq_len + self.short_conv_state_len
                ].to(dtype=conv_state.dtype)
                if track is not None:
                    tr_idx = track[0][i : i + 1]
                    tr_off = int(track_offsets_cpu[i])
                    conv_state[tr_idx] = conv_in[
                        :, :, tr_off : tr_off + self.short_conv_state_len
                    ].to(dtype=conv_state.dtype)
                del conv_in
                F.silu(conv_out, inplace=True)
                out[offset : offset + seq_len].copy_(conv_out.squeeze(0).transpose(0, 1))
                del conv_out
                offset += seq_len
            return out

        state = conv_state.index_select(0, batch.state_indices).to(dtype=x.dtype)
        padded_seq = x.new_zeros(
            (batch.lengths.shape[0], batch.row_width, self.conv_channels)
        )
        padded_seq[batch.req_indices, batch.token_offsets] = x
        conv_input = torch.cat([state, padded_seq.transpose(1, 2)], dim=-1)
        del padded_seq, state
        conv_output = F.conv1d(
            conv_input,
            self.conv1d.weight.to(dtype=x.dtype),
            bias=None,
            dilation=self.short_conv_dilation,
            groups=self.conv_channels,
        ).transpose(1, 2)

        if batch.mode.is_target_verify():
            intermediate_cache = pool.short_conv_layer_intermediate_cache(self.layer_id)
            if intermediate_cache is not None:
                if self.short_conv_state_len:
                    intermediate_state = (
                        conv_input.unfold(2, self.short_conv_state_len, 1)[
                            :, :, 1 : batch.row_width + 1
                        ]
                        .permute(0, 2, 1, 3)
                        .contiguous()
                    )
                else:
                    intermediate_state = x.new_empty(
                        (
                            batch.lengths.shape[0],
                            batch.row_width,
                            self.conv_channels,
                            0,
                        )
                    )
                valid_steps = batch.valid_tokens.reshape(
                    batch.lengths.shape[0], batch.row_width, 1, 1
                )
                intermediate_state = torch.where(
                    valid_steps,
                    intermediate_state,
                    torch.zeros_like(intermediate_state),
                )
                intermediate_cache[: batch.lengths.shape[0], : batch.row_width].copy_(
                    intermediate_state.to(dtype=intermediate_cache.dtype)
                )
        else:
            state_cols = torch.arange(
                self.short_conv_state_len, device=x.device, dtype=torch.long
            )

            def _gather_at(offsets: torch.Tensor) -> torch.Tensor:
                return conv_input.gather(
                    2,
                    (offsets.unsqueeze(1) + state_cols.unsqueeze(0))
                    .unsqueeze(1)
                    .expand(-1, self.conv_channels, -1),
                )

            next_state = _gather_at(batch.lengths)
            conv_state[batch.state_indices] = next_state.to(dtype=conv_state.dtype)

            # Same boundary mamba uses, into the slot the radix tree reads.
            track = _ple_track_targets(forward_batch, batch)
            if track is not None:
                track_indices, track_offsets = track
                conv_state[track_indices] = _gather_at(track_offsets).to(
                    dtype=conv_state.dtype
                )

        del conv_input
        if batch.lengths.shape[0] == 1 and x.shape[0] == batch.row_width:
            out = conv_output.squeeze(0).contiguous()
        else:
            out = conv_output[batch.req_indices, batch.token_offsets]
        del conv_output
        return F.silu(out, inplace=True)

    def forward_idle(self, forward_batch: ForwardBatch) -> None:
        if self._prefetch_state is not None:
            self._consume_prefetched_embeddings(forward_batch)
        else:
            self.ple_embedding.forward_idle(forward_batch)

    def _allocate_prefetch_buffer(
        self, lookup_tokens: int, lookup_ids: torch.Tensor
    ) -> torch.Tensor:
        offloaded_embedding = self.ple_embedding.ngram_embedding
        return offloaded_embedding.allocate_output(
            (lookup_tokens, self.ple_embed_dim), lookup_ids.device
        )

    def _get_prefetch_buffer(
        self, lookup_tokens: int, lookup_ids: torch.Tensor
    ) -> torch.Tensor:
        if get_is_capture_mode():
            buffer = self._graph_prefetch_buffers.get(lookup_tokens)
            if buffer is None:
                buffer = self._allocate_prefetch_buffer(lookup_tokens, lookup_ids)
                self._graph_prefetch_buffers[lookup_tokens] = buffer
            return buffer

        buffer = self._eager_prefetch_buffer
        if buffer is None or buffer.shape[0] < lookup_tokens:
            buffer = self._allocate_prefetch_buffer(lookup_tokens, lookup_ids)
            self._eager_prefetch_buffer = buffer
        return buffer[:lookup_tokens]

    def start_prefetch(
        self,
        batch: Optional[_PLEBatch],
        forward_batch: ForwardBatch,
    ) -> None:
        """Gather PLE rows via UVA while the preceding decoder layer runs."""
        if self._prefetch_stream is None:
            return
        if self._prefetch_state is not None:
            raise RuntimeError("PLE prefetch state was not consumed before reuse")
        if batch is None:
            if not self.ple_embedding.gather_dp_tokens:
                return
            physical_tokens = forward_batch.input_ids.numel()
            ngram_ids = forward_batch.input_ids.new_zeros(
                (physical_tokens, self.ple_embedding.ngram_heads)
            )
        else:
            physical_tokens = batch.physical_tokens
            ngram_ids = self.ple_embedding.compute_ngram_ids(batch)

        lookup_ids, semantic_tokens = self.ple_embedding._prepare_embedding_lookup(
            ngram_ids, forward_batch, physical_tokens
        )
        lookup_tokens = lookup_ids.shape[0]
        if lookup_tokens == 0:
            return
        prefetched = self._get_prefetch_buffer(lookup_tokens, lookup_ids)
        output_view = prefetched.view(lookup_tokens, self.ple_embedding.ngram_heads, -1)
        offloaded_embedding = self.ple_embedding.ngram_embedding

        stream = self._prefetch_stream
        stream.wait_stream(torch.cuda.current_stream())
        lookup_ids.record_stream(stream)
        with torch.cuda.stream(stream):
            offloaded_embedding.gather(lookup_ids, out=output_view)
        self._prefetch_state = prefetched, semantic_tokens, physical_tokens

    def _consume_prefetched_embeddings(
        self, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if self._prefetch_state is None:
            raise RuntimeError("PLE prefetch state is missing")
        embeddings, semantic_tokens, physical_tokens = self._prefetch_state
        torch.cuda.current_stream().wait_stream(self._prefetch_stream)
        embeddings = self.ple_embedding.ngram_embedding.reduce(embeddings)
        embeddings = embeddings * self.ple_embedding.ngram_embedding.weight_scale
        embeddings = self.ple_embedding._finish_embedding_lookup(
            embeddings,
            semantic_tokens,
            forward_batch,
            physical_tokens,
        )
        self._prefetch_state = None
        return embeddings

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PLEBatch,
    ) -> torch.Tensor:
        hidden_states = hidden_states[: batch.processed_tokens]
        if self._prefetch_state is not None:
            embeddings = self._consume_prefetched_embeddings(forward_batch)
        else:
            embeddings = self.ple_embedding(batch, forward_batch)
        key, _ = self.key_proj(embeddings)
        value, _ = self.value_proj(embeddings)
        del embeddings
        token_count = hidden_states.shape[0]
        hidden_size = self.hidden_size
        hc_count = self.hc_count
        if hidden_states.shape[-1] != hc_count * hidden_size:
            raise RuntimeError(
                "PLE hidden size does not match its hyper-connection layout: "
                f"expected {hc_count * hidden_size}, got {hidden_states.shape[-1]}"
            )
        key = key.reshape(token_count, hc_count, hidden_size)
        query = hidden_states.reshape(token_count, hc_count, hidden_size)
        key_normed = self._apply_ple_norm(self.norm_key, key)
        del key
        query_normed = self._apply_ple_norm(self.norm_query, query)
        del query
        fused_kq = False
        if envs.SGLANG_ENABLE_QWEN4_PLE_FUSION.get() and token_count <= 16384:
            from sglang.srt.layers.qwen4_ple import (
                can_fuse_qwen4_kq_gate_value,
                fused_qwen4_kq_gate_value,
            )

            fused_kq = can_fuse_qwen4_kq_gate_value(key_normed, query_normed, value)
        if fused_kq:
            gated_value = fused_qwen4_kq_gate_value(key_normed, query_normed, value)
            del key_normed, query_normed, value
        else:
            gate = (key_normed * query_normed).sum(dim=-1, keepdim=True)
            del key_normed, query_normed
            gate = gate / math.sqrt(hidden_size)
            fused_gate_value = False
            if batch.use_decode_fast_path or batch.use_verify_fast_path:
                from sglang.srt.layers.qwen4_ple import (
                    can_fuse_qwen4_gate_value,
                    fused_qwen4_gate_value,
                )

                fused_gate_value = can_fuse_qwen4_gate_value(gate, value)
            if fused_gate_value:
                gated_value = fused_qwen4_gate_value(gate, value)
            else:
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                gate = torch.sigmoid(gate)
                gated_value = gate * value.unsqueeze(-2)
            del gate, value
        gated_value_normed = self._apply_ple_norm(self.norm_conv, gated_value)
        gated_value = gated_value.flatten(-2)
        gated_value_normed = gated_value_normed.flatten(-2)
        conv_output = self._short_conv(
            gated_value_normed,
            forward_batch,
            batch,
        )
        del gated_value_normed
        gated_value.add_(conv_output)
        del conv_output
        output = gated_value
        if not (batch.use_decode_fast_path or batch.use_verify_fast_path):
            assert batch.valid_tokens is not None
            output.masked_fill_(~batch.valid_tokens.unsqueeze(-1), 0)
        return _pad_token_rows(output, batch.physical_tokens)


class Qwen4ExpLayerExtensionMixin:
    def _init_qwen4_exp_layer_extensions(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.ple = None

        for attr_name in (
            "input_layernorm",
            "post_attention_layernorm",
            "layer_communicator",
        ):
            if hasattr(self, attr_name):
                delattr(self, attr_name)

        if (layer_id + 1) in config.ple_layer_ids:
            ple_layer_ids_sorted = sorted(set(config.ple_layer_ids))
            ple_layer_index = {
                abs_id: index for index, abs_id in enumerate(ple_layer_ids_sorted)
            }[layer_id + 1]
            # PLE is a sibling of the attn block (self.ple), so strip the block-type
            # segment like the dense mlp; else quant prefix misses ckpt skip-list → NaN.
            ple_prefix = prefix.replace(".linear_attn", "").replace(".self_attn", "")
            self.ple = Qwen4ExpPLELayer(
                config,
                quant_config=quant_config,
                prefix=f"{ple_prefix}.ple" if ple_prefix else "ple",
                layer_id=layer_id,
                ple_layer_index=ple_layer_index,
            )

        hc_config = HyperConnectionConfig(
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
            params_dtype=torch.get_default_dtype(),
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.attn_hyper_connection = GatedResidual(
            hc_config,
            use_mix=True,
            use_combine=True,
        )
        self.mlp_hyper_connection = GatedResidual(
            hc_config,
            use_mix=True,
            use_combine=True,
        )

    def _prepare_qwen4_exp_attn(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        *,
        ple_batch: Optional[_PLEBatch],
        sp_hc_enter: bool = False,
        sp_hc_active: bool = False,
        branch_hc_enter: bool = False,
        branch_hc_active: bool = False,
    ):
        if branch_hc_active and not branch_hc_enter:
            # Already branch-sharded: hidden_states=res_r, residual=normed_r ([M, 2560])
            return self.attn_hyper_connection.mix_branch(hidden_states, residual)

        hc_dim = self.hc_count * self.hidden_size
        if hidden_states.shape[-1] != hc_dim:
            assert hidden_states.shape[-1] == self.hidden_size
            hidden_states = torch.cat(
                [hidden_states for _ in range(self.hc_count)], dim=-1
            )

        if self.ple is not None:
            if ple_batch is None:
                if not _get_ple_forward_mode(forward_batch).is_idle():
                    raise RuntimeError(
                        "non-idle Qwen4 PLE forward is missing its batch"
                    )
                self.ple.forward_idle(forward_batch)
            else:
                ple_query = (
                    hidden_states if residual is None else hidden_states + residual
                )
                hidden_states = hidden_states + self.ple(
                    ple_query, forward_batch, ple_batch
                )

        if branch_hc_enter:
            from sglang.jit_kernel import sm70_nv2_p2p as nv2

            res_r, normed_r = nv2.branch_hc_enter_f16(
                hidden_states,
                self.attn_hyper_connection._branch_gamma_r,
                self.attn_hyper_connection.hc_norm.variance_epsilon,
            )
            return self.attn_hyper_connection.mix_branch(res_r, normed_r)

        if sp_hc_enter:
            tp_group = get_tp_group()
            t_local = hidden_states.shape[0] // tp_group.world_size
            rank = tp_group.rank_in_group
            hidden_states = hidden_states[
                rank * t_local : (rank + 1) * t_local
            ].contiguous()

        _pre_normed = (
            residual
            if (residual is not None and not sp_hc_enter and self.ple is None)
            else None
        )
        hidden_states, residual = self.attn_hyper_connection.mix(
            hidden_states, normed_input=_pre_normed, all_gather_sp=sp_hc_active
        )
        if sp_hc_active and hidden_states.shape[0] == residual[0].shape[0]:
            tp_group = get_tp_group()
            gathered = torch.empty(
                (hidden_states.shape[0] * tp_group.world_size, hidden_states.shape[-1]),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            tp_group.all_gather_into_tensor(gathered, hidden_states.contiguous())
            hidden_states = gathered
        return hidden_states, residual

    def _prepare_qwen4_exp_mlp(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        *,
        sp_hc_active: bool = False,
        branch_hc_active: bool = False,
    ):
        if branch_hc_active:
            from sglang.jit_kernel import sm70_nv2_p2p as nv2

            res_r, gate_r = residual
            res_r, normed_r = nv2.push_ar_branch_combine_norm_f16(
                hidden_states,
                res_r,
                gate_r,
                self.mlp_hyper_connection._branch_gamma_r,
                self.mlp_hyper_connection.hc_norm.variance_epsilon,
            )
            return self.mlp_hyper_connection.mix_branch(res_r, normed_r)

        if not forward_batch.forward_mode.is_idle():
            if sp_hc_active:
                tp_group = get_tp_group()
                t_local = hidden_states.shape[0] // tp_group.world_size
                reduced_local = torch.empty(
                    (t_local, hidden_states.shape[-1]),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
                tp_group.reduce_scatter_tensor(
                    reduced_local, hidden_states.contiguous()
                )
                hidden_states = reduced_local
            else:
                hidden_states = attn_tp_all_reduce(hidden_states)
        combined = self.attn_hyper_connection.combine_and_norm(
            hidden_states, residual, self.mlp_hyper_connection.hc_norm
        )
        if combined is None:
            hidden_states = self.attn_hyper_connection.combine(hidden_states, residual)
            hidden_states, residual = self.mlp_hyper_connection.mix(
                hidden_states, all_gather_sp=sp_hc_active
            )
        else:
            hidden_states, normalized = combined
            hidden_states, residual = self.mlp_hyper_connection.mix(
                hidden_states, normed_input=normalized, all_gather_sp=sp_hc_active
            )
        if sp_hc_active and hidden_states.shape[0] == residual[0].shape[0]:
            tp_group = get_tp_group()
            gathered = torch.empty(
                (hidden_states.shape[0] * tp_group.world_size, hidden_states.shape[-1]),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            tp_group.all_gather_into_tensor(gathered, hidden_states.contiguous())
            hidden_states = gathered
        return hidden_states, residual

    def _qwen4_exp_use_dp_moe_gather(self) -> bool:
        return get_attention_dp_size() > 1 and get_moe_a2a_backend().is_none()

    def _qwen4_exp_use_attn_tp_a2a_scatter(self) -> bool:
        return get_attention_tp_size() > 1 and not get_moe_a2a_backend().is_none()

    def _run_qwen4_exp_mlp(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        sp_hc_active: bool = False,
        branch_hc_active: bool = False,
    ) -> torch.Tensor:
        if not self.config.num_experts:
            if branch_hc_active:
                return self.mlp(hidden_states, use_reduce_scatter=True)
            if sp_hc_active:
                hidden_states = self.mlp(hidden_states, use_reduce_scatter=True)
                tp_group = get_tp_group()
                t_local = hidden_states.shape[0] // tp_group.world_size
                reduced_local = torch.empty(
                    (t_local, hidden_states.shape[-1]),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
                tp_group.reduce_scatter_tensor(
                    reduced_local, hidden_states.contiguous()
                )
                return reduced_local
            return self.mlp(hidden_states)

        use_dp_moe_gather = self._qwen4_exp_use_dp_moe_gather()
        use_attn_tp_a2a_scatter = self._qwen4_exp_use_attn_tp_a2a_scatter()

        if use_dp_moe_gather:
            hidden_states, local_hidden_states = (
                get_global_dp_buffer(get_tp_group()),
                hidden_states,
            )
            dp_gather_replicate(hidden_states, local_hidden_states, forward_batch)
        elif hidden_states.shape[0] == 0 and get_moe_a2a_backend().is_none():
            # Only safe to short-circuit an empty batch when the MoE holds no collective;
            # under deepep an idle DP rank must still join dispatch/combine or peers hang.
            return hidden_states

        attn_tp_chunks = None
        if use_attn_tp_a2a_scatter:
            attn_tp_size = get_attention_tp_size()
            attn_tp_chunks = list(hidden_states.tensor_split(attn_tp_size))
            hidden_states = attn_tp_chunks[get_attention_tp_rank()].contiguous()

        _in_tokens = hidden_states.shape[0]
        if sp_hc_active:
            from sglang.jit_kernel import sm70_nv2_p2p as _nv2
            _nv2.set_allow_moe_rs(True)
        try:
            hidden_states = self.mlp(
                hidden_states,
                forward_batch,
                use_reduce_scatter=(sp_hc_active or branch_hc_active),
            )
        finally:
            if sp_hc_active:
                from sglang.jit_kernel import sm70_nv2_p2p as _nv2
                _nv2.set_allow_moe_rs(False)
        if sp_hc_active:
            tp_group = get_tp_group()
            t_local = _in_tokens // tp_group.world_size
            if hidden_states.shape[0] != t_local:
                reduced_local = torch.empty(
                    (t_local, hidden_states.shape[-1]),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
                tp_group.reduce_scatter_tensor(reduced_local, hidden_states.contiguous())
                hidden_states = reduced_local

        if use_dp_moe_gather:
            hidden_states, global_hidden_states = (
                get_local_dp_buffer(get_tp_group()),
                hidden_states,
            )
            if should_use_dp_reduce_scatterv():
                get_tp_group().reduce_scatterv(
                    global_hidden_states,
                    output=hidden_states,
                    sizes=get_dp_global_num_tokens(),
                )
            else:
                dp_scatter(hidden_states, global_hidden_states, forward_batch)
        elif use_attn_tp_a2a_scatter:
            assert attn_tp_chunks is not None
            gathered = [torch.empty_like(t) for t in attn_tp_chunks]
            attn_tp_all_gather(gathered, hidden_states.contiguous())
            hidden_states = torch.cat(gathered)

        return hidden_states

    def _postprocess_qwen4_exp_layer(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        *,
        branch_hc_active: bool = False,
        branch_hc_next_gamma_r: Optional[torch.Tensor] = None,
        sp_hc_next_norm=None,
    ):
        if branch_hc_active:
            from sglang.jit_kernel import sm70_nv2_p2p as nv2

            res_r, gate_r = residual
            return nv2.push_ar_branch_combine_norm_f16(
                hidden_states,
                res_r,
                gate_r,
                branch_hc_next_gamma_r,
                self.mlp_hyper_connection.hc_norm.variance_epsilon,
            )
        if sp_hc_next_norm is not None:
            combined = self.mlp_hyper_connection.combine_and_norm(
                hidden_states, residual, sp_hc_next_norm
            )
            if combined is not None:
                return combined
        hidden_states = self.mlp_hyper_connection.combine(hidden_states, residual)
        return hidden_states, None


class Qwen4ExpLinearDecoderLayer(
    Qwen4ExpLayerExtensionMixin, Qwen3_5LinearDecoderLayer
):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
    ) -> None:
        super().__init__(config, layer_id, quant_config, prefix, alt_stream, is_nextn)
        self._init_qwen4_exp_layer_extensions(config, layer_id, quant_config, prefix)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        **kwargs,
    ):
        forward_batch = kwargs.get("forward_batch", None)

        sp_hc_enter = kwargs.get("sp_hc_enter", False)
        sp_hc_active = kwargs.get("sp_hc_active", False)
        branch_hc_enter = kwargs.get("branch_hc_enter", False)
        branch_hc_active = kwargs.get("branch_hc_active", False)
        hidden_states, residual = self._prepare_qwen4_exp_attn(
            hidden_states,
            residual,
            forward_batch,
            ple_batch=kwargs.get("ple_batch"),
            sp_hc_enter=sp_hc_enter,
            sp_hc_active=sp_hc_active,
            branch_hc_enter=branch_hc_enter,
            branch_hc_active=branch_hc_active,
        )

        if sp_hc_active:
            _mlp_idx = getattr(self.mlp_hyper_connection, "_sm70_branch_arena_idx", -1)
            if _mlp_idx >= 0:
                from sglang.jit_kernel import sm70_nv2_p2p as _nv2
                _nv2.prefetch_hc_weights(_mlp_idx, 1)

        if not forward_batch.forward_mode.is_idle():
            hidden_states = self.linear_attn(hidden_states, forward_batch)

        hidden_states, residual = self._prepare_qwen4_exp_mlp(
            hidden_states,
            residual,
            forward_batch,
            sp_hc_active=sp_hc_active,
            branch_hc_active=branch_hc_active,
        )
        _sp_next_idx = kwargs.get("sp_hc_next_arena_idx", -1)
        if _sp_next_idx >= 0:
            from sglang.jit_kernel import sm70_nv2_p2p as _nv2
            _nv2.prefetch_hc_weights(_sp_next_idx, 0)

        hidden_states = self._run_qwen4_exp_mlp(
            hidden_states,
            forward_batch,
            sp_hc_active=sp_hc_active,
            branch_hc_active=branch_hc_active,
        )
        return self._postprocess_qwen4_exp_layer(
            hidden_states,
            residual,
            forward_batch,
            branch_hc_active=branch_hc_active,
            branch_hc_next_gamma_r=kwargs.get("branch_hc_next_gamma_r"),
            sp_hc_next_norm=kwargs.get("sp_hc_next_norm"),
        )


def _round_to_e4m3fn_f32(x: torch.Tensor) -> torch.Tensor:
    """Round positive float32 values in [2^-9, 448] to IEEE E4M3FN representable values (SM70-safe)."""
    x = x.clamp(min=2.0 ** -9, max=448.0)
    exp = torch.floor(torch.log2(x)).clamp(min=-6.0)
    step = torch.pow(2.0, exp - 3.0)
    return torch.round(x / step) * step


def _kv_fp4_round_trip(x: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Block-16 NVFP4 compressed-KV fake quantization matching Qwen4 training (SM70-safe)."""
    orig_shape = x.shape
    orig_dtype = x.dtype
    v = x.float().reshape(-1, 16)
    amax = v.abs().amax(dim=-1, keepdim=True)
    scale = _round_to_e4m3fn_f32(amax * (1.0 / 6.0))
    s = (v / scale).clamp(-6.0, 6.0)
    mag = s.abs()
    step = torch.where(mag < 2.0, 0.5, torch.where(mag < 4.0, 1.0, 2.0))
    q = torch.round(mag / step) * step * torch.sign(s)
    return (q * scale).to(orig_dtype).reshape(orig_shape)


class Qwen4ExpAttentionDecoderLayer(
    Qwen4ExpLayerExtensionMixin, Qwen3_5AttentionDecoderLayer
):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
    ) -> None:
        config.attn_output_gate = True
        super().__init__(config, layer_id, quant_config, prefix, alt_stream, is_nextn)
        self._is_nextn = is_nextn
        from sglang.srt.layers.attention.qsa.config import is_qwen_qsa
        from sglang.srt.layers.attention.qsa.glue import build_qsa_indexer

        self.is_qsa = is_qwen_qsa(config)
        self.kv_fp4_quant = (
            getattr(config, 'source_model_type', None) in QWEN4_MODEL_TYPES
            and os.environ.get('SGLANG_QWEN4_KV_FP4_FAKE_QUANT', '1') != '0'
        )
        if self.is_qsa:
            self.indexer = build_qsa_indexer(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=f"{prefix}.indexer" if prefix else "indexer",
                rotary_emb=self.rotary_emb,
            )
        self._init_qwen4_exp_layer_extensions(config, layer_id, quant_config, prefix)

    def _mtp_prune_row_indices(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> Optional[torch.Tensor]:
        """Return the per-request anchor row indices to keep after KV/indexer write.

        The MTP model has a single full-attention layer with no recurrent state.
        All tokens must still populate K/V and compressed indexer keys, but only
        one anchor token per request is consumed downstream (attention output,
        o_proj, HC2, 512-expert MoE, final norm, and lm_head).
        """
        if (
            not self._is_nextn
            or not self.is_qsa
            or self.ple is not None
            or not hidden_states.is_cuda
            or os.environ.get("SGLANG_SM70_MTP_TAIL_PRUNE", "1") != "1"
            or forward_batch.forward_mode.is_idle()
            or getattr(forward_batch, "return_logprob", False)
            or is_dp_attention_enabled()
            or not _q4_is_sm70(hidden_states.device)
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
            uniform_dtn = (
                num_tok == bs * dtn
                and (
                    ext_cpu is None
                    or (len(ext_cpu) >= bs and all(x == dtn for x in ext_cpu[:bs]))
                )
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
                block_ends - (req_ext_lens_i64 - num_accept[:bs].long())
            ).clamp(min=0, max=num_tok - 1)
        return None

    def _compute_qsa_topk_indices(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        select_row_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from sglang.srt.layers.attention.qsa.glue import (
            get_qsa_indexer_metadata,
            resolve_qsa_sparse_backend,
        )
        from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
            use_sm70_qsa_dense_prefill,
        )

        backend = get_attn_backend()
        sparse_backend = resolve_qsa_sparse_backend(backend)
        should_reuse = getattr(sparse_backend, "should_reuse_mtp_sparse_indices", None)
        if should_reuse is not None and should_reuse(forward_batch):
            # MTP decode steps reuse the draft-extend's target-aligned
            # selection; the indexer never runs inside the decode graph.
            return sparse_backend.lookup_mtp_sparse_indices(
                forward_batch, self.layer_id
            )
        indexer_metadata = get_qsa_indexer_metadata(
            backend, self.layer_id, forward_batch
        )
        should_capture = getattr(
            sparse_backend, "should_capture_mtp_sparse_indices", None
        )
        capture_indices = should_capture is not None and should_capture(forward_batch)
        indexer_kwargs = {}
        if select_row_indices is not None and isinstance(self.indexer, QSAIndexer):
            indexer_kwargs["select_row_indices"] = select_row_indices
        elif (
            isinstance(self.indexer, QSAIndexer)
            and not capture_indices
            and use_sm70_qsa_dense_prefill(forward_batch, hidden_states.device)
        ):
            # MTP draft prefill seeds sparse selections for its next decode;
            # it needs the indices even when this attention pass is dense.
            indexer_kwargs["skip_prefill_selection"] = True
        if (
            not indexer_kwargs.get("skip_prefill_selection", False)
            and isinstance(self.indexer, QSAIndexer)
            and self._can_use_direct_qsa_block_indices(
                hidden_states,
                forward_batch,
                sparse_backend,
                capture_indices,
                select_row_indices,
            )
        ):
            # Feed compressed [rows, 512] block indices directly into SM70
            # decode/verify/draft_extend or grouped-12 prefill, skipping
            # expand_qsa_block_indices and [rows, 2051] materialization.
            indexer_kwargs["return_block_indices"] = True
        topk_indices = self.indexer(
            hidden_states,
            positions,
            forward_batch,
            indexer_metadata,
            **indexer_kwargs,
        )
        if capture_indices:
            sparse_backend.capture_mtp_sparse_indices(
                topk_indices,
                forward_batch,
                self.layer_id,
                metadata=indexer_metadata,
                preselected_anchors=select_row_indices,
            )
        return topk_indices

    def _can_use_direct_qsa_block_indices(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        sparse_backend: Any,
        capture_indices: bool,
        select_row_indices: Optional[torch.Tensor],
    ) -> bool:
        fwd_mode = forward_batch.forward_mode
        is_prefill_mode = fwd_mode.is_extend_without_speculative()
        is_draft_extend = getattr(fwd_mode, "is_draft_extend_v2", lambda: False)()
        is_decode_mode = (
            fwd_mode.is_decode()
            or getattr(fwd_mode, "is_target_verify", lambda: False)()
            or is_draft_extend
        )
        if (
            not (is_prefill_mode or is_decode_mode)
            or capture_indices
            or (select_row_indices is not None and not is_draft_extend)
            or not hidden_states.is_cuda
            or hidden_states.dtype != torch.float16
            or self.num_heads != 4
            or self.head_dim != 256
            or self.indexer.compress_ratio != 4
            or self.indexer.block_topk != 512
            or self.indexer.token_topk != 2048
            or sparse_backend is None
            or getattr(sparse_backend, "page_size", None) != 16
            or not _q4_is_sm70(hidden_states.device)
        ):
            return False
        if is_decode_mode:
            pool = getattr(sparse_backend, "token_to_kv_pool", None)
            if pool is None:
                return False
            k_buf = pool.get_key_buffer(self.layer_id)
            v_buf = pool.get_value_buffer(self.layer_id)
            return (
                k_buf.is_cuda
                and v_buf.is_cuda
                and k_buf.dtype == v_buf.dtype
                and k_buf.dtype in (torch.float8_e5m2, torch.float16)
                and k_buf.ndim == 3
                and k_buf.shape == v_buf.shape
                and tuple(k_buf.shape[1:]) == (1, 256)
                and os.environ.get("SGLANG_SM70_QSA_COMBINE", "1") == "1"
            )
        if (
            os.environ.get("SGLANG_SM70_QSA_GROUPED_PREFILL", "0") != "1"
            or os.environ.get("SGLANG_SM70_QSA_HMMA", "1") == "0"
            or os.environ.get("SGLANG_SM70_QSA_G12", "1") == "0"
        ):
            return False
        ext_lens = forward_batch.extend_seq_lens_cpu
        seq_lens = forward_batch.seq_lens_cpu
        if (
            ext_lens is None
            or seq_lens is None
            or len(ext_lens) == 0
            or len(ext_lens) != len(seq_lens)
            or len(ext_lens) != forward_batch.req_pool_indices.numel()
        ):
            return False
        has_prefix = False
        total_ext = 0
        for e, s in zip(ext_lens, seq_lens):
            ei, si = int(e), int(s)
            if ei < 0 or ei > 8192:
                return False
            if si > ei:
                has_prefix = True
            total_ext += ei
        if not has_prefix or total_ext <= 0:
            return False
        pool = getattr(sparse_backend, "token_to_kv_pool", None)
        if pool is None:
            return False
        k_buf = pool.get_key_buffer(self.layer_id)
        v_buf = pool.get_value_buffer(self.layer_id)
        if (
            k_buf.dtype != v_buf.dtype
            or k_buf.dtype not in (torch.float8_e5m2, torch.float16)
            or k_buf.ndim != 3
            or k_buf.shape != v_buf.shape
            or tuple(k_buf.shape[1:]) != (1, 256)
            or k_buf.shape[0] % 16 != 0
            or not k_buf.is_contiguous()
            or not v_buf.is_contiguous()
            or not (k_buf.device == hidden_states.device or k_buf.is_pinned())
        ):
            return False
        from sglang.jit_kernel import sm70_grouped_qsa_hmma as _hmma_qsa

        hmma_ext = _hmma_qsa.load_ext()
        return hmma_ext is not None and hasattr(hmma_ext, "fwd_g12")

    def _prepare_qkv_gate(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if (
            self.attn_output_gate
            and hidden_states.is_cuda
            and self.head_dim == 256
            and self.q_norm.variance_epsilon == self.k_norm.variance_epsilon
        ):
            from sglang.jit_kernel import sm70_gdn_decode as _sm70_gdn

            qkv, _ = self.qkv_proj(hidden_states)
            num_kv_heads = self.kv_size // self.head_dim
            if _sm70_gdn.can_qsa_qkv_strided_gemma_rmsnorm(
                qkv,
                self.q_norm.weight.data,
                self.k_norm.weight.data,
                self.num_heads,
                num_kv_heads,
                self.head_dim,
            ):
                q, k = _sm70_gdn.qsa_qkv_strided_gemma_rmsnorm(
                    qkv,
                    self.q_norm.weight.data,
                    self.k_norm.weight.data,
                    self.num_heads,
                    num_kv_heads,
                    eps=self.q_norm.variance_epsilon,
                )
                orig_shape = qkv.shape[:-1]
                # Keep gate as a zero-copy 3D strided view consumed directly by
                # fused_sigmoid_mul (eliminates 10x aten::copy_[[T, Hq, 256]]).
                gate = qkv[:, : self.q_size * 2].view(
                    *orig_shape, self.num_heads, self.head_dim * 2
                )[..., self.head_dim :]
                v = qkv[:, self.q_size * 2 + self.kv_size :]
                q, k = self.rotary_emb(positions, q, k)
                return q, k, v, gate
            q_gate, k, v = qkv.split(
                [self.q_size * 2, self.kv_size, self.kv_size], dim=-1
            )
            orig_shape = q_gate.shape[:-1]
            q_gate = q_gate.view(*orig_shape, self.num_heads, -1)
            q, gate = torch.chunk(q_gate, 2, dim=-1)
            q = q.reshape(*orig_shape, -1)
            q, k = self._apply_qk_norm(q, k)
            q, k = self.rotary_emb(positions, q, k)
            return q, k, v, gate
        return self.forward_prepare_native(
            positions=positions, hidden_states=hidden_states
        )

    def _apply_qk_norm(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not getattr(self, "_qk_norm_on_current_stream", False):
            return super()._apply_qk_norm(q, k)
        q_by_head = self.q_norm(q.reshape(-1, self.head_dim))
        k_by_head = self.k_norm(k.reshape(-1, self.head_dim))
        return q_by_head.view(q.shape), k_by_head.view(k.shape)

    def self_attention(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        select_row_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        overlap_indexer = (
            self.is_qsa
            and self.alt_stream is not None
            and get_is_capture_mode()
            and hidden_states.shape[0] < _QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD
        )
        attention_kwargs = {}
        if select_row_indices is not None:
            attention_kwargs["select_row_indices"] = select_row_indices
        if overlap_indexer:
            # The indexer chain reads only hidden_states/positions and writes
            # QSA-private pool buffers, so it runs concurrently with the main
            # qkv projection + norm/rope chain.
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            if select_row_indices is not None:
                select_row_indices.record_stream(self.alt_stream)
            with torch.cuda.stream(self.alt_stream):
                topk_indices = self._compute_qsa_topk_indices(
                    hidden_states,
                    positions,
                    forward_batch,
                    select_row_indices=select_row_indices,
                )

        # While the indexer occupies alt_stream, keep q/k norm and RoPE on the
        # current stream; queueing k_norm behind the indexer would make the
        # main stream wait for the whole indexer before its RoPE. Target layers
        # only: on the MTP draft layer the same reordering changed draft tokens
        # in serving (and with them the acceptance pattern), so the draft keeps
        # the parent ordering.
        self._qk_norm_on_current_stream = overlap_indexer and not self._is_nextn
        try:
            q, k, v, gate = self._prepare_qkv_gate(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )
        finally:
            self._qk_norm_on_current_stream = False

        if self.kv_fp4_quant:
            if (
                k.is_cuda
                and v.is_cuda
                and k.dtype == torch.float16
                and v.dtype == torch.float16
                and k.shape == v.shape
                and (k.shape[-1] % 16) == 0
            ):
                from sglang.jit_kernel.sm70_qwen_fusions import (
                    kv_fp4_round_trip_pair,
                )

                k, v = kv_fp4_round_trip_pair(k, v)
            else:
                k = _kv_fp4_round_trip(k, self.head_dim)
                v = _kv_fp4_round_trip(v, self.head_dim)

        if overlap_indexer:
            current_stream.wait_stream(self.alt_stream)
            # Allocated on alt_stream, consumed by attention on the current
            # stream; tell the caching allocator before alt_stream is reused.
            topk_indices.record_stream(current_stream)
            attention_kwargs["topk_indices"] = topk_indices
        elif self.is_qsa:
            attention_kwargs["topk_indices"] = self._compute_qsa_topk_indices(
                hidden_states,
                positions,
                forward_batch,
                select_row_indices=select_row_indices,
            )

        _did_set_qsa_gate = False
        _gate_for_fuse = None
        if (
            self.is_qsa
            and gate is not None
            and gate.is_cuda
            and gate.dtype == torch.float16
            and (
                forward_batch.forward_mode.is_decode()
                or getattr(forward_batch.forward_mode, "is_target_verify", lambda: False)()
                or getattr(forward_batch.forward_mode, "is_draft_extend_v2", lambda: False)()
            )
        ):
            _gate_for_fuse = gate.index_select(0, select_row_indices) if select_row_indices is not None else gate
            if _gate_for_fuse.ndim == 3 and _gate_for_fuse.stride(2) == 1:
                from sglang.jit_kernel.sm70_qsa_combine import (
                    clear_pending_qsa_gate,
                    set_pending_qsa_gate,
                    was_qsa_gate_consumed,
                )
                set_pending_qsa_gate(_gate_for_fuse)
                _did_set_qsa_gate = True
        try:
            attn_output = self.attn(q, k, v, forward_batch, **attention_kwargs)
        finally:
            if _did_set_qsa_gate:
                clear_pending_qsa_gate()
        if gate is not None and not (_did_set_qsa_gate and was_qsa_gate_consumed()):
            if _gate_for_fuse is not None:
                gate = _gate_for_fuse
            elif select_row_indices is not None:
                gate = gate.index_select(0, select_row_indices)
            if attn_output.is_cuda:
                # The strided 3D gate view feeds the kernel directly, so the
                # gate reshape copy disappears along with the sigmoid + mul.
                attn_output = fused_sigmoid_mul(attn_output, gate, inplace=True)
            else:
                gate = gate.reshape(gate.shape[0], -1) if gate.ndim == 3 else gate
                attn_output = attn_output * torch.sigmoid(gate)
        output, _ = self.o_proj(attn_output)
        return output

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        **kwargs: Any,
    ):
        sp_hc_enter = kwargs.get("sp_hc_enter", False)
        sp_hc_active = kwargs.get("sp_hc_active", False)
        branch_hc_enter = kwargs.get("branch_hc_enter", False)
        branch_hc_active = kwargs.get("branch_hc_active", False)
        hidden_states, residual = self._prepare_qwen4_exp_attn(
            hidden_states,
            residual,
            forward_batch,
            ple_batch=kwargs.get("ple_batch"),
            sp_hc_enter=sp_hc_enter,
            sp_hc_active=sp_hc_active,
            branch_hc_enter=branch_hc_enter,
            branch_hc_active=branch_hc_active,
        )

        if sp_hc_active:
            _mlp_idx = getattr(self.mlp_hyper_connection, "_sm70_branch_arena_idx", -1)
            if _mlp_idx >= 0:
                from sglang.jit_kernel import sm70_nv2_p2p as _nv2
                _nv2.prefetch_hc_weights(_mlp_idx, 1)

        prune_rows = self._mtp_prune_row_indices(hidden_states, forward_batch)
        if not forward_batch.forward_mode.is_idle():
            hidden_states = self.self_attention(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                select_row_indices=prune_rows,
            )
            if prune_rows is not None and residual is not None:
                if isinstance(residual, tuple):
                    residual = tuple(
                        r.index_select(0, prune_rows)
                        if isinstance(r, torch.Tensor)
                        else r
                        for r in residual
                    )
                else:
                    residual = residual.index_select(0, prune_rows)

        hidden_states, residual = self._prepare_qwen4_exp_mlp(
            hidden_states,
            residual,
            forward_batch,
            sp_hc_active=sp_hc_active,
            branch_hc_active=branch_hc_active,
        )
        _sp_next_idx = kwargs.get("sp_hc_next_arena_idx", -1)
        if _sp_next_idx >= 0:
            from sglang.jit_kernel import sm70_nv2_p2p as _nv2
            _nv2.prefetch_hc_weights(_sp_next_idx, 0)

        hidden_states = self._run_qwen4_exp_mlp(
            hidden_states,
            forward_batch,
            sp_hc_active=sp_hc_active,
            branch_hc_active=branch_hc_active,
        )
        return self._postprocess_qwen4_exp_layer(
            hidden_states,
            residual,
            forward_batch,
            branch_hc_active=branch_hc_active,
            branch_hc_next_gamma_r=kwargs.get("branch_hc_next_gamma_r"),
            sp_hc_next_norm=kwargs.get("sp_hc_next_norm"),
        )


ALL_DECODER_LAYER_TYPES = {
    "attention": Qwen4ExpAttentionDecoderLayer,
    "full_attention": Qwen4ExpAttentionDecoderLayer,
    "linear_attention": Qwen4ExpLinearDecoderLayer,
}


class Qwen4ExpModel(Qwen3_5ForCausalLM):
    decoder_layer_types = ALL_DECODER_LAYER_TYPES

    def _build_embed_tokens(self, config: Qwen4ExpTextConfig) -> nn.Module:
        return VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            org_num_embeddings=config.vocab_size,
            use_attn_tp_group=is_dp_attention_enabled(),
        )

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        is_nextn: bool = False,
    ) -> None:
        super().__init__(config, quant_config, prefix, is_nextn)
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.dflash_layer_ids: Tuple[int, ...] = ()
        self.has_ple = bool(config.ple_layer_ids)
        self.ple_ngram_size = int(config.ngram_size) if self.has_ple else None
        self.ple_ngram_eos_token_id = (
            int(config.eos_token_id) if self.ple_ngram_size is not None else None
        )
        if hasattr(self, "norm"):
            delattr(self, "norm")
        hc_config = HyperConnectionConfig(
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
            params_dtype=torch.get_default_dtype(),
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.hyper_connection_mixer = GatedResidual(hc_config, use_combine=False)
        self._is_nextn = is_nextn
        ple_layers = [
            idx
            for idx in range(self.start_layer, self.end_layer)
            if getattr(self.layers[idx], "ple", None) is not None
        ]
        self._sp_hc_enter_layer = (
            max(ple_layers) if ple_layers else self.start_layer
        )
        self._has_captured_layers = any(
            getattr(self.layers[idx], "_is_layer_to_capture", False)
            for idx in range(self.start_layer, self.end_layer)
        )
        # Mark post-PLE HC blocks eligible for SM70 Branch-Sharded HC (target + MTP)
        _mtp_branch_hc = (
            not self._is_nextn
            or os.environ.get("SGLANG_SM70_BRANCH_HC_MTP", "1") == "1"
        )
        if (
            _mtp_branch_hc
            and get_tp_group().world_size == 4
            and get_attention_tp_size() == 4
            and not is_dp_attention_enabled()
            and get_moe_a2a_backend().is_none()
            and not self._has_captured_layers
            and self.hc_count == 4
            and (self.hidden_size, config.hc_lowrank) in ((2560, 320), (2048, 256))
            and os.environ.get("SGLANG_SM70_BRANCH_HC", "1") == "1"
        ):
            for idx in range(self._sp_hc_enter_layer, self.end_layer):
                self.layers[idx].attn_hyper_connection._sm70_branch_hc_eligible = True
                self.layers[idx].mlp_hyper_connection._sm70_branch_hc_eligible = True
                if self._is_nextn:
                    self.layers[idx].attn_hyper_connection._sm70_branch_hc_keep_full = True
                    self.layers[idx].mlp_hyper_connection._sm70_branch_hc_keep_full = True
            self.hyper_connection_mixer._sm70_branch_hc_eligible = True
            if self._is_nextn:
                self.hyper_connection_mixer._sm70_branch_hc_keep_full = True

    def set_dflash_completed_layers_to_capture(self, layer_ids: List[int]) -> None:
        outside = [i for i in layer_ids if not self.start_layer <= i < self.end_layer]
        if outside:
            raise ValueError(
                f"DFLASH target layers {outside} are outside the layers "
                f"[{self.start_layer}, {self.end_layer}) of this pipeline stage."
            )
        self.dflash_layer_ids = tuple(int(i) for i in layer_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_tokens(input_ids)

        ple_batch = (
            _prepare_ple_batch(
                input_ids,
                forward_batch,
                ngram_size=self.ple_ngram_size,
                ngram_eos_token_id=self.ple_ngram_eos_token_id,
            )
            if self.has_ple
            else None
        )
        tp_group = get_tp_group()
        tp_size = tp_group.world_size
        _branch_hc_max_m = int(os.environ.get("SGLANG_SM70_BRANCH_HC_MAX_M", "512"))
        use_sp_hc = (
            not self._is_nextn
            and tp_size > 1
            and get_attention_tp_size() == tp_size
            and os.environ.get("SGLANG_SM70_SP_HC", "1") == "1"
            and not is_dp_attention_enabled()
            and get_moe_a2a_backend().is_none()
            and not self._has_captured_layers
            and forward_batch.forward_mode.is_extend_without_speculative()
            and not forward_batch.forward_mode.is_idle()
            and hidden_states.is_cuda
            and hidden_states.shape[0] > _branch_hc_max_m
            and hidden_states.shape[0] % tp_size == 0
            and _q4_is_sm70(hidden_states.device)
        )
        sp_enter = self._sp_hc_enter_layer
        use_branch_hc = (
            getattr(self.hyper_connection_mixer, "_sm70_branch_sharded", False)
            and not use_sp_hc
            and not forward_batch.forward_mode.is_idle()
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.float16
            and 1 <= hidden_states.shape[0] <= _branch_hc_max_m
        )

        residual = None
        aux_hidden_states = []
        aux_is_sharded = []
        try:
            for i in range(self.start_layer, self.end_layer):
                layer = self.layers[i]
                if i + 1 < self.end_layer:
                    next_ple = getattr(self.layers[i + 1], "ple", None)
                    if next_ple is not None:
                        next_ple.start_prefetch(ple_batch, forward_batch)
                b_active = use_branch_hc and i >= sp_enter
                b_next_gamma = None
                if b_active:
                    if i + 1 < self.end_layer:
                        b_next_gamma = self.layers[i + 1].attn_hyper_connection._branch_gamma_r
                    else:
                        b_next_gamma = self.hyper_connection_mixer._branch_gamma_r
                sp_next_idx = -1
                if use_sp_hc and i >= sp_enter - 1:
                    if i + 1 < self.end_layer:
                        sp_next_idx = getattr(
                            self.layers[i + 1].attn_hyper_connection, "_sm70_branch_arena_idx", -1
                        )
                    else:
                        sp_next_idx = getattr(
                            self.hyper_connection_mixer, "_sm70_branch_arena_idx", -1
                        )
                sp_next_norm = None
                if (
                    not b_active
                    and i + 1 < self.end_layer
                    and self.layers[i + 1].ple is None
                    and (not use_sp_hc or i >= sp_enter)
                ):
                    sp_next_norm = self.layers[i + 1].attn_hyper_connection.hc_norm
                with get_global_expert_distribution_recorder().with_current_layer(i):
                    hidden_states, residual = layer(
                        positions=positions,
                        hidden_states=hidden_states,
                        residual=residual,
                        forward_batch=forward_batch,
                        ple_batch=ple_batch,
                        sp_hc_enter=(use_sp_hc and i == sp_enter),
                        sp_hc_active=(use_sp_hc and i >= sp_enter),
                        sp_hc_next_arena_idx=sp_next_idx,
                        sp_hc_next_norm=sp_next_norm,
                        branch_hc_enter=(use_branch_hc and i == sp_enter),
                        branch_hc_active=b_active,
                        branch_hc_next_gamma_r=b_next_gamma,
                        captured_last_layer_outputs=(
                            aux_hidden_states
                            if getattr(layer, "_is_layer_to_capture", False)
                            else None
                        ),
                    )
                if i in self.dflash_layer_ids:
                    # DFlash2 drafters for Qwen4 are trained on layer i's completed
                    # hyper-connection streams averaged across hc_count branches.
                    if b_active:
                        from sglang.jit_kernel import sm70_nv2_p2p as _nv2

                        aux_hidden_states.append(_nv2.branch_mean_f16(hidden_states))
                        aux_is_sharded.append(False)
                    else:
                        aux_hidden_states.append(
                            hidden_states.unflatten(
                                -1, (self.hc_count, self.hidden_size)
                            ).mean(dim=-2)
                        )
                        aux_is_sharded.append(use_sp_hc and i >= sp_enter)

        except Exception:
            for _l in self.layers[self.start_layer : self.end_layer]:
                _p = getattr(_l, 'ple', None)
                if _p is not None and getattr(_p, '_prefetch_state', None) is not None:
                    _p._prefetch_state = None
            raise
        _commit_ple_batch(ple_batch, forward_batch)

        if use_branch_hc:
            from sglang.jit_kernel import sm70_nv2_p2p as nv2

            res_r, normed_r = hidden_states, residual
            hidden_states, _ = self.hyper_connection_mixer.mix_branch(res_r, normed_r)
            if self.dflash_layer_ids:
                return hidden_states, aux_hidden_states
            hc_hidden_states = nv2.branch_gather_f16(res_r)
            return hidden_states, hc_hidden_states

        if use_sp_hc:
            hc_local = hidden_states
            final_local, _ = self.hyper_connection_mixer.mix(hc_local)
            full_tokens = final_local.shape[0] * tp_size
            hidden_states = torch.empty(
                (full_tokens, final_local.shape[-1]),
                dtype=final_local.dtype,
                device=final_local.device,
            )
            from sglang.jit_kernel import sm70_nv2_p2p as _nv2
            _fl_c = final_local.contiguous()
            if _nv2.can_all_gather(hidden_states, _fl_c):
                _nv2.all_gather_f16(hidden_states, _fl_c)
            else:
                tp_group.all_gather_into_tensor(hidden_states, _fl_c)
            if self.dflash_layer_ids:
                gathered_aux = []
                for aux_t, is_sharded in zip(aux_hidden_states, aux_is_sharded):
                    if is_sharded:
                        full_aux = torch.empty(
                            (full_tokens, aux_t.shape[-1]),
                            dtype=aux_t.dtype,
                            device=aux_t.device,
                        )
                        _aux_c = aux_t.contiguous()
                        if _nv2.can_all_gather(full_aux, _aux_c):
                            _nv2.all_gather_f16(full_aux, _aux_c)
                        else:
                            tp_group.all_gather_into_tensor(full_aux, _aux_c)
                        gathered_aux.append(full_aux)
                    else:
                        gathered_aux.append(aux_t)
                return hidden_states, gathered_aux
            hc_hidden_states = torch.empty(
                (full_tokens, hc_local.shape[-1]),
                dtype=hc_local.dtype,
                device=hc_local.device,
            )
            tp_group.all_gather_into_tensor(hc_hidden_states, hc_local.contiguous())
            return hidden_states, hc_hidden_states

        hc_hidden_states = hidden_states
        hidden_states, _ = self.hyper_connection_mixer.mix(hidden_states)
        if self.dflash_layer_ids:
            return hidden_states, aux_hidden_states
        if not forward_batch.forward_mode.is_idle():
            return hidden_states, hc_hidden_states

        if len(aux_hidden_states) == 0:
            return hidden_states
        return hidden_states, aux_hidden_states


class Qwen4ExpVLModel(Qwen4ExpModel):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        self.last_hc_hidden_states = None

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[Any] = None,
        input_deepstack_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.last_hc_hidden_states = None
        # mm routine passes input_ids=None; PLE needs the real ids.
        if input_ids is None:
            input_ids = forward_batch.input_ids
        model_output = super().forward(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            inputs_embeds=input_embeds,
        )
        if isinstance(model_output, tuple):
            if self.dflash_layer_ids:
                return model_output
            hidden_states, self.last_hc_hidden_states = model_output
            return hidden_states
        return model_output


class Qwen4ExpForConditionalGeneration(Qwen3VLForConditionalGeneration):
    packed_modules_mapping = Qwen3_5ForCausalLM.packed_modules_mapping
    hf_to_sglang_mapper = None

    def __init__(
        self,
        config: Qwen4ExpConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        language_model_cls=Qwen4ExpVLModel,
    ) -> None:
        super().__init__(config, quant_config, prefix, language_model_cls)
        rope_config = getattr(self.config, "rope_parameters", None) or getattr(
            self.config, "rope_scaling", {}
        )
        self.is_mrope_enabled = (
            "mrope_section" in rope_config and not self.language_model_only
        )
        self.deepstack_visual_indexes = (
            self.visual.deepstack_visual_indexes if self.visual is not None else []
        )

    def set_dflash_layers_to_capture(self, layer_ids: List[int]) -> None:
        if not self.pp_group.is_last_rank:
            return
        if layer_ids is None:
            raise ValueError(
                "DFLASH requires explicit layer_ids for aux hidden capture."
            )
        self.capture_aux_hidden_states = True
        # No +1 shift as in Qwen3-VL: capture runs after layer k completes.
        self.model.set_dflash_completed_layers_to_capture(layer_ids)

    @torch.no_grad()
    def forward(self, *args, **kwargs):
        output = super().forward(*args, **kwargs)
        hc_hidden_states = self.model.last_hc_hidden_states
        if hc_hidden_states is not None and isinstance(output, LogitsProcessorOutput):
            output.hidden_states = hc_hidden_states
        return output

    def _load_qwen4_exp_ple_buffer(
        self,
        name: str,
        loaded_weight: torch.Tensor,
        buffers: dict,
        loaded_buffers: Set[str],
    ) -> bool:
        if ".ple.ple_embedding." not in name:
            return False
        buffer_name = name.rsplit(".", 1)[-1]
        if buffer_name.startswith("hashstats_"):
            return True
        if buffer_name == "token_lookup":
            return True
        if buffer_name not in {
            "layer_multipliers",
            "ngram_heads_offsets",
            "ngram_heads_vocab_sizes",
            "weight_scale",
        }:
            return False
        buffer = buffers.get(name)
        if buffer is None:
            return False
        if buffer.shape != loaded_weight.shape:
            raise ValueError(
                f"Shape mismatch for {name}: expected {tuple(buffer.shape)}, "
                f"got {tuple(loaded_weight.shape)}"
            )
        buffer.copy_(loaded_weight.to(device=buffer.device, dtype=buffer.dtype))
        loaded_buffers.add(name)
        return True

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
            # qwen4 checkpoints are qwen3.5 format (head-first in_proj). These merge head-first
            # into the fused in_proj_qkvz/in_proj_ba, which is correct because the linear-attn
            # layer uses Qwen3_5GatedDeltaNet (head-first forward), not qwen3-next's group-first.
            ("in_proj_qkvz.", "in_proj_qkv.", (0, 1, 2)),
            ("in_proj_qkvz.", "in_proj_z.", 3),
            ("in_proj_ba.", "in_proj_b.", 0),
            ("in_proj_ba.", "in_proj_a.", 1),
        ]

        num_experts = getattr(self.config, "num_experts", None)
        expert_params_mapping = (
            FusedMoE.make_expert_params_mapping(
                ckpt_gate_proj_name="gate_proj",
                ckpt_down_proj_name="down_proj",
                ckpt_up_proj_name="up_proj",
                num_experts=num_experts,
            )
            if num_experts is not None
            else []
        )
        fused_expert_params_mapping = [
            ("experts.w13_weight", "experts.gate_up_proj", 0, "w1"),
            ("experts.w2_weight", "experts.down_proj", 0, "w2"),
        ]
        ignore_suffixes = (
            ".bias",
            "_bias",
            ".k_scale",
            "_k_scale",
            ".v_scale",
            "_v_scale",
            ".weight_scale_inv",
            "_weight_scale_inv",
            ".input_scale_inv",
            "_input_scale_inv",
            "_weight_scale",
            "_input_scale",
        )

        def load_fused_expert_weights(
            name: str,
            params_dict: dict,
            loaded_weight: torch.Tensor,
            shard_id: str,
            num_experts: int,
        ) -> bool:
            if name not in params_dict:
                return False
            param = params_dict[name]
            weight_loader = param.weight_loader
            for expert_id in range(num_experts):
                weight_loader(
                    param,
                    loaded_weight[expert_id],
                    name,
                    shard_id,
                    expert_id,
                )
            return True

        def copy_ple_rows_to_tp_embedding(
            emb, loaded_weight: torch.Tensor, row_start: int, row_end: int
        ) -> None:
            tp_start = emb.shard_indices.org_vocab_start_index
            tp_end = emb.shard_indices.org_vocab_end_index
            ov_start = max(row_start, tp_start)
            ov_end = min(row_end, tp_end)
            if ov_start < ov_end:
                local_start = ov_start - tp_start
                src_start = ov_start - row_start
                n_rows = ov_end - ov_start
                emb.weight.data[local_start : local_start + n_rows].copy_(
                    loaded_weight[src_start : src_start + n_rows].to(
                        device=emb.weight.device, dtype=emb.weight.dtype
                    )
                )

        ple_warned_downcast = False

        def load_qwen4_exp_ple_shard(name: str, loaded_weight: torch.Tensor) -> bool:
            nonlocal ple_warned_downcast
            if ".ngram_embedding.shard_" not in name:
                return False
            import re

            match = re.search(r"\.ngram_embedding\.shard_(\d+)\.weight$", name)
            if not match:
                return False
            shard_idx = int(match.group(1))
            mod_prefix = name[: name.index(".ngram_embedding.shard_")]
            ple_mod = ple_modules.get(mod_prefix)
            if ple_mod is None:
                return False
            emb = ple_mod.ngram_embedding
            if (
                loaded_weight.dtype == torch.float8_e4m3fn
                and emb.weight.dtype != torch.float8_e4m3fn
            ):
                if isinstance(emb, Qwen4ExpPinnedHostEmbedding):
                    # offload gathers from pinned host memory; a swapped-in
                    # pageable tensor would fault in the Triton kernel.
                    raise ValueError(
                        "fp8 PLE auto-switch is unsupported with "
                        "ple_offload_embedding; set "
                        'text_config.ple_embedding_dtype="float8_e4m3fn" instead'
                    )
                logger.info(
                    "PLE embedding switched to fp8 storage: %s (%s)",
                    mod_prefix,
                    tuple(emb.weight.data.shape),
                )
                old_weight_data = emb.weight.data
                # StartupWeightLoadManager enforces tensor identity/dtype; this
                # swap breaks that contract if the model is ever enrolled.
                emb.weight = torch.nn.Parameter(
                    torch.empty_like(old_weight_data, dtype=torch.float8_e4m3fn),
                    requires_grad=False,
                )
                del old_weight_data
                # params_dict was snapshotted before the loop; drop the stale
                # entry or it pins the old bf16 storage until load end.
                params_dict.pop(f"{mod_prefix}.ngram_embedding.weight", None)
                torch.cuda.empty_cache()
            if (
                emb.weight.dtype == torch.float8_e4m3fn
                and loaded_weight.dtype != torch.float8_e4m3fn
            ):
                if not ple_warned_downcast:
                    ple_warned_downcast = True
                    logger.warning(
                        "PLE checkpoint shards are %s but the embedding storage "
                        "is fp8 (ple_embedding_dtype / fp8 quant config); "
                        "downcasting is lossy",
                        loaded_weight.dtype,
                    )
            shard_size = (
                emb.org_vocab_size + ple_num_sync_shards - 1
            ) // ple_num_sync_shards
            shard_start = shard_idx * shard_size
            actual_rows = loaded_weight.shape[0]
            shard_end = shard_start + actual_rows
            copy_ple_rows_to_tp_embedding(emb, loaded_weight, shard_start, shard_end)
            loaded_shard_params.add(f"{mod_prefix}.ngram_embedding.weight")
            return True

        params_dict = dict(self.named_parameters(remove_duplicate=False))
        buffers = dict(self.named_buffers())

        ple_modules = {
            mod_name: mod
            for mod_name, mod in self.named_modules()
            if isinstance(mod, Qwen4ExpNGramEmbedding)
        }
        text_config = getattr(self.config, "text_config", self.config)
        ple_num_sync_shards = int(
            getattr(
                text_config,
                "split_ngram_parts",
                getattr(self.config, "split_ngram_parts", 512),
            )
        )
        loaded_params: Set[str] = set()
        loaded_buffers: Set[str] = set()
        loaded_shard_params: Set[str] = set()
        skipped_visual_count = 0

        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if "mtp" in name:
                continue
            if "visual" in name and self.language_model_only:
                skipped_visual_count += 1
                continue
            if "language_model" in name:
                name = name.replace("model.language_model.", "model.")
            if ".self_attn." in name:
                name = name.replace(".self_attn", "")
            if name.endswith(".k_proj.k_scale"):
                name = name.replace(".k_proj.k_scale", ".attn.k_scale")
            elif name.endswith(".v_proj.v_scale"):
                name = name.replace(".v_proj.v_scale", ".attn.v_scale")

            if self._load_qwen4_exp_ple_buffer(
                name, loaded_weight, buffers, loaded_buffers
            ):
                continue
            if load_qwen4_exp_ple_shard(name, loaded_weight):
                continue
            if ".ple.ple_embedding.ngram_embedding." in name and name.endswith(
                ".weight"
            ):
                raise ValueError(
                    f"unsupported PLE weight layout (expected shard_N shards): {name}"
                )

            if (
                self.config.tie_word_embeddings
                and self.pp_group.is_last_rank
                and "model.embed_tokens.weight" in name
                and "lm_head.weight" in params_dict
            ):
                lm_head_param = params_dict["lm_head.weight"]
                weight_loader = getattr(
                    lm_head_param, "weight_loader", default_weight_loader
                )
                weight_loader(lm_head_param, loaded_weight)

            layer_id = get_layer_id(name)
            if layer_id is not None and (
                layer_id < self.start_layer or layer_id >= self.end_layer
            ):
                continue

            is_fused_expert = (
                "experts.gate_up_proj" in name or "experts.down_proj" in name
            )

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if "visual" in name or "mlp.experts" in name:
                    continue
                mapped_name = name.replace(weight_name, param_name)
                if (
                    mapped_name.endswith(ignore_suffixes)
                    and mapped_name not in params_dict
                ):
                    continue
                if mapped_name not in params_dict:
                    continue
                param = params_dict[mapped_name]
                param.weight_loader(param, loaded_weight, shard_id)
                name = mapped_name
                break
            else:
                is_expert_weight = False
                current_expert_params_mapping = (
                    fused_expert_params_mapping
                    if is_fused_expert
                    else expert_params_mapping
                )
                for mapping in current_expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    if "visual" in name or self.config.encoder_only:
                        continue
                    is_expert_weight = True
                    mapped_name = name.replace(weight_name, param_name)
                    if is_fused_expert:
                        if "experts.gate_up_proj" in name:
                            gate_weight, up_weight = loaded_weight.chunk(2, dim=-2)
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                gate_weight,
                                "w1",
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                up_weight,
                                "w3",
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                        else:
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                loaded_weight,
                                shard_id,
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                    else:
                        if (
                            mapped_name.endswith(ignore_suffixes)
                            and mapped_name not in params_dict
                        ):
                            continue
                        param = params_dict[mapped_name]
                        weight_loader = param.weight_loader
                        weight_loader(
                            param,
                            loaded_weight,
                            mapped_name,
                            shard_id=shard_id,
                            expert_id=expert_id,
                        )
                    name = mapped_name
                    break
                else:
                    if is_expert_weight:
                        continue
                    if "visual" in name:
                        name = name.replace("attn.qkv.", "attn.qkv_proj.")
                        name = name.replace("model.visual.", "visual.")
                    if name.endswith(ignore_suffixes) and name not in params_dict:
                        continue
                    if name.endswith("_scale") and name not in params_dict:
                        assert abs(loaded_weight.item() - 1.0) < 1e-6, (
                            f"Expected 1.0, got {loaded_weight.item()} in skipped {name}"
                        )
                        continue
                    if name in params_dict:
                        param = params_dict[name]
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, loaded_weight)
                    else:
                        logger.warning(
                            "Parameter %s not found while loading Qwen4-Exp VL weights",
                            name,
                        )
                        continue
            loaded_params.add(name)

        loaded_params.update(loaded_buffers)
        loaded_params.update(loaded_shard_params)

        if skipped_visual_count > 0:
            logger.info(
                f"[language_model_only] Qwen4 load_weights: skipped "
                f"{skipped_visual_count} visual weights"
            )

        return loaded_params

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        text_config = getattr(config, "text_config", config)
        if getattr(text_config, "num_experts", None) is None:
            return None
        return ModelConfigForExpertLocation(
            num_layers=text_config.num_hidden_layers,
            num_logical_experts=text_config.num_experts,
            num_groups=None,
        )


EntryClass = [Qwen4ExpForConditionalGeneration]
