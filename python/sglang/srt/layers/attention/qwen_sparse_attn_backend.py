"""Sparse-attention backend for Qwen4-Exp models with an indexer.

The backend is installed as the full-attention side of Qwen4-Exp's hybrid backend;
linear-attention layers continue to use GDN.
"""

from __future__ import annotations

import logging
import math
import os
from copy import copy
from functools import lru_cache
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import msgspec
import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.qsa.config import (
    QSA_VARIANT_COMPRESSED,
    is_qwen_qsa,
    parse_qsa_profile,
)
from sglang.srt.layers.attention.qsa.kernel import qsa_sparse_attention
from sglang.srt.layers.attention.qsa.metadata import (
    QSAIndexerMetadata,
    build_group_ring_slots,
    build_pending_ring_slots,
    build_rope_position_matrix,
    compressed_decode_view,
)
from sglang.srt.layers.attention.qsa.sparse_attn import (
    qwen_sparse_fa2_cu_seqlens_triton,
    qwen_sparse_kv_extraction_compact_triton,
    qwen_sparse_valid_counts_triton,
    sparse_gqa_fwd_interface_triton,
    sparse_gqa_fwd_interface_triton_ck,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode

if TYPE_CHECKING:
    from sglang.srt.speculative.spec_info import SpecInput

logger = logging.getLogger(__name__)


_TRTLLM_SPARSE_PAGE_SIZE = 64
_SM70_DENSE_PREFILL_ENV = "SGLANG_SM70_QSA_DENSE_PREFILL_MAX_TOKENS"
_sm70_dense_prefill_logged = False


_QSA_SM70_CACHE: dict[int, bool] = {}


def _is_sm70_device(device: torch.device) -> bool:
    idx = device.index if device.index is not None else 0
    v = _QSA_SM70_CACHE.get(idx)
    if v is None:
        v = torch.cuda.get_device_capability(device) == (7, 0)
        _QSA_SM70_CACHE[idx] = v
    return v


@lru_cache(maxsize=1)
def _sm70_dense_prefill_max_tokens() -> int:
    """Maximum no-prefix QSA prefill length routed through dense FA on V100."""
    raw = os.getenv(_SM70_DENSE_PREFILL_ENV, "8192")
    try:
        return max(0, int(raw))
    except ValueError as exc:
        raise ValueError(
            f"{_SM70_DENSE_PREFILL_ENV} must be an integer, got {raw!r}"
        ) from exc


def use_sm70_qsa_dense_prefill(forward_batch, device: torch.device) -> bool:
    """Share the dense routing decision with the QSA indexer.

    Compressed keys must still be updated, but scoring and selecting them is
    unnecessary when the attention backend consumes the full causal sequence.
    Use CPU scheduling metadata so this decision never synchronizes the GPU.
    """
    mode = forward_batch.forward_mode
    original_mode = getattr(forward_batch, "_original_forward_mode", mode)
    if (
        mode != ForwardMode.EXTEND
        or original_mode not in (None, ForwardMode.EXTEND)
        or device.type != "cuda"
    ):
        return False
    limit = _sm70_dense_prefill_max_tokens()
    lengths = forward_batch.seq_lens_cpu
    extend_lengths = forward_batch.extend_seq_lens_cpu
    return (
        limit > 0
        and lengths is not None
        and extend_lengths is not None
        and len(lengths) > 0
        and len(lengths) == len(extend_lengths)
        and all(int(n) == int(e) for n, e in zip(lengths, extend_lengths))
        and max(int(n) for n in lengths) <= limit
        and _is_sm70_device(device)
    )


@lru_cache(maxsize=1)
def _resolve_trtllm_sparse_decode():
    """trtllm-gen paged decode for the post-gather sparse attention.

    On Blackwell the FA4 cute varlen fallback runs a prefill-shaped kernel
    at decode row counts; the trtllm-gen decode kernel over a page-aligned
    scratch measures ~35% faster for the gather+attention pair.
    """
    from sglang.srt.utils import is_sm100_supported

    if not is_sm100_supported():
        return None
    try:
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
    except ImportError:
        return None
    return trtllm_batch_decode_with_kv_cache


@lru_cache(maxsize=1)
def _resolve_flash_attn_varlen_func():
    """The dense varlen kernel behind the packed sparse-decode fallback.

    Classic flash_attn (FA2, Ampere/Hopper) is preferred when installed;
    flash-attn-4's cute interface serves the same call shape on Blackwell.
    """
    try:
        from flash_attn import flash_attn_varlen_func

        return flash_attn_varlen_func
    except ImportError:
        pass
    try:
        # SM70 (V100) FA2 build: the stock flash-attn 2.x kernels are sm80+
        # only, so the fork ships a V100 build as a fallback.
        from flash_attn_v100 import flash_attn_varlen_func

        return flash_attn_varlen_func
    except ImportError:
        pass
    try:
        from flash_attn.cute.interface import flash_attn_varlen_func as cute_varlen_func

        def flash_attn_varlen_func(*args, **kwargs):
            output = cute_varlen_func(*args, **kwargs)
            # The cute interface returns (out, lse); lse is None here.
            return output[0] if isinstance(output, tuple) else output

        return flash_attn_varlen_func
    except ImportError as exc:
        raise ImportError(
            "QSA decode requires flash_attn (FA2) or flash-attn-4 "
            "(FA4 cute) for its packed varlen fallback."
        ) from exc


class QwenSparseAttnMetadata(msgspec.Struct, frozen=True):
    """Per-forward metadata consumed by core sparse attention."""

    sequence_lengths: torch.Tensor
    token_to_batch_idx: torch.Tensor
    token_slot_table: torch.Tensor
    indexer_metadata: QSAIndexerMetadata
    row_req_pool_indices: Optional[torch.Tensor] = None
    is_cuda_graph: bool = False
    fa2_valid_counts: Optional[torch.Tensor] = None
    fa2_cu_seqlens_k: Optional[torch.Tensor] = None
    fa2_cu_seqlens_q: Optional[torch.Tensor] = None


class QSAMTPSharedSparseIndices:
    """Target-aligned sparse selection shared across one MTP iteration.

    The draft-extend pass runs the QSA indexer on target-aligned hidden
    states; its final row per request is the freshest selection the draft
    will see this iteration.  The following speculative decode steps reuse
    that selection instead of running the indexer at all -- the draft's
    positions advance by at most speculative_num_steps tokens, so the
    captured indices stay causally valid (logical indices below a row length
    that only grows) while the indexer's QK projection, MQA logits and top-k
    disappear from the decode graph.

    Buffers are persistent and written/read via static request indices, so
    both the capture (inside the draft-extend graph) and the lookup (inside
    the decode graphs) record and replay cleanly.  Row ``num_requests`` is
    the trash row: captures for padded or degenerate requests are routed
    there (live request rows are always below ``num_requests``).
    """

    def __init__(
        self, *, layer_ids, num_requests, token_topk, tail_width, device
    ) -> None:
        self.layer_slots = {int(l): i for i, l in enumerate(sorted(layer_ids))}
        self.tail_width = tail_width
        self.trash_row = num_requests
        # Logical index 0 keeps never-captured rows (graph warmup dummies)
        # attending exactly the first token instead of an empty/invalid set.
        self.indices = torch.zeros(
            (len(self.layer_slots), num_requests + 1, token_topk + tail_width),
            dtype=torch.int32,
            device=device,
        )
        self.captured_len = torch.ones(
            (len(self.layer_slots), num_requests + 1),
            dtype=torch.int32,
            device=device,
        )
        self._tail_offsets = torch.arange(tail_width, device=device)

    def capture(
        self,
        topk_indices: torch.Tensor,
        req_pool_indices: torch.Tensor,
        captured_lens: torch.Tensor,
        layer_id: int,
    ) -> None:
        slot = self.layer_slots[int(layer_id)]
        rows = req_pool_indices.to(torch.long)
        self.indices[slot, :, : topk_indices.shape[1]].index_copy_(
            0, rows, topk_indices.to(self.indices.dtype)
        )
        self.captured_len[slot].index_copy_(0, rows, captured_lens.to(torch.int32))

    def lookup(
        self,
        req_pool_indices: torch.Tensor,
        current_positions: torch.Tensor,
        layer_id: int,
    ) -> torch.Tensor:
        """Frozen selection plus the positions drafted since the capture.

        The tail columns append exactly ``[captured_len, current_position]``
        -- disjoint from the frozen set by construction, -1 (dropped
        downstream) where the gap is shorter than the tail width.
        """
        slot = self.layer_slots[int(layer_id)]
        rows = req_pool_indices.to(torch.long)
        out = self.indices[slot, rows]
        base = self.captured_len[slot, rows].to(torch.int64)
        tail = base.unsqueeze(1) + self._tail_offsets.unsqueeze(0)
        valid = tail <= current_positions.to(torch.int64).unsqueeze(1)
        out[:, out.shape[1] - self.tail_width :] = torch.where(valid, tail, -1).to(
            out.dtype
        )
        return out


class QwenSparseAttnBackend(AttentionBackend):
    """QSA backend using trtllm-gen decode with a packed FA2/FA4 fallback."""

    # GPU-only serving: compressed addressing is arithmetic and the graph
    # replay refresh runs on device, so graphed decode iterations never need
    # the FutureMap's resolved CPU lengths.  Eager spec paths (bs above the
    # graph range, or graphs disabled) pay one explicit readback per forward
    # instead of the resolved mirror -- an accepted trade for dropping the
    # per-iteration scheduler sync on the graphed serving path.
    needs_cpu_seq_lens: bool = False

    def __init__(self, runner=None) -> None:
        self.runner = runner
        self.token_to_kv_pool = getattr(runner, "token_to_kv_pool", None)
        self.device = getattr(runner, "device", None)
        model_config = getattr(runner, "model_config", None)
        config = getattr(model_config, "hf_text_config", None)
        if config is None:
            config = getattr(model_config, "hf_config", None)
        # Normalized view of the config's QSA schema.  Compressed (Qwen4-Exp)
        # and tokenwise (Qwen3Next-DSA) variants share this backend; the
        # field reads below keep the existing Qwen4-Exp behavior unchanged.
        self.qsa_profile = parse_qsa_profile(config)
        self.max_context_len = int(getattr(model_config, "context_len", 0))
        self.page_size = int(getattr(runner, "page_size", 1))
        self.compress_ratio = (
            self.qsa_profile.compress_ratio
            if self.qsa_profile is not None
            else int(getattr(config, "indexer_compress_ratio", 4))
        )
        req_pool = getattr(runner, "req_to_token_pool", None)
        self.req_to_token = getattr(req_pool, "req_to_token", None)
        self.req_to_token_pool = req_pool
        self.forward_metadata: Optional[QwenSparseAttnMetadata] = None
        self._cuda_graph_metadata: Dict[
            Tuple[ForwardMode, int], QwenSparseAttnMetadata
        ] = {}
        self._cuda_graph_max_tokens = 0
        self._fa2_scratch: Dict[
            Tuple[int, int, torch.dtype, torch.device],
            Tuple[torch.Tensor, torch.Tensor],
        ] = {}
        self._graph_seq_lens = None
        if self.device is not None and (
            (isinstance(self.device, torch.device) and self.device.type == "cuda")
            or (isinstance(self.device, str) and self.device.startswith("cuda"))
        ):
            try:
                from sglang.srt.layers.elementwise.fast_topk import (
                    ensure_fast_topk_splitk_pool,
                )

                ensure_fast_topk_splitk_pool(torch.device(self.device))
            except Exception:
                pass
        self._graph_token_to_batch = None
        self._graph_cu_seqlens_q = None
        self._graph_fa2_valid_counts = None
        self._graph_fa2_cu_seqlens_k = None
        self._graph_write_locs = None
        self._graph_compressed_page_table = None
        self._graph_compressed_lengths = None
        self._graph_prefix_lengths = None
        self._graph_dummy_token_slot_table = None
        self._graph_dummy_out_cache_loc = None
        self._graph_row_req_pool_indices = None
        self._trtllm_sparse_tables = {}
        self._mtp_shared_sparse_indices = None
        self._trtllm_workspace = None
        self._graph_extend_lens = None
        self._graph_extend_lens_pin = None
        self._sm70_dense_decode_positions = None
        self._sm70_dense_decode_logged = False
        self._sm70_sparse_prefill_logged = False
        self._sm70_sparse_decode_logged = False

    @staticmethod
    def _is_speculative_paged_mode(forward_mode) -> bool:
        if forward_mode is None:
            return False
        return forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2()

    def _require_chain_speculation(self, forward_mode, spec_info) -> None:
        if forward_mode is None:
            return
        if forward_mode.is_target_verify():
            if int(getattr(spec_info, "topk", 1) or 1) != 1:
                raise NotImplementedError(
                    "Qwen QSA target verification supports only speculative_eagle_topk=1"
                )
            rows = int(getattr(spec_info, "draft_token_num", 0) or 0)
        elif forward_mode.is_draft_extend_v2():
            rows = int(getattr(spec_info, "num_tokens_per_req", 0) or 0)
        else:
            return
        if self.compress_ratio <= 1:
            if rows <= 0:
                raise NotImplementedError(
                    f"Tokenwise QSA {forward_mode.name} requires positive rows, got {rows}"
                )
            return
        ring_size = self.token_to_kv_pool.qsa_ring_size
        required = self.compress_ratio + rows - 1
        if rows <= 0 or required > ring_size:
            raise NotImplementedError(
                f"Qwen QSA {forward_mode.name} of {rows} rows per request needs "
                f"a pending index-key ring of at least {required} slots, but "
                f"it has {ring_size}; unresolved or oversized geometry is unsafe"
            )

    @staticmethod
    def _speculative_max_row_length(forward_batch, sequence_lengths) -> int:
        """Column bound for the token-slot gather on speculative paged rows.

        Row lengths live only on device there (they come from the batch's
        positions, which depend on the accepted-token count), so bound them
        with the host-resident request lengths plus the draft window instead
        of syncing every forward. A few extra columns are harmless; a missing
        CPU mirror falls back to one small readback.
        """
        seq_lens_cpu = forward_batch.seq_lens_cpu
        if seq_lens_cpu is None or seq_lens_cpu.numel() == 0:
            logger.warning_once(
                "QSA speculative metadata without CPU request lengths: the "
                "token-slot bound reads them back once per forward"
            )
            return max(1, int(sequence_lengths.max()))
        spec_info = forward_batch.spec_info
        # Target verification carries the pre-write request length and exposes
        # its extra window as ``draft_token_num``.  EAGLE v2 draft-extend uses
        # ``EagleDraftInput`` instead and has already advanced seq_lens_cpu to
        # the post-write length, so there is no window to add here.
        draft_window = int(getattr(spec_info, "draft_token_num", 0) or 0)
        return max(1, int(seq_lens_cpu.max()) + draft_window)

    @staticmethod
    def _speculative_row_to_request(forward_batch, num_rows: int) -> torch.Tensor:
        batch_size = int(forward_batch.req_pool_indices.numel())
        if batch_size == 0:
            if num_rows == 0:
                return torch.zeros(
                    0,
                    dtype=torch.long,
                    device=forward_batch.req_pool_indices.device,
                )
            raise ValueError(
                "QSA speculative query rows cannot be mapped to an empty batch: "
                f"rows={num_rows}"
            )
        extend_seq_lens = getattr(forward_batch, "extend_seq_lens", None)
        if extend_seq_lens is not None:
            # Draft-extend carries the accepted length per request.  DP batch
            # padding appends zero-length request rows, and DP token padding
            # appends trailing token rows that belong to no request; alias
            # those tail rows to request row 0, mirroring the CUDA-graph
            # speculative layout padding, so gathers stay in bounds.
            repeats = extend_seq_lens[:batch_size].to(dtype=torch.long)
            real_rows = int(repeats.sum().item())
            if real_rows > num_rows:
                raise ValueError(
                    "QSA speculative query rows are fewer than the extend "
                    f"mapping: rows={num_rows}, mapped={real_rows}"
                )
            row_to_request = torch.repeat_interleave(
                torch.arange(
                    batch_size,
                    dtype=torch.long,
                    device=forward_batch.req_pool_indices.device,
                ),
                repeats,
            )
            padding = num_rows - real_rows
            if padding:
                row_to_request = torch.cat(
                    [
                        row_to_request,
                        row_to_request.new_zeros(padding),
                    ]
                )
            return row_to_request
        if num_rows % batch_size != 0:
            raise ValueError(
                "QSA speculative query rows cannot be mapped to requests: "
                f"rows={num_rows}, batch={batch_size}"
            )
        return torch.arange(
            batch_size,
            dtype=torch.long,
            device=forward_batch.req_pool_indices.device,
        ).repeat_interleave(num_rows // batch_size)

    @staticmethod
    def _as_cpu_int_tensor(values, size: int) -> torch.Tensor:
        if isinstance(values, torch.Tensor):
            return values[:size].detach().cpu().to(torch.int32)
        return torch.tensor(values[:size], dtype=torch.int32)

    @classmethod
    def _graph_speculative_layout(
        cls,
        bs: int,
        num_tokens: int,
        req_pool_indices: torch.Tensor,
        seq_lens_cpu,
        forward_mode,
        spec_info,
        num_padding: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base_lengths = cls._as_cpu_int_tensor(seq_lens_cpu, bs)
        if forward_mode.is_target_verify():
            extend_len = int(spec_info.draft_token_num)
            extend_lengths = torch.full((bs,), extend_len, dtype=torch.int32)
        else:
            extend_lengths_cpu = getattr(spec_info, "extend_seq_lens_cpu", None)
            if extend_lengths_cpu is not None:
                extend_lengths = cls._as_cpu_int_tensor(extend_lengths_cpu, bs)
                if extend_lengths.numel() < bs:
                    extend_lengths = torch.cat(
                        [
                            extend_lengths,
                            torch.zeros(bs - extend_lengths.numel(), dtype=torch.int32),
                        ]
                    )
            else:
                extend_lengths = torch.full(
                    (bs,), num_tokens // max(bs, 1), dtype=torch.int32
                )
        num_padding = max(0, min(int(num_padding), bs))
        if num_padding:
            extend_lengths = extend_lengths.clone()
            extend_lengths[bs - num_padding :] = 0
        effective_lengths = (
            base_lengths + extend_lengths
            if forward_mode.is_target_verify()
            else base_lengths
        )

        row_lengths = []
        row_prefix_lengths = []
        for seq_len, extend_len in zip(
            effective_lengths.tolist(), extend_lengths.tolist()
        ):
            prefix_len = max(int(seq_len) - int(extend_len), 0)
            row_lengths.append(
                torch.arange(
                    prefix_len + 1,
                    prefix_len + int(extend_len) + 1,
                    dtype=torch.int32,
                ).clamp_max(int(seq_len))
            )
            row_prefix_lengths.append(
                torch.full((int(extend_len),), prefix_len, dtype=torch.int32)
            )
        row_lengths = (
            torch.cat(row_lengths) if row_lengths else torch.empty(0, dtype=torch.int32)
        )
        row_prefix_lengths = (
            torch.cat(row_prefix_lengths)
            if row_prefix_lengths
            else torch.empty(0, dtype=torch.int32)
        )
        actual_rows = row_lengths.numel()
        if actual_rows > num_tokens:
            raise ValueError(
                "QSA CUDA graph speculative layout has inconsistent token count: "
                f"capacity={num_tokens}, actual={actual_rows}"
            )
        repeats = extend_lengths.to(device=req_pool_indices.device, dtype=torch.long)
        row_req_pool_indices = torch.repeat_interleave(req_pool_indices[:bs], repeats)
        # Draft-extend graphs always execute the captured static token shape,
        # while a replay can contain fewer accepted tokens.  The runner packs
        # real rows first and zero-fills the tail, so give those tail rows safe
        # length/request metadata instead of requiring the dynamic row count
        # to equal the graph capacity.
        padding = num_tokens - actual_rows
        if padding:
            row_lengths = torch.cat(
                [row_lengths, torch.ones(padding, dtype=torch.int32)]
            )
            row_prefix_lengths = torch.cat(
                [row_prefix_lengths, torch.zeros(padding, dtype=torch.int32)]
            )
            dummy_req = (
                req_pool_indices[0]
                if req_pool_indices.numel()
                else torch.zeros((), dtype=torch.int32, device=req_pool_indices.device)
            )
            row_req_pool_indices = torch.cat(
                [
                    row_req_pool_indices,
                    dummy_req.to(row_req_pool_indices.dtype).expand(padding),
                ]
            )
        return row_lengths, row_req_pool_indices, row_prefix_lengths

    def _empty_metadata(self, forward_batch) -> QwenSparseAttnMetadata:
        """Well-formed zero-row metadata for IDLE/zero-request forwards."""

        device = forward_batch.seq_lens.device
        sequence_lengths = torch.zeros(0, dtype=torch.int32, device=device)
        token_to_batch_idx = torch.zeros(0, dtype=torch.int32, device=device)
        token_slot_table = torch.zeros((0, 1), dtype=torch.int32, device=device)
        out_cache_loc = getattr(forward_batch, "out_cache_loc", None)
        if out_cache_loc is None:
            out_cache_loc = torch.zeros(0, dtype=torch.int64, device=device)
        indexer_metadata = QSAIndexerMetadata(
            sequence_lengths=sequence_lengths,
            token_to_batch_idx=token_to_batch_idx,
            token_slot_table=token_slot_table,
            out_cache_loc=out_cache_loc,
            token_to_kv_pool=self.token_to_kv_pool,
            compress_ratio=self.token_to_kv_pool.qsa_compress_ratio,
            block_topk=self.token_to_kv_pool.qsa_block_topk,
        )
        return QwenSparseAttnMetadata(
            sequence_lengths=sequence_lengths,
            token_to_batch_idx=token_to_batch_idx,
            token_slot_table=token_slot_table,
            indexer_metadata=indexer_metadata,
            row_req_pool_indices=torch.zeros(0, dtype=torch.int32, device=device),
        )

    @staticmethod
    def _qsa_write_plan(
        *,
        token_slot_table,
        start_blocks,
        end_blocks,
        capacity,
        compress_ratio,
        row_token_starts=None,
        prefix_lens=None,
    ):
        """Compressed-write plan for one forward, computed entirely on device.

        Every mode reduces to "row r writes blocks [start_blocks[r],
        end_blocks[r])": decode / verify / draft-extend rows contribute the
        one block a ratio-multiple length completes, extend rows contribute
        their chunk's blocks. The rows are compacted into ``capacity``
        entries (a shape-derived worst case, so no device-to-host sync) and
        the tail is padded with row 0 / block 0 writing the reserved slot 0,
        matching the CUDA-graph path's inert-write convention.

        A group's compressed slot is its first raw slot // ratio (DSV4-style
        addressing over the page-aligned full-KV cache).
        """
        device = token_slot_table.device
        # The gathered token-slot table must cover every planned group. Its
        # width comes from a host-side length bound, so check the invariant
        # on device (async assert: no sync, still loud) rather than reading
        # past the row.
        torch._assert_async(
            (end_blocks * compress_ratio <= token_slot_table.shape[1]).all()
        )
        counts = (end_blocks - start_blocks).clamp_min(0)
        ends = torch.cumsum(counts, 0)
        starts = ends - counts
        entries = torch.arange(capacity, dtype=torch.long, device=device)
        # Which row owns each compacted entry, and its ordinal within the row.
        rows = torch.searchsorted(ends, entries, right=True)
        valid = entries < ends[-1] if counts.numel() else entries < 0
        rows = torch.where(valid, rows.clamp_max(max(counts.numel() - 1, 0)), 0)
        blocks = torch.where(valid, start_blocks[rows] + entries - starts[rows], 0)
        write_locs = torch.where(
            valid,
            token_slot_table[rows, blocks * compress_ratio].long() // compress_ratio,
            torch.zeros_like(blocks),
        ).to(torch.int32)
        group_end_positions = blocks * compress_ratio + (compress_ratio - 1)
        member_rows = None
        if row_token_starts is not None:
            # Group members as token-row indices into this forward's packed
            # tensors: the chunk is group-aligned, so the group's first
            # member sits chunk-locally at (block * ratio - prefix).
            member_rows = torch.where(
                valid,
                row_token_starts[rows] + blocks * compress_ratio - prefix_lens[rows],
                torch.zeros_like(blocks),
            )
        return write_locs, group_end_positions, rows, member_rows

    def _qsa_build_write_plan(
        self,
        *,
        forward_batch,
        speculative_paged: bool,
        token_slot_table,
        sequence_lengths,
    ):
        """Plan the compressed writes for this forward, device-side only.

        Returns (write_locs, group_end_positions, sequence_ids). The only
        per-mode part is the block range each row owns, which is device
        arithmetic over lengths the batch already carries.
        """
        ratio = self.token_to_kv_pool.qsa_compress_ratio
        lengths = sequence_lengths.long()
        end_blocks = lengths // ratio
        if forward_batch.forward_mode.is_decode() or speculative_paged:
            # A paged row compresses exactly the block its length completes;
            # its members come from the per-request pending ring.
            start_blocks = end_blocks - (lengths % ratio == 0).long()
            return self._qsa_write_plan(
                token_slot_table=token_slot_table,
                start_blocks=start_blocks,
                end_blocks=end_blocks,
                capacity=int(lengths.numel()),
                compress_ratio=ratio,
            )
        extend_lens = forward_batch.extend_seq_lens
        if extend_lens is None:
            raise ValueError("QSA extend write plan requires extend_seq_lens")
        extend_lens = extend_lens.long()[: lengths.numel()]
        prefix_lens = (lengths - extend_lens).clamp_min(0)
        # Prefix sharing is page-granular and the page is a ratio
        # multiple, so a matched prefix always covers whole groups. A
        # misaligned prefix would leave a shared group half-written.
        torch._assert_async((prefix_lens % ratio == 0).all())
        # Each row spans at most ceil(extend_len / ratio) blocks, so the
        # token count and row count bound the plan without a sync.
        capacity = int(forward_batch.input_ids.numel()) // ratio + int(lengths.numel())
        row_token_starts = torch.cumsum(extend_lens, 0) - extend_lens
        return self._qsa_write_plan(
            token_slot_table=token_slot_table,
            start_blocks=prefix_lens // ratio,
            end_blocks=end_blocks,
            capacity=capacity,
            compress_ratio=ratio,
            row_token_starts=row_token_starts,
            prefix_lens=prefix_lens,
        )

    def _metadata_from_forward_batch(self, forward_batch) -> QwenSparseAttnMetadata:
        self._require_chain_speculation(
            forward_batch.forward_mode,
            getattr(forward_batch, "spec_info", None),
        )
        if self.device is None:
            self.device = forward_batch.seq_lens.device
        if not self.max_context_len:
            self.max_context_len = self.req_to_token.shape[1]
        if forward_batch.forward_mode.is_idle() or forward_batch.seq_lens.numel() == 0:
            # DP attention runs IDLE dummy forwards on ranks without work, and
            # the MTP multi-step wrapper forwards them as zero-row DECODE
            # steps.  Model layers skip attention for these batches, but
            # metadata init is still invoked — return zero-row metadata instead
            # of falling into the extend/decode paths on empty tensors.
            return self._empty_metadata(forward_batch)
        original_mode = getattr(forward_batch, "_original_forward_mode", None)
        if original_mode is not None and self._is_speculative_paged_mode(original_mode):
            # DP MAX_LEN pseudo-extend rewrites the mode to EXTEND with
            # extend_seq_lens == 1 per request, which loses the per-request
            # draft fan-out of target_verify/draft_extend.  Refuse to guess
            # the row mapping instead of silently mis-mapping padded rows.
            raise ValueError(
                "QSA cannot build metadata for DP MAX_LEN pseudo-extend of "
                f"speculative mode {original_mode}: token rows would be "
                "mis-mapped to requests"
            )
        speculative_paged = self._is_speculative_paged_mode(forward_batch.forward_mode)
        if speculative_paged:
            logical_positions = forward_batch.positions
            if logical_positions.ndim == 2:
                logical_positions = logical_positions[0]
            logical_positions = logical_positions.flatten()
            sequence_lengths = (logical_positions + 1).to(torch.int32)
            row_to_request = self._speculative_row_to_request(
                forward_batch, logical_positions.numel()
            )
            row_req_pool_indices = forward_batch.req_pool_indices.index_select(
                0, row_to_request
            )
            max_length = self._speculative_max_row_length(
                forward_batch, sequence_lengths
            )
            token_slot_table = self.req_to_token[
                row_req_pool_indices.long(), :max_length
            ].to(torch.int32)
            token_to_batch_idx = torch.arange(
                sequence_lengths.numel(),
                device=sequence_lengths.device,
                dtype=torch.int32,
            )
        else:
            sequence_lengths = forward_batch.seq_lens.to(torch.int32)
            batch_size = sequence_lengths.numel()
            if forward_batch.seq_lens_cpu is not None:
                max_length = int(forward_batch.seq_lens_cpu[:batch_size].max())
            else:
                max_length = int(sequence_lengths.max())
            row_req_pool_indices = forward_batch.req_pool_indices[:batch_size]
            token_slot_table = self.req_to_token[
                row_req_pool_indices.long(), :max_length
            ].to(torch.int32)
            positions = forward_batch.positions
            num_position_tokens = (
                positions.shape[-1] if positions.ndim == 2 else positions.numel()
            )
            if forward_batch.forward_mode.is_decode():
                # Decode owns exactly one query row per request row.  Paged
                # QSA metadata is per query row, so a different count means a
                # padded/mixed layout whose rows cannot be mapped safely.
                if num_position_tokens != batch_size:
                    raise ValueError(
                        "QSA decode requires exactly one query row per request: "
                        f"rows={num_position_tokens}, batch={batch_size}"
                    )
                token_to_batch_idx = torch.arange(
                    batch_size,
                    device=sequence_lengths.device,
                    dtype=torch.int32,
                )
            else:
                extend_seq_lens = forward_batch.extend_seq_lens
                if extend_seq_lens is None:
                    raise ValueError("QSA extend metadata requires extend_seq_lens")
                ext_num_tokens = forward_batch.extend_num_tokens
                if batch_size == 1 and ext_num_tokens is not None:
                    token_to_batch_idx = torch.zeros(
                        (int(ext_num_tokens),),
                        device=sequence_lengths.device,
                        dtype=torch.int32,
                    )
                elif ext_num_tokens is not None:
                    token_to_batch_idx = torch.repeat_interleave(
                        torch.arange(
                            batch_size,
                            device=sequence_lengths.device,
                            dtype=torch.int32,
                        ),
                        extend_seq_lens.to(torch.long),
                        output_size=int(ext_num_tokens),
                    )
                else:
                    token_to_batch_idx = torch.repeat_interleave(
                        torch.arange(
                            batch_size,
                            device=sequence_lengths.device,
                            dtype=torch.int32,
                        ),
                        extend_seq_lens.to(torch.long),
                    )
                # DP MAX_LEN pseudo-extend pads token rows after the real
                # extend rows; the extra rows are trimmed downstream, but the
                # request mapping must never exceed the physical rows.
                if token_to_batch_idx.numel() > num_position_tokens:
                    raise ValueError(
                        "QSA extend request mapping exceeds token rows: "
                        f"mapping={token_to_batch_idx.numel()}, "
                        f"positions={num_position_tokens}"
                    )
        write_locs = None
        group_positions = None
        group_sequence_ids = None
        group_member_rows = None
        decode_page_table = None
        decode_lengths = None
        decode_logical_positions = None
        pending_ring_slots = None
        compress_group_ring_locs = None
        extend_rope_matrix = None
        if (
            self.qsa_profile is None
            or self.qsa_profile.variant == QSA_VARIANT_COMPRESSED
        ):
            write_locs, group_positions, group_sequence_ids, group_member_rows = (
                self._qsa_build_write_plan(
                    forward_batch=forward_batch,
                    speculative_paged=speculative_paged,
                    token_slot_table=token_slot_table,
                    sequence_lengths=sequence_lengths,
                )
            )
            decode_like = speculative_paged or forward_batch.forward_mode.is_decode()
            if decode_like:
                decode_logical_positions = (
                    logical_positions.to(torch.int32)
                    if speculative_paged
                    else sequence_lengths - 1
                )
                ring_logical_positions = decode_logical_positions
            else:
                extend_positions = forward_batch.positions
                if extend_positions.ndim == 2:
                    extend_positions = extend_positions[0]
                ring_logical_positions = extend_positions.flatten()[
                    : token_to_batch_idx.numel()
                ]
            if not self.should_reuse_mtp_sparse_indices(forward_batch):
                if decode_like:
                    pool = self.token_to_kv_pool
                    decode_page_table, decode_lengths = compressed_decode_view(
                        compressed_page_size=pool.qsa_compressed_page_size,
                        compress_ratio=pool.qsa_compress_ratio,
                        sequence_lengths=sequence_lengths,
                        token_slot_table=token_slot_table,
                    )
                pending_ring_slots = build_pending_ring_slots(
                    token_to_batch_idx=token_to_batch_idx,
                    req_pool_indices=row_req_pool_indices,
                    sequence_lengths=sequence_lengths,
                    logical_positions=ring_logical_positions,
                    compress_ratio=self.compress_ratio,
                    ring_size=self.token_to_kv_pool.qsa_ring_size,
                    is_extend=group_member_rows is not None,
                )
                if write_locs.numel():
                    if group_member_rows is not None:
                        rope_source = (
                            forward_batch.mrope_positions
                            if forward_batch.mrope_positions is not None
                            else forward_batch.positions
                        )
                        extend_rope_matrix = build_rope_position_matrix(
                            rope_source, token_to_batch_idx.numel()
                        )
                    else:
                        compress_group_ring_locs = build_group_ring_slots(
                            req_pool_indices=row_req_pool_indices,
                            group_end_positions=group_positions.long(),
                            sequence_ids=group_sequence_ids.long(),
                            compress_ratio=self.compress_ratio,
                            ring_size=self.token_to_kv_pool.qsa_ring_size,
                        )
        prefill_host_values = {}
        if not speculative_paged and forward_batch.seq_lens_cpu is not None:
            seq_lens_list = [int(x) for x in forward_batch.seq_lens_cpu[:batch_size]]
            prefill_host_values["sequence_lengths"] = seq_lens_list
            _has_mm_images = (
                hasattr(forward_batch, "contains_image_inputs")
                and forward_batch.contains_image_inputs()
            )
            if (
                not _has_mm_images
                and forward_batch.positions is not None
                and max_length > 0
            ):
                prefill_host_values["max_position_cpu"] = max_length - 1
        indexer_metadata = QSAIndexerMetadata(
            sequence_lengths=sequence_lengths,
            token_to_batch_idx=token_to_batch_idx,
            token_slot_table=token_slot_table,
            out_cache_loc=forward_batch.out_cache_loc,
            token_to_kv_pool=self.token_to_kv_pool,
            compress_ratio=self.token_to_kv_pool.qsa_compress_ratio,
            block_topk=self.token_to_kv_pool.qsa_block_topk,
            req_pool_indices=row_req_pool_indices,
            write_locs=write_locs,
            compress_group_positions=group_positions,
            compress_sequence_ids=group_sequence_ids,
            compress_member_rows=group_member_rows,
            decode_page_table=decode_page_table,
            decode_lengths=decode_lengths,
            decode_logical_positions=decode_logical_positions,
            pending_ring_slots=pending_ring_slots,
            compress_group_ring_locs=compress_group_ring_locs,
            extend_rope_matrix=extend_rope_matrix,
            host_values=prefill_host_values,
        )
        return QwenSparseAttnMetadata(
            sequence_lengths=sequence_lengths,
            token_to_batch_idx=token_to_batch_idx,
            token_slot_table=token_slot_table,
            indexer_metadata=indexer_metadata,
            row_req_pool_indices=row_req_pool_indices,
        )

    def init_forward_metadata(self, forward_batch):
        if forward_batch.forward_mode.is_idle():
            self.forward_metadata = None
            return
        self.forward_metadata = self._metadata_from_forward_batch(forward_batch)

    def init_forward_metadata_out_graph(
        self,
        forward_batch,
        in_capture: bool = False,
    ):
        if in_capture:
            num_tokens = (
                forward_batch.input_ids.shape[0]
                if self._is_speculative_paged_mode(forward_batch.forward_mode)
                else forward_batch.batch_size
            )
            self._capture_cuda_graph_metadata(
                bs=forward_batch.batch_size,
                num_tokens=num_tokens,
                req_pool_indices=forward_batch.req_pool_indices,
                seq_lens=forward_batch.seq_lens,
                forward_mode=forward_batch.forward_mode,
                spec_info=forward_batch.spec_info,
            )
        else:
            num_padding = getattr(forward_batch, "num_padding", None)
            self._replay_cuda_graph_metadata(
                bs=forward_batch.batch_size,
                req_pool_indices=forward_batch.req_pool_indices,
                seq_lens=forward_batch.seq_lens,
                forward_mode=forward_batch.forward_mode,
                spec_info=forward_batch.spec_info,
                seq_lens_cpu=forward_batch.seq_lens_cpu,
                num_padding=num_padding if num_padding is not None else 0,
            )

    def init_forward_metadata_capture_cuda_graph(
        self,
        bs: int,
        num_tokens: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        encoder_lens: Optional[torch.Tensor],
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
    ):
        # The fork's captured graph runner drives the legacy capture/replay
        # methods; the QSA backend stores metadata through the newer
        # out-of-graph helper, so forward to it.
        self._capture_cuda_graph_metadata(
            bs=bs,
            num_tokens=num_tokens,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            forward_mode=forward_mode,
            spec_info=spec_info,
        )

    def init_forward_metadata_replay_cuda_graph(
        self,
        bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_sum: int,
        encoder_lens: Optional[torch.Tensor],
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
        seq_lens_cpu: Optional[torch.Tensor],
    ):
        self._replay_cuda_graph_metadata(
            bs=bs,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            forward_mode=forward_mode,
            spec_info=spec_info,
            seq_lens_cpu=seq_lens_cpu,
            num_padding=0,
        )

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        if self.device is None:
            raise RuntimeError(
                "QSA backend requires a ModelRunner to initialize CUDA graph state"
            )
        self._cuda_graph_max_tokens = max_num_tokens
        max_blocks = math.ceil(self.max_context_len / self.compress_ratio)
        max_pages = max(
            1,
            math.ceil(max_blocks / getattr(self.token_to_kv_pool, "qsa_compressed_page_size", 1)),
        )
        self._graph_seq_lens = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_token_to_batch = torch.arange(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_cu_seqlens_q = torch.arange(
            max_num_tokens + 1, dtype=torch.int32, device=self.device
        )
        self._graph_fa2_valid_counts = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_fa2_cu_seqlens_k = torch.zeros(
            max_num_tokens + 1, dtype=torch.int32, device=self.device
        )
        self._graph_write_locs = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_compressed_page_table = torch.zeros(
            (max_num_tokens, max_pages), dtype=torch.int32, device=self.device
        )
        self._graph_compressed_lengths = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_prefix_lengths = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_dummy_token_slot_table = torch.zeros(
            (max_num_tokens, 1), dtype=torch.int32, device=self.device
        )
        self._graph_dummy_out_cache_loc = torch.zeros(
            max_num_tokens, dtype=torch.int64, device=self.device
        )
        self._graph_row_req_pool_indices = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_logical_positions = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_state_slots = torch.zeros(
            max_num_tokens, dtype=torch.int64, device=self.device
        )
        self._graph_ring_group_locs = torch.zeros(
            (max_num_tokens, self.compress_ratio),
            dtype=torch.int32,
            device=self.device,
        )
        # Staging for draft-extend per-request extend lengths when the
        # caller cannot hand over a GPU tensor (pinned + device pair).
        # Ping-pong the pinned half: a later replay may overwrite the
        # pinned buffer while the previous async HtoD is still queued.
        self._graph_extend_lens = torch.zeros(
            max_bs, dtype=torch.int32, device=self.device
        )
        self._graph_extend_lens_pin = [
            torch.zeros(max_bs, dtype=torch.int32, pin_memory=True) for _ in range(2)
        ]
        self._extend_lens_pin_idx = 0
        if self.compress_ratio <= 1:
            req_pool = getattr(self.runner, "req_to_token_pool", None)
            rtt = self.req_to_token if self.req_to_token is not None else getattr(req_pool, "req_to_token", None)
            if rtt is not None:
                try:
                    from sglang.srt.models.mistral_large5 import _get_ml5_graph_indexer_workspace
                    _get_ml5_graph_indexer_workspace(
                        torch.device(self.device), max_num_tokens, int(rtt.shape[1])
                    )
                except Exception:
                    pass

    def _require_compressed_cuda_graph_support(self) -> None:
        if (
            self.qsa_profile is not None
            and self.qsa_profile.variant != QSA_VARIANT_COMPRESSED
            and not self.qsa_profile.draft_extend_cuda_graph
        ):
            raise NotImplementedError(
                "QSA tokenwise CUDA-graph execution requires graph-stable "
                "indexer metadata, which is not available in this tree yet; "
                "run tokenwise QSA with --disable-cuda-graph"
            )

    def _capture_cuda_graph_metadata(
        self,
        *,
        bs,
        num_tokens,
        req_pool_indices,
        seq_lens,
        forward_mode,
        spec_info,
    ) -> None:
        self._require_compressed_cuda_graph_support()
        if self.token_to_kv_pool is None:
            self.token_to_kv_pool = getattr(self.runner, "token_to_kv_pool", None)
        if self.req_to_token is None:
            req_pool = getattr(self.runner, "req_to_token_pool", None)
            self.req_to_token = getattr(req_pool, "req_to_token", None)
            self.req_to_token_pool = req_pool
        if self._graph_seq_lens is None or self.token_to_kv_pool is None:
            raise RuntimeError("QSA CUDA graph state is not initialized")
        self._require_chain_speculation(forward_mode, spec_info)
        pool = self.token_to_kv_pool
        speculative_paged = self._is_speculative_paged_mode(forward_mode)
        metadata_rows = num_tokens if speculative_paged else bs
        if speculative_paged:
            row_lengths, row_req_pool_indices, row_prefix_lengths = (
                self._graph_speculative_layout(
                    bs,
                    num_tokens,
                    req_pool_indices,
                    seq_lens[:bs].detach().cpu(),
                    forward_mode,
                    spec_info,
                    num_padding=bs,
                )
            )
            self._graph_prefix_lengths[:metadata_rows].copy_(
                row_prefix_lengths.to(device=self.device)
            )
            self._graph_seq_lens[:metadata_rows].copy_(
                row_lengths.to(device=self.device)
            )
            self._graph_row_req_pool_indices[:metadata_rows].copy_(
                row_req_pool_indices.to(torch.int32)
            )
        else:
            self._graph_seq_lens[:bs].copy_(seq_lens[:bs].to(torch.int32))
            self._graph_row_req_pool_indices[:bs].copy_(
                req_pool_indices[:bs].to(torch.int32)
            )
            self._graph_prefix_lengths[:bs].copy_(
                (seq_lens[:bs] - 1).clamp_min(0).to(torch.int32)
            )
        indexer_metadata = QSAIndexerMetadata(
            sequence_lengths=self._graph_seq_lens[:metadata_rows],
            token_to_batch_idx=self._graph_token_to_batch[:metadata_rows],
            token_slot_table=self._graph_dummy_token_slot_table[:metadata_rows],
            out_cache_loc=self._graph_dummy_out_cache_loc[:metadata_rows],
            token_to_kv_pool=pool,
            compress_ratio=pool.qsa_compress_ratio,
            block_topk=pool.qsa_block_topk,
            req_pool_indices=self._graph_row_req_pool_indices[:metadata_rows],
            is_cuda_graph=True,
            graph_write_locs=self._graph_write_locs[:metadata_rows],
            graph_compressed_page_table=self._graph_compressed_page_table[
                :metadata_rows
            ],
            graph_compressed_lengths=self._graph_compressed_lengths[:metadata_rows],
            graph_prefix_lengths=self._graph_prefix_lengths[:metadata_rows],
            decode_logical_positions=self._graph_logical_positions[:metadata_rows],
            pending_ring_slots=self._graph_state_slots[:metadata_rows],
            graph_ring_group_locs=self._graph_ring_group_locs[:metadata_rows],
        )
        metadata = QwenSparseAttnMetadata(
            sequence_lengths=self._graph_seq_lens[:metadata_rows],
            token_to_batch_idx=self._graph_token_to_batch[:metadata_rows],
            token_slot_table=self._graph_dummy_token_slot_table[:metadata_rows],
            indexer_metadata=indexer_metadata,
            row_req_pool_indices=self._graph_row_req_pool_indices[:metadata_rows],
            is_cuda_graph=True,
            fa2_valid_counts=self._graph_fa2_valid_counts[:metadata_rows],
            fa2_cu_seqlens_k=self._graph_fa2_cu_seqlens_k[: metadata_rows + 1],
            fa2_cu_seqlens_q=self._graph_cu_seqlens_q[: metadata_rows + 1],
        )
        self._cuda_graph_metadata[(forward_mode, bs)] = metadata
        self.forward_metadata = metadata

    def _replay_cuda_graph_metadata(
        self,
        *,
        bs,
        req_pool_indices,
        seq_lens,
        forward_mode,
        spec_info,
        seq_lens_cpu,
        num_padding: int = 0,
    ) -> None:
        self._require_chain_speculation(forward_mode, spec_info)
        metadata = self._cuda_graph_metadata[(forward_mode, bs)]
        # Compressed addressing is arithmetic over req_to_token; pure reads below.
        if self._can_replay_with_gpu_kernels(metadata, seq_lens):
            self._replay_cuda_graph_metadata_gpu(
                metadata,
                bs=bs,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                forward_mode=forward_mode,
                spec_info=spec_info,
                seq_lens_cpu=seq_lens_cpu,
                num_padding=num_padding,
            )
            self.forward_metadata = metadata
            return
        if seq_lens.is_cuda and metadata.indexer_metadata.compress_ratio <= 1:
            # 100% GPU-only DSA (compress_ratio==1) graph replay: zero .cpu() sync,
            # zero Python _graph_speculative_layout loop -> eliminates 4-5ms decode bubble!
            indexer = metadata.indexer_metadata
            speculative = self._is_speculative_paged_mode(forward_mode)
            num_rows = metadata.sequence_lengths.numel() if speculative else bs
            pad = max(0, min(int(num_padding or 0), bs))
            if not speculative and pad == 0:
                sl = seq_lens[:bs].to(torch.int32)
                pref = (sl - 1).clamp_min(0)
                metadata.sequence_lengths.copy_(sl)
                metadata.row_req_pool_indices.copy_(req_pool_indices[:bs].to(torch.int32))
                indexer.graph_prefix_lengths.copy_(pref)
                indexer.decode_logical_positions.copy_(pref)
            elif (
                speculative
                and forward_mode.is_target_verify()
                and int(spec_info.draft_token_num) == 1
                and pad == 0
                and num_rows == bs
            ):
                sl = seq_lens[:bs].to(torch.int32)
                metadata.sequence_lengths.copy_(sl + 1)
                metadata.row_req_pool_indices.copy_(req_pool_indices[:bs].to(torch.int32))
                indexer.graph_prefix_lengths.copy_(sl)
                indexer.decode_logical_positions.copy_(sl.clamp_min(0))
            else:
                from sglang.srt.layers.attention.qsa.graph_metadata import (
                    _qsa_graph_layout_kernel,
                )

                if speculative:
                    if forward_mode.is_target_verify():
                        mode = 1
                        extend_lens = None
                        extend_len = int(spec_info.draft_token_num)
                    else:
                        mode = 2
                        extend_len = 0
                        extend_lens = self._stage_extend_lens(spec_info, bs, num_rows)
                else:
                    mode = 0
                    extend_lens = None
                    extend_len = 0
                _qsa_graph_layout_kernel[(bs + 1,)](
                    seq_lens,
                    req_pool_indices,
                    extend_lens if extend_lens is not None else metadata.sequence_lengths,
                    metadata.sequence_lengths,
                    indexer.graph_prefix_lengths,
                    metadata.row_req_pool_indices,
                    bs,
                    num_rows,
                    pad,
                    extend_len,
                    MODE=mode,
                    num_warps=1,
                )
                indexer.decode_logical_positions.copy_(
                    (metadata.sequence_lengths - 1).clamp_min(0)
                )
            self.forward_metadata = metadata
            return
        if seq_lens_cpu is None:
            # Host-fallback staging only (non-CUDA pools): an explicit
            # slow-path readback, never the serving path.
            seq_lens_cpu = seq_lens[:bs].cpu()
        if self._is_speculative_paged_mode(forward_mode):
            row_lengths, row_req_pool_indices, row_prefix_lengths = (
                self._graph_speculative_layout(
                    bs,
                    metadata.sequence_lengths.numel(),
                    req_pool_indices,
                    seq_lens_cpu,
                    forward_mode,
                    spec_info,
                    num_padding=num_padding or 0,
                )
            )
            metadata.sequence_lengths.copy_(row_lengths.to(device=self.device))
            metadata.row_req_pool_indices.copy_(row_req_pool_indices.to(torch.int32))
            metadata.indexer_metadata.graph_prefix_lengths.copy_(
                row_prefix_lengths.to(device=self.device)
            )
        else:
            metadata.sequence_lengths.copy_(seq_lens[:bs].to(torch.int32))
            metadata.row_req_pool_indices.copy_(req_pool_indices[:bs].to(torch.int32))
            metadata.indexer_metadata.graph_prefix_lengths.copy_(
                (seq_lens[:bs] - 1).clamp_min(0).to(torch.int32)
            )
        self._update_qsa_cuda_graph_metadata(
            metadata.indexer_metadata, metadata.row_req_pool_indices
        )
        self.forward_metadata = metadata

    def _can_replay_with_gpu_kernels(self, metadata, seq_lens) -> bool:
        if self.req_to_token is None:
            return False
        from sglang.srt.layers.attention.qsa.graph_metadata import (
            supports_graph_metadata_kernels,
        )

        return seq_lens.is_cuda and supports_graph_metadata_kernels(
            metadata.indexer_metadata.token_to_kv_pool, seq_lens.device
        )

    def _stage_extend_lens(self, spec_info, bs: int, num_tokens: int):
        """GPU per-request extend lengths for draft-extend replays.

        Prefer the runner-provided device tensor; otherwise stage the CPU
        mirror through ping-ponged pinned buffers with an async HtoD copy
        (alternating halves keeps a later overwrite from racing the
        previous buffer's queued HtoD).
        """

        extend_lens = getattr(spec_info, "extend_seq_lens_tensor", None)
        if extend_lens is not None and extend_lens.numel() >= bs:
            return extend_lens[:bs]
        pin = self._graph_extend_lens_pin[self._extend_lens_pin_idx]
        self._extend_lens_pin_idx = 1 - self._extend_lens_pin_idx
        values = getattr(spec_info, "extend_seq_lens_cpu", None)
        if values is None:
            # Mirrors the legacy fallback: an even per-request share of the
            # captured token capacity.
            pin[:bs].fill_(num_tokens // max(bs, 1))
        elif isinstance(values, torch.Tensor):
            pin[:bs].copy_(values[:bs].to(torch.int32))
        else:
            pin[:bs].copy_(torch.tensor(values[:bs], dtype=torch.int32))
        staged = self._graph_extend_lens
        staged[:bs].copy_(pin[:bs], non_blocking=True)
        return staged[:bs]

    def _replay_cuda_graph_metadata_gpu(
        self,
        metadata,
        *,
        bs,
        req_pool_indices,
        seq_lens,
        forward_mode,
        spec_info,
        seq_lens_cpu,
        num_padding: int = 0,
    ) -> None:
        """Sync-free graph replay metadata refresh (CUDA pools only).

        Compressed slots are arithmetic over req_to_token; the recorded kernels
        then rebuild every per-row graph buffer on-GPU from lengths plus
        the sidecar — no allocation, no reserve, no copy-on-write.
        """

        from sglang.srt.layers.attention.qsa.graph_metadata import (
            launch_graph_metadata,
        )

        indexer = metadata.indexer_metadata
        pool = indexer.token_to_kv_pool
        speculative = self._is_speculative_paged_mode(forward_mode)
        num_rows = metadata.sequence_lengths.numel() if speculative else bs
        num_padding = max(0, min(int(num_padding or 0), bs))
        if bs <= 0 or num_rows <= 0:
            return

        if speculative:
            if forward_mode.is_target_verify():
                mode = 1
                extend_lens = None
                extend_len = int(spec_info.draft_token_num)
            else:
                mode = 2
                extend_len = 0
                extend_lens = self._stage_extend_lens(spec_info, bs, num_rows)
        else:
            mode = 0
            extend_lens = None
            extend_len = 0
        launch_graph_metadata(
            mode=mode,
            bs=bs,
            num_rows=num_rows,
            seq_lens=seq_lens,
            req_pool_indices=req_pool_indices,
            extend_lens=extend_lens,
            extend_len=extend_len,
            num_padding=num_padding,
            metadata=metadata,
            req_to_token=self.req_to_token,
            pool=pool,
        )

    def _update_qsa_cuda_graph_metadata(
        self, metadata: QSAIndexerMetadata, req_pool_indices: torch.Tensor
    ) -> None:
        """Legacy host-side replay refresh (non-kernel pools/devices).

        Every graph buffer is a pure arithmetic read of lengths plus the
        page-aligned req_to_token rows (compressed slot = raw slot // ratio).
        """
        if self.req_to_token is None:
            raise RuntimeError("QSA req_to_token table is not initialized")
        pool = metadata.token_to_kv_pool
        lengths = metadata.sequence_lengths.long()
        req_indices = req_pool_indices.long()
        ratio = metadata.compress_ratio
        if ratio <= 1:
            current_positions = (lengths - 1).clamp_min(0)
            metadata.decode_logical_positions.copy_(current_positions.to(torch.int32))
            return
        full_page = pool.qsa_compressed_page_size * ratio

        current_positions = (lengths - 1).clamp_min(0)
        compressed_lengths = torch.div(lengths, ratio, rounding_mode="floor")
        metadata.graph_compressed_lengths.copy_(compressed_lengths.to(torch.int32))

        # Boundary rows write their group's slot (last raw slot // ratio);
        # every other row keeps the inert reserved slot 0.
        boundary = (lengths % ratio == 0) & (lengths > 0)
        last_locs = self.req_to_token[req_indices, current_positions].long()
        write_locs = torch.where(
            boundary,
            last_locs // ratio,
            torch.zeros_like(lengths),
        )
        metadata.graph_write_locs.copy_(write_locs.to(torch.int32))

        metadata.decode_logical_positions.copy_(current_positions.to(torch.int32))
        metadata.pending_ring_slots.copy_(
            build_pending_ring_slots(
                token_to_batch_idx=metadata.token_to_batch_idx,
                req_pool_indices=req_pool_indices,
                sequence_lengths=metadata.sequence_lengths,
                logical_positions=current_positions,
                compress_ratio=ratio,
                ring_size=self.token_to_kv_pool.qsa_ring_size,
                is_extend=False,
            )
        )
        metadata.graph_ring_group_locs.copy_(
            build_group_ring_slots(
                req_pool_indices=req_pool_indices,
                group_end_positions=current_positions,
                sequence_ids=metadata.token_to_batch_idx.long(),
                compress_ratio=ratio,
                ring_size=self.token_to_kv_pool.qsa_ring_size,
            ).to(torch.int32)
        )

        # Page-table entries are full-KV page ids from the token-slot rows.
        page_table = metadata.graph_compressed_page_table
        max_pages = page_table.shape[1]
        row_width_pages = self.req_to_token.shape[1] // full_page
        num_pages = min(max_pages, row_width_pages)
        table = (
            self.req_to_token[req_indices, : num_pages * full_page : full_page].long()
            // full_page
        ).clamp_min(0)
        page_table[:, :num_pages].copy_(table.to(torch.int32))

    def get_indexer_metadata(self, layer_id: int, forward_batch):
        if self.forward_metadata is None:
            self.init_forward_metadata(forward_batch)
        assert self.forward_metadata is not None
        return self.forward_metadata.indexer_metadata

    def set_mtp_shared_sparse_indices(self, state) -> None:
        self._mtp_shared_sparse_indices = state

    def should_reuse_mtp_sparse_indices(self, forward_batch) -> bool:
        """Draft decode steps reuse the draft-extend selection."""
        return (
            self._mtp_shared_sparse_indices is not None
            and forward_batch.forward_mode.is_decode()
        )

    def should_capture_mtp_sparse_indices(self, forward_batch) -> bool:
        """Both draft-extend flavors seed the next decode loop: the post-verify
        DRAFT_EXTEND_V2 batch and the post-prefill draft extend (plain EXTEND
        on the draft runner).  DP MAX_LEN mode rewrites (idle ranks fabricate
        an EXTEND with no requests) are excluded via _original_forward_mode."""
        if self._mtp_shared_sparse_indices is None:
            return False
        if getattr(forward_batch, "_original_forward_mode", None) is not None:
            return False
        mode = forward_batch.forward_mode
        return mode.is_draft_extend_v2() or mode.is_extend_without_speculative()

    def capture_mtp_sparse_indices(
        self,
        topk_indices: torch.Tensor,
        forward_batch,
        layer_id: int,
        metadata=None,
        preselected_anchors: Optional[torch.Tensor] = None,
    ) -> None:
        """Store each request's final accepted row as the iteration seed."""
        if topk_indices.shape[0] == 0:
            return
        if metadata is None:
            metadata = self.get_indexer_metadata(layer_id, forward_batch)
        if metadata.is_cuda_graph or forward_batch.forward_mode.is_draft_extend_v2():
            self._capture_mtp_sparse_indices_from_extend_lens(
                topk_indices,
                forward_batch,
                metadata,
                layer_id,
                preselected_anchors=preselected_anchors,
            )
            return
        if metadata.req_pool_indices is None or metadata.req_pool_indices.numel() == 0:
            return
        state = self._mtp_shared_sparse_indices
        row_to_req = metadata.get_token_to_batch_idx().long()
        if preselected_anchors is not None:
            anchor_rows = preselected_anchors.long()
            req_rows = metadata.req_pool_indices[row_to_req.index_select(0, anchor_rows)]
            captured_lens = metadata.get_seqlens_expanded().index_select(0, anchor_rows)
            state.capture(topk_indices, req_rows, captured_lens, layer_id)
            return
        row_req_pool_indices = metadata.req_pool_indices[
            row_to_req[: topk_indices.shape[0]]
        ]
        is_last = torch.ones_like(row_req_pool_indices, dtype=torch.bool)
        if row_req_pool_indices.numel() > 1:
            is_last[:-1] = row_req_pool_indices[:-1] != row_req_pool_indices[1:]
        anchor_rows = is_last.nonzero().flatten()
        req_rows = row_req_pool_indices[anchor_rows]
        captured_lens = metadata.get_seqlens_expanded()[anchor_rows]
        state.capture(topk_indices[anchor_rows], req_rows, captured_lens, layer_id)

    @staticmethod
    def _capture_extend_seq_lens(forward_batch) -> torch.Tensor:
        """GPU extend lengths for speculative capture/layout, in the same
        resolution order as the mode-2 in-graph layout kernels so both read
        the SAME replay-refreshed buffer."""
        spec_info = getattr(forward_batch, "spec_info", None)
        extend_seq_lens = getattr(spec_info, "extend_seq_lens_tensor", None)
        if extend_seq_lens is None:
            extend_seq_lens = getattr(forward_batch, "extend_seq_lens", None)
        if extend_seq_lens is None:
            raise RuntimeError(
                "QSA draft-extend capture requires GPU extend lengths "
                "(spec_info.extend_seq_lens_tensor or "
                "forward_batch.extend_seq_lens)"
            )
        return extend_seq_lens

    def _capture_mtp_sparse_indices_from_extend_lens(
        self,
        topk_indices,
        forward_batch,
        metadata,
        layer_id: int,
        preselected_anchors: Optional[torch.Tensor] = None,
    ) -> None:
        """Anchor capture from per-request extend lengths (graph and eager).

        DRAFT_EXTEND_V2 rows are packed request-major in uniform
        num_window_tokens blocks ([front rows][draft-window rows], padding at
        the batch tail), so each request's last ACCEPTED row -- the
        target-aligned seed, mirroring select_index -- sits at
        block_end - (window - front - num_accept).  Requests without a real
        row (zero extend length, or the reserved req-pool slot 0 that graph
        bucket padding points at) are routed to the trash row.  Every op has
        a static shape and reads replay-refreshed buffers
        (extend_seq_lens, num_accept_tokens, req_pool_indices), so the same
        code records into the draft-extend graph.
        """

        state = self._mtp_shared_sparse_indices
        bs = int(forward_batch.batch_size)
        if bs == 0 or forward_batch.req_pool_indices.numel() < bs:
            return
        request_extend_lens = self._capture_extend_seq_lens(forward_batch)[:bs].long()
        block_ends = request_extend_lens.cumsum(0) - 1
        spec_info = forward_batch.spec_info
        num_accept_tokens = getattr(spec_info, "num_accept_tokens", None)
        if num_accept_tokens is not None and num_accept_tokens.numel() >= bs:
            # EagleDraftExtendInput carries per-request accept counts; the
            # prefill-side EXTEND spec type does not, and its rows already
            # end at the seed row (block_ends).
            front_tokens = int(spec_info.num_front_tokens)
            anchor_rows = block_ends - (
                request_extend_lens - front_tokens - num_accept_tokens[:bs].long()
            )
        else:
            anchor_rows = block_ends
        if preselected_anchors is not None:
            anchor_rows = preselected_anchors[:bs].long()
            selected_topk = topk_indices[:bs]
        else:
            anchor_rows = anchor_rows.clamp(min=0, max=topk_indices.shape[0] - 1)
            selected_topk = topk_indices.index_select(0, anchor_rows)
        req_pool_rows = forward_batch.req_pool_indices[:bs].long()
        req_rows = torch.where(
            (request_extend_lens > 0) & (req_pool_rows > 0),
            req_pool_rows,
            state.trash_row,
        )
        captured_lens = metadata.get_seqlens_expanded().index_select(0, anchor_rows)
        state.capture(
            selected_topk,
            req_rows,
            captured_lens,
            layer_id,
        )

    def lookup_mtp_sparse_indices(self, forward_batch, layer_id: int) -> torch.Tensor:
        metadata = self.get_indexer_metadata(layer_id, forward_batch)
        logical_positions = metadata.decode_logical_positions
        if logical_positions is None:
            logical_positions = metadata.get_seqlens_expanded() - 1
        return self._mtp_shared_sparse_indices.lookup(
            forward_batch.req_pool_indices,
            logical_positions,
            layer_id,
        )

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def update_verify_buffers_to_fill_after_draft(
        self, spec_info, cuda_graph_bs
    ):
        pass

    def _resolve_metadata(self, forward_batch) -> QwenSparseAttnMetadata:
        if self.forward_metadata is None:
            self.init_forward_metadata(forward_batch)
        assert self.forward_metadata is not None
        return self.forward_metadata

    @staticmethod
    def _logical_to_physical(
        logical_indices: torch.Tensor, metadata: QwenSparseAttnMetadata
    ) -> torch.Tensor:
        sequence_ids = metadata.token_to_batch_idx.long()
        if sequence_ids.numel() != logical_indices.shape[0]:
            raise ValueError("QSA top-k rows do not match query rows")
        row_lengths = metadata.sequence_lengths.to(torch.int32).index_select(
            0, sequence_ids
        )
        valid = (logical_indices >= 0) & (logical_indices < row_lengths.unsqueeze(1))
        safe = logical_indices.clamp(
            min=0, max=metadata.token_slot_table.shape[1] - 1
        ).long()
        slots = metadata.token_slot_table[sequence_ids[:, None], safe]
        return torch.where(valid, slots, torch.full_like(slots, -1)).to(torch.int32)

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer,
        forward_batch,
        save_kv_cache: bool = True,
        topk_indices: Optional[torch.Tensor] = None,
        select_row_indices: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if topk_indices is None:
            raise ValueError("QSA sparse attention requires topk_indices")
        if save_kv_cache:
            self.token_to_kv_pool.set_kv_buffer(
                layer, forward_batch.out_cache_loc, k, v
            )
        q = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        if select_row_indices is not None:
            q_sel = q.index_select(0, select_row_indices)
            if self._is_speculative_paged_mode(forward_batch.forward_mode):
                return self._forward_paged_attention(
                    q_sel,
                    layer,
                    forward_batch,
                    topk_indices,
                    select_row_indices=select_row_indices,
                )
            # Post-prefill MTP tail-only attention: full K/V has already been
            # committed above; attend only for the bs anchor (tail) rows.
            extend_lens = [int(x) for x in forward_batch.extend_seq_lens_cpu]
            sequence_lens = [int(x) for x in forward_batch.seq_lens_cpu]
            prefix_lens = [
                sequence_lens[i] - extend_lens[i] for i in range(len(extend_lens))
            ]
            if not any(prefix_lens) and use_sm70_qsa_dense_prefill(
                forward_batch, q.device
            ):
                k_3d = k.reshape(-1, layer.tp_k_head_num, layer.head_dim)
                v_3d = v.reshape(-1, layer.tp_v_head_num, layer.v_head_dim)
                outs = []
                off = 0
                for i, elen in enumerate(extend_lens):
                    qi = q_sel[i : i + 1].transpose(0, 1).unsqueeze(0)
                    ki = k_3d[off : off + elen].transpose(0, 1).unsqueeze(0)
                    vi = v_3d[off : off + elen].transpose(0, 1).unsqueeze(0)
                    if layer.tp_q_head_num != layer.tp_k_head_num:
                        rep = layer.tp_q_head_num // layer.tp_k_head_num
                        ki = ki.repeat_interleave(rep, dim=1)
                        vi = vi.repeat_interleave(rep, dim=1)
                    oi = F.scaled_dot_product_attention(
                        qi, ki, vi, scale=layer.scaling
                    )
                    outs.append(oi.squeeze(0).transpose(0, 1).reshape(1, -1))
                    off += elen
                return torch.cat(outs, dim=0)
            pool = self.token_to_kv_pool
            k_buffer = pool.get_key_buffer(layer.layer_id)
            v_buffer = pool.get_value_buffer(layer.layer_id)
            from sglang.srt.layers.attention.tilelang_fa_v100._decode_cuda import (
                sm70_cuda_qsa_decode,
            )

            bs = q_sel.shape[0]
            host_kv_cache = pool.get_host_kv_cache() if hasattr(pool, "get_host_kv_cache") else None
            layer_offset = pool.get_host_kv_layer_offset(layer.layer_id) if host_kv_cache is not None else 0
            if q_sel.shape[1] in (4, 6, 8):
                output = sm70_cuda_qsa_decode(
                    q_sel.contiguous(),
                    k_buffer,
                    v_buffer,
                    self.req_to_token_pool.req_to_token,
                    forward_batch.req_pool_indices[:bs],
                    topk_indices.to(torch.int32).contiguous(),
                    forward_batch.seq_lens[:bs],
                    layer.scaling,
                    host_kv_cache=host_kv_cache,
                    layer_offset=layer_offset,
                )
            else:
                half = q_sel.shape[1] // 2
                o0 = sm70_cuda_qsa_decode(
                    q_sel[:, :half, :].contiguous(),
                    k_buffer,
                    v_buffer,
                    self.req_to_token_pool.req_to_token,
                    forward_batch.req_pool_indices[:bs],
                    topk_indices.to(torch.int32).contiguous(),
                    forward_batch.seq_lens[:bs],
                    layer.scaling,
                    host_kv_cache=host_kv_cache,
                    layer_offset=layer_offset,
                )
                o1 = sm70_cuda_qsa_decode(
                    q_sel[:, half:, :].contiguous(),
                    k_buffer,
                    v_buffer,
                    self.req_to_token_pool.req_to_token,
                    forward_batch.req_pool_indices[:bs],
                    topk_indices.to(torch.int32).contiguous(),
                    forward_batch.seq_lens[:bs],
                    layer.scaling,
                    host_kv_cache=host_kv_cache,
                    layer_offset=layer_offset,
                )
                output = torch.cat((o0, o1), dim=1)
            return output.reshape(bs, -1)
        num_output_rows = q.shape[0]
        num_valid_rows = topk_indices.shape[0]
        if num_valid_rows > num_output_rows:
            raise ValueError(
                "QSA top-k rows exceed query rows: "
                f"topk={num_valid_rows}, query={num_output_rows}"
            )
        # DP attention may pad physical token rows beyond the semantic query
        # rows the indexer produced.  Only valid rows may reach the paged or
        # compiled kernels; outputs are zero-restored to the query row count.
        q = q[:num_valid_rows]
        if self._is_speculative_paged_mode(forward_batch.forward_mode):
            output = self._forward_paged_attention(
                q, layer, forward_batch, topk_indices
            )
            return self._pad_extend_output(output, num_output_rows)
        if not q.is_cuda:
            metadata = self._resolve_metadata(forward_batch)
            slots = self._logical_to_physical(topk_indices, metadata)
            pool = self.token_to_kv_pool
            output = qsa_sparse_attention(
                q,
                pool.get_key_buffer(layer.layer_id),
                pool.get_value_buffer(layer.layer_id),
                slots,
                layer.scaling,
            )
            return self._pad_extend_output(output, num_output_rows)

        topk_indices = topk_indices.to(torch.int32).contiguous()
        extend_lens = [int(x) for x in forward_batch.extend_seq_lens_cpu]
        sequence_lens = [int(x) for x in forward_batch.seq_lens_cpu]
        prefix_lens = [
            sequence_lens[i] - extend_lens[i] for i in range(len(extend_lens))
        ]
        cu_seqlens_q = F.pad(
            forward_batch.extend_seq_lens.to(q.device, dtype=torch.int32).cumsum(0),
            (1, 0),
        ).contiguous()
        if not any(prefix_lens):
            # QSA's Triton gather kernel is latency-bound on SM70: at the
            # Qwen3.8 TP4 4K shape it takes ~29.5 ms per full-attention layer,
            # versus ~3.55 ms for flash-attn-v100 dense causal GQA.  Dense
            # prefill also retains all context rather than the selected 2K
            # subset.  Keep the route bounded so long-context deployments can
            # opt back into sparse O(L * topk) behavior.
            dense_limit = _sm70_dense_prefill_max_tokens()
            if use_sm70_qsa_dense_prefill(forward_batch, q.device):
                global _sm70_dense_prefill_logged
                if not _sm70_dense_prefill_logged:
                    logger.info(
                        "SM70 QSA prefill: using dense flash-attn-v100 for "
                        "no-prefix sequences up to %d tokens (%s=0 disables).",
                        dense_limit,
                        _SM70_DENSE_PREFILL_ENV,
                    )
                    _sm70_dense_prefill_logged = True
                output = self._forward_sm70_dense_prefill(
                    q,
                    k[:num_valid_rows],
                    v[:num_valid_rows],
                    extend_lens,
                    layer.scaling,
                )
                return self._pad_extend_output(output, num_output_rows)
            if topk_indices.ndim == 2 and topk_indices.shape[1] == 512:
                raise RuntimeError(
                    "Direct QSA block_indices (width=512) unexpectedly reached no-prefix Triton sparse prefill."
                )
            pool_np = self.token_to_kv_pool
            if not self._can_use_sm70_sparse_prefill(
                q,
                pool_np.get_key_buffer(layer.layer_id),
                pool_np.get_value_buffer(layer.layer_id),
                forward_batch,
                topk_indices,
            ):
                output = sparse_gqa_fwd_interface_triton(
                    q.contiguous(),
                    k[:num_valid_rows].contiguous(),
                    v[:num_valid_rows].contiguous(),
                    max(sequence_lens, default=1),
                    topk_indices,
                    cu_seqlens_q,
                    layer.scaling,
                )
                return self._pad_extend_output(output, num_output_rows)

        # The validated chunk-prefill kernel consumes tightly packed full-context
        # K/V. Current-chunk K/V has already been committed to the cache above.
        pool = self.token_to_kv_pool
        k_buffer = pool.get_key_buffer(layer.layer_id)
        v_buffer = pool.get_value_buffer(layer.layer_id)
        if self._can_use_sm70_sparse_prefill(
            q, k_buffer, v_buffer, forward_batch, topk_indices
        ):
            from sglang.srt.layers.attention.tilelang_fa_v100._decode_cuda import (
                sm70_cuda_qsa_prefill,
            )

            if not self._sm70_sparse_prefill_logged:
                logger.info(
                    "SM70 QSA chunk-prefill: reading selected %s K/V "
                    "directly from the token pool.",
                    k_buffer.dtype,
                )
                self._sm70_sparse_prefill_logged = True
            qsa_page_size = self.page_size if self.compress_ratio == 4 else None

            host_kv_cache = pool.get_host_kv_cache() if hasattr(pool, "get_host_kv_cache") else None
            layer_offset = pool.get_host_kv_layer_offset(layer.layer_id) if host_kv_cache is not None else 0

            def _run_qsa_prefill(q_in, req_idx, topk_in, seq_l, slen_cpu=None):
                if q_in.shape[1] in (4, 6, 8):
                    return sm70_cuda_qsa_prefill(
                        q_in.contiguous(),
                        k_buffer,
                        v_buffer,
                        self.req_to_token_pool.req_to_token,
                        req_idx,
                        topk_in,
                        seq_l,
                        layer.scaling,
                        page_size=qsa_page_size,
                        host_kv_cache=host_kv_cache,
                        layer_offset=layer_offset,
                        slen_cpu=slen_cpu,
                    )
                half = q_in.shape[1] // 2
                o0 = sm70_cuda_qsa_prefill(
                    q_in[:, :half, :].contiguous(),
                    k_buffer,
                    v_buffer,
                    self.req_to_token_pool.req_to_token,
                    req_idx,
                    topk_in,
                    seq_l,
                    layer.scaling,
                    page_size=qsa_page_size,
                    host_kv_cache=host_kv_cache,
                    layer_offset=layer_offset,
                    slen_cpu=slen_cpu,
                )
                o1 = sm70_cuda_qsa_prefill(
                    q_in[:, half:, :].contiguous(),
                    k_buffer,
                    v_buffer,
                    self.req_to_token_pool.req_to_token,
                    req_idx,
                    topk_in,
                    seq_l,
                    layer.scaling,
                    page_size=qsa_page_size,
                    host_kv_cache=host_kv_cache,
                    layer_offset=layer_offset,
                    slen_cpu=slen_cpu,
                )
                return torch.cat((o0, o1), dim=1)

            if forward_batch.req_pool_indices.numel() == 1:
                output = _run_qsa_prefill(
                    q,
                    forward_batch.req_pool_indices,
                    topk_indices,
                    forward_batch.seq_lens,
                    slen_cpu=int(sequence_lens[0]) if sequence_lens else None,
                )
            else:
                outputs = []
                row_start = 0
                for req_i, extend_len in enumerate(extend_lens):
                    row_end = row_start + extend_len
                    if extend_len > 0:
                        outputs.append(
                            _run_qsa_prefill(
                                q[row_start:row_end],
                                forward_batch.req_pool_indices[req_i : req_i + 1],
                                topk_indices[row_start:row_end].contiguous(),
                                forward_batch.seq_lens[req_i : req_i + 1],
                                slen_cpu=int(sequence_lens[req_i]) if req_i < len(sequence_lens) else None,
                            )
                        )
                    row_start = row_end
                output = (
                    outputs[0]
                    if len(outputs) == 1
                    else torch.cat(outputs, dim=0)
                    if outputs
                    else q.new_empty(q.shape)
                )
            return self._pad_extend_output(output, num_output_rows)
        if topk_indices.ndim == 2 and topk_indices.shape[1] == 512:
            raise RuntimeError(
                "Direct QSA block_indices (width=512) unexpectedly missed SM70 grouped-12 prefill."
            )
        req_to_token = self.req_to_token_pool.req_to_token
        req_indices = forward_batch.req_pool_indices.tolist()
        k_parts = [
            k_buffer.index_select(
                0, req_to_token[req_indices[i], : sequence_lens[i]].long()
            )
            for i in range(len(sequence_lens))
        ]
        v_parts = [
            v_buffer.index_select(
                0, req_to_token[req_indices[i], : sequence_lens[i]].long()
            )
            for i in range(len(sequence_lens))
        ]
        sequence_lens_tensor = torch.tensor(
            sequence_lens, dtype=torch.int32, device=q.device
        )
        cu_seqlens_k = F.pad(sequence_lens_tensor.cumsum(0), (1, 0)).contiguous()
        packed_k = torch.cat(k_parts)
        packed_v = torch.cat(v_parts)
        if packed_k.dtype != q.dtype:
            # SM70 has no FP8 dot instruction. Prefix/chunk prefill is an
            # uncommon path for the bounded 8K deployment, so decode the
            # gathered cache once before entering the sparse FP16 kernel.
            packed_k = packed_k.to(q.dtype)
            packed_v = packed_v.to(q.dtype)
        output = sparse_gqa_fwd_interface_triton_ck(
            q.contiguous(),
            packed_k,
            packed_v,
            topk_indices,
            cu_seqlens_q,
            cu_seqlens_k,
            sequence_lens_tensor,
            layer.scaling,
        )
        return self._pad_extend_output(output, num_output_rows)

    @staticmethod
    def _forward_sm70_dense_prefill(q, k, v, extend_lens, softmax_scale):
        """Run no-prefix QSA prefill through the packaged TileLang D256 kernel.

        K/V are packed request-major when there is no cached prefix.  The
        dense D256 kernel handles one sequence per launch, so split ragged
        batches at their existing packed boundaries.  This keeps the V100
        image self-contained: it intentionally does not ship the legacy
        external ``flash_attn_v100`` wheel.
        """
        from sglang.srt.layers.attention.tilelang_fa_v100._kernels_dense_d256 import (
            get_dense_prefix_d256_kernel,
        )

        if sum(extend_lens) != q.shape[0]:
            raise ValueError(
                "QSA dense-prefill packed rows do not match extend lengths: "
                f"rows={q.shape[0]}, extend={sum(extend_lens)}"
            )
        kernel = get_dense_prefix_d256_kernel(q.shape[1], k.shape[1])
        outputs = []
        row_start = 0
        for extend_len in extend_lens:
            row_end = row_start + extend_len
            if extend_len:
                outputs.append(
                    kernel(
                        q[row_start:row_end].contiguous(),
                        k[row_start:row_end].contiguous(),
                        v[row_start:row_end].contiguous(),
                        0,
                        softmax_scale,
                    )
                )
            row_start = row_end
        if not outputs:
            return q.new_empty(q.shape)
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)

    @staticmethod
    def _can_use_sm70_sparse_prefill(
        q, k_buffer, v_buffer, forward_batch, topk_indices
    ) -> bool:
        return (
            forward_batch.forward_mode.is_extend()
            and q.is_cuda
            and torch.cuda.get_device_capability(q.device) == (7, 0)
            and q.dtype == torch.float16
            and q.ndim == 3
            and q.shape[0] > 0
            and q.shape[1:] in ((4, 256), (6, 256), (8, 256), (12, 256))
            and topk_indices.ndim == 2
            and topk_indices.shape[0] == q.shape[0]
            and topk_indices.shape[1] > 0
            and k_buffer.dtype in (torch.float8_e5m2, torch.float16)
            and v_buffer.dtype == k_buffer.dtype
            and k_buffer.ndim == 3
            and v_buffer.shape == k_buffer.shape
            and k_buffer.shape[1:] == (1, 256)
            and forward_batch.req_pool_indices.numel() >= 1
            and forward_batch.seq_lens.numel() == forward_batch.req_pool_indices.numel()
            and forward_batch.extend_seq_lens_cpu is not None
            and len(forward_batch.extend_seq_lens_cpu)
            == forward_batch.req_pool_indices.numel()
            and sum(int(x) for x in forward_batch.extend_seq_lens_cpu) == q.shape[0]
        )

    @staticmethod
    def _pad_extend_output(output: torch.Tensor, num_rows: int) -> torch.Tensor:
        output = output.reshape(output.shape[0], -1)
        if output.shape[0] == num_rows:
            return output
        if output.shape[0] > num_rows:
            raise ValueError(
                "QSA attention output rows exceed padded query rows: "
                f"output={output.shape[0]}, query={num_rows}"
            )
        padded = output.new_zeros((num_rows, output.shape[1]))
        padded[: output.shape[0]].copy_(output)
        return padded

    def _get_fa2_scratch(
        self,
        capacity: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (num_kv_heads, head_dim, dtype, device)
        buffers = self._fa2_scratch.get(key)
        if buffers is None or buffers[0].shape[0] < capacity:
            shape = (capacity, num_kv_heads, head_dim)
            buffers = (
                torch.empty(shape, dtype=dtype, device=device),
                torch.empty(shape, dtype=dtype, device=device),
            )
            self._fa2_scratch[key] = buffers
        return buffers[0][:capacity], buffers[1][:capacity]

    def _get_trtllm_sparse_tables(self, batch, pages_per_row, page, device):
        key = (batch, pages_per_row, device)
        cached = self._trtllm_sparse_tables.get(key)
        if cached is None:
            stride = pages_per_row * page
            cu = torch.arange(batch + 1, dtype=torch.int32, device=device) * stride
            block_tables = (
                torch.arange(batch, dtype=torch.int32, device=device)[:, None]
                * pages_per_row
                + torch.arange(pages_per_row, dtype=torch.int32, device=device)[None, :]
            ).contiguous()
            cached = (cu, block_tables)
            self._trtllm_sparse_tables[key] = cached
        return cached

    def _forward_trtllm_sparse(
        self,
        q: torch.Tensor,
        k_buffer: torch.Tensor,
        v_buffer: torch.Tensor,
        layer,
        forward_batch,
        metadata,
        topk_indices: torch.Tensor,
        trtllm_decode,
    ) -> torch.Tensor:
        """Selected KV packs into page-aligned row strides so a static
        arange block table can drive the trtllm-gen paged decode kernel;
        per-row valid counts double as its seq_lens, so the varlen
        fallback's cu_seqlens prefix sum is not needed."""
        batch, topk = topk_indices.shape
        page = _TRTLLM_SPARSE_PAGE_SIZE
        pages_per_row = (topk + page - 1) // page
        stride = pages_per_row * page
        device = q.device
        sequence_lens = metadata.sequence_lengths
        if metadata.is_cuda_graph:
            valid_counts = metadata.fa2_valid_counts
            if valid_counts is None:
                raise RuntimeError("QSA CUDA graph metadata is incomplete")
        else:
            valid_counts = torch.empty(batch, dtype=torch.int32, device=device)
        qwen_sparse_valid_counts_triton(
            sequence_lens, topk_indices, valid_counts, batch, topk
        )
        cu_strided, block_tables = self._get_trtllm_sparse_tables(
            batch, pages_per_row, page, device
        )
        capacity_rows = self._cuda_graph_max_tokens if metadata.is_cuda_graph else batch
        packed_k, packed_v = self._get_fa2_scratch(
            max(capacity_rows, batch) * stride,
            k_buffer.shape[1],
            k_buffer.shape[2],
            k_buffer.dtype,
            k_buffer.device,
        )
        qwen_sparse_kv_extraction_compact_triton(
            k_buffer,
            v_buffer,
            self.req_to_token_pool.req_to_token,
            (
                metadata.row_req_pool_indices
                if metadata.row_req_pool_indices is not None
                else forward_batch.req_pool_indices
            ),
            topk_indices,
            sequence_lens,
            cu_strided,
            packed_k,
            packed_v,
            batch,
            topk,
        )
        num_kv_heads = k_buffer.shape[1]
        head_dim = k_buffer.shape[2]
        kc = (
            packed_k[: batch * stride]
            .view(-1, page, num_kv_heads, head_dim)
            .permute(0, 2, 1, 3)
        )
        vc = (
            packed_v[: batch * stride]
            .view(-1, page, num_kv_heads, head_dim)
            .permute(0, 2, 1, 3)
        )
        if self._trtllm_workspace is None:
            self._trtllm_workspace = torch.zeros(
                128 * 1024 * 1024, dtype=torch.uint8, device=device
            )
        output = trtllm_decode(
            query=q.contiguous(),
            kv_cache=(kc, vc),
            workspace_buffer=self._trtllm_workspace,
            block_tables=block_tables,
            seq_lens=valid_counts,
            max_seq_len=stride,
            bmm1_scale=layer.scaling,
            bmm2_scale=1.0,
        )
        return output.reshape(q.shape[0], -1)

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer,
        forward_batch,
        save_kv_cache: bool = True,
        topk_indices: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if topk_indices is None:
            raise ValueError("QSA sparse attention requires topk_indices")
        if save_kv_cache:
            self.token_to_kv_pool.set_kv_buffer(
                layer, forward_batch.out_cache_loc, k, v
            )
        q = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        return self._forward_paged_attention(q, layer, forward_batch, topk_indices)

    def _forward_paged_attention(
        self,
        q: torch.Tensor,
        layer,
        forward_batch,
        topk_indices: torch.Tensor,
        select_row_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pool = self.token_to_kv_pool
        k_buffer = pool.get_key_buffer(layer.layer_id)
        v_buffer = pool.get_value_buffer(layer.layer_id)
        if not q.is_cuda:
            metadata = self._resolve_metadata(forward_batch)
            slots = self._logical_to_physical(topk_indices, metadata)
            output = qsa_sparse_attention(q, k_buffer, v_buffer, slots, layer.scaling)
            return output.reshape(q.shape[0], -1)

        metadata = self._resolve_metadata(forward_batch)
        topk_indices = topk_indices.to(torch.int32).contiguous()
        if select_row_indices is None and self._can_use_sm70_dense_decode(
            q, k_buffer, v_buffer, forward_batch, metadata
        ):
            return self._forward_sm70_dense_decode(
                q, k_buffer, v_buffer, layer, metadata
            )
        if self._can_use_sm70_sparse_decode(
            q,
            k_buffer,
            v_buffer,
            forward_batch,
            metadata,
            topk_indices,
            select_row_indices=select_row_indices,
        ):
            req_indices = metadata.row_req_pool_indices
            if req_indices is None:
                req_indices = forward_batch.req_pool_indices
            seq_lengths = metadata.sequence_lengths
            if select_row_indices is not None:
                req_indices = req_indices.index_select(0, select_row_indices)
                seq_lengths = seq_lengths.index_select(0, select_row_indices)
            from sglang.srt.layers.attention.tilelang_fa_v100._decode_cuda import (
                sm70_cuda_qsa_decode,
            )

            if not self._sm70_sparse_decode_logged:
                logger.info(
                    "SM70 QSA decode: resolving selected %s K/V directly "
                    "inside grouped split-K attention.",
                    k_buffer.dtype,
                )
                self._sm70_sparse_decode_logged = True
            host_kv_cache = pool.get_host_kv_cache() if hasattr(pool, "get_host_kv_cache") else None
            layer_offset = pool.get_host_kv_layer_offset(layer.layer_id) if host_kv_cache is not None else 0
            if q.shape[1] in (4, 6, 8):
                output = sm70_cuda_qsa_decode(
                    q,
                    k_buffer,
                    v_buffer,
                    self.req_to_token_pool.req_to_token,
                    req_indices,
                    topk_indices,
                    seq_lengths,
                    layer.scaling,
                    host_kv_cache=host_kv_cache,
                    layer_offset=layer_offset,
                )
            else:
                half = q.shape[1] // 2
                o0 = sm70_cuda_qsa_decode(
                    q[:, :half, :].contiguous(),
                    k_buffer,
                    v_buffer,
                    self.req_to_token_pool.req_to_token,
                    req_indices,
                    topk_indices,
                    seq_lengths,
                    layer.scaling,
                    host_kv_cache=host_kv_cache,
                    layer_offset=layer_offset,
                )
                o1 = sm70_cuda_qsa_decode(
                    q[:, half:, :].contiguous(),
                    k_buffer,
                    v_buffer,
                    self.req_to_token_pool.req_to_token,
                    req_indices,
                    topk_indices,
                    seq_lengths,
                    layer.scaling,
                    host_kv_cache=host_kv_cache,
                    layer_offset=layer_offset,
                )
                output = torch.cat((o0, o1), dim=1)
            return output.reshape(q.shape[0], -1)
        trtllm_decode = _resolve_trtllm_sparse_decode()
        if trtllm_decode is not None:
            return self._forward_trtllm_sparse(
                q,
                k_buffer,
                v_buffer,
                layer,
                forward_batch,
                metadata,
                topk_indices,
                trtllm_decode,
            )

        flash_attn_varlen_func = _resolve_flash_attn_varlen_func()
        batch, topk = topk_indices.shape
        sequence_lens = metadata.sequence_lengths
        if metadata.is_cuda_graph:
            valid_counts = metadata.fa2_valid_counts
            cu_seqlens_k = metadata.fa2_cu_seqlens_k
            cu_seqlens_q = metadata.fa2_cu_seqlens_q
            if valid_counts is None or cu_seqlens_k is None or cu_seqlens_q is None:
                raise RuntimeError("QSA CUDA graph FA2 metadata is incomplete")
        else:
            valid_counts = torch.empty(batch, dtype=torch.int32, device=q.device)
            cu_seqlens_k = torch.empty(batch + 1, dtype=torch.int32, device=q.device)
            cu_seqlens_q = torch.arange(batch + 1, dtype=torch.int32, device=q.device)
        qwen_sparse_fa2_cu_seqlens_triton(
            sequence_lens,
            topk_indices,
            valid_counts,
            cu_seqlens_k,
            batch,
            topk,
        )
        scratch_capacity = (
            self._cuda_graph_max_tokens * topk
            if metadata.is_cuda_graph
            else batch * topk
        )
        # The packed FA fallback requires Q/K/V to have one dtype.  Keep the
        # long-lived cache in FP8, but have the gather kernel decode only the
        # selected (at most ``topk``) working set directly into FP16 scratch
        # on SM70.  Allocating FP8 scratch here and casting afterwards both
        # breaks CUDA-graph capture in flash-attn-v100 and adds another pair
        # of full-scratch conversions.
        packed_kv_dtype = q.dtype if k_buffer.dtype != q.dtype else k_buffer.dtype
        packed_k, packed_v = self._get_fa2_scratch(
            scratch_capacity,
            k_buffer.shape[1],
            k_buffer.shape[2],
            packed_kv_dtype,
            k_buffer.device,
        )
        qwen_sparse_kv_extraction_compact_triton(
            k_buffer,
            v_buffer,
            self.req_to_token_pool.req_to_token,
            (
                metadata.row_req_pool_indices
                if metadata.row_req_pool_indices is not None
                else forward_batch.req_pool_indices
            ),
            topk_indices,
            sequence_lens,
            cu_seqlens_k,
            packed_k,
            packed_v,
            batch,
            topk,
        )
        output = flash_attn_varlen_func(
            q=q,
            k=packed_k,
            v=packed_v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=1,
            max_seqlen_k=topk,
            softmax_scale=layer.scaling,
            causal=True,
        )
        return output.reshape(q.shape[0], -1)

    @staticmethod
    def _can_use_sm70_sparse_decode(
        q,
        k_buffer,
        v_buffer,
        forward_batch,
        metadata,
        topk_indices,
        select_row_indices=None,
    ) -> bool:
        """Exact direct-cache QSA decode/verify specialization for Qwen3.8 TP4."""
        forward_mode = forward_batch.forward_mode
        expected_rows = (
            select_row_indices.numel()
            if select_row_indices is not None
            else metadata.sequence_lengths.numel()
        )
        return (
            (
                forward_mode.is_decode()
                or QwenSparseAttnBackend._is_speculative_paged_mode(forward_mode)
            )
            and q.is_cuda
            and torch.cuda.get_device_capability(q.device) == (7, 0)
            and q.dtype == torch.float16
            and q.ndim == 3
            and q.shape[1:] in ((4, 256), (6, 256), (8, 256), (12, 256))
            and q.shape[0] > 0
            and q.shape[0] == expected_rows
            and topk_indices.ndim == 2
            and topk_indices.shape[0] == q.shape[0]
            and topk_indices.shape[1] > 0
            and k_buffer.dtype in (torch.float8_e5m2, torch.float16)
            and v_buffer.dtype == k_buffer.dtype
            and k_buffer.ndim == 3
            and v_buffer.shape == k_buffer.shape
            and k_buffer.shape[1:] == (1, 256)
        )

    def _can_use_sm70_dense_decode(
        self, q, k_buffer, v_buffer, forward_batch, metadata
    ) -> bool:
        """Use the native byte-decoding paged kernel for bounded FP8 decode."""
        dense_limit = _sm70_dense_prefill_max_tokens()
        return (
            dense_limit > 0
            and k_buffer.is_cuda
            and self.max_context_len <= dense_limit
            and forward_batch.forward_mode.is_decode()
            and q.is_cuda
            and torch.cuda.get_device_capability(q.device) == (7, 0)
            and q.dtype == torch.float16
            and q.shape[0] == metadata.sequence_lengths.numel()
            and self.page_size == 16
            and k_buffer.dtype == torch.float8_e5m2
            and v_buffer.dtype == k_buffer.dtype
            and k_buffer.ndim in (3, 4)
            and v_buffer.ndim == k_buffer.ndim
            and k_buffer.shape[-2:] == v_buffer.shape[-2:]
            and k_buffer.shape[-1] == 256
            and q.shape[1] in (4 * k_buffer.shape[-2], 6 * k_buffer.shape[-2])
            and q.shape[-1] == 256
        )

    def _forward_sm70_dense_decode(
        self, q, k_buffer, v_buffer, layer, metadata
    ) -> torch.Tensor:
        """Dense QSA decode through the optimized E5M2 SM70 paged kernel.

        At this server's <=8K context, reading the native paged cache is
        cheaper than materializing QSA's ~2K random selection into FP16. It
        also preserves full-attention semantics and reuses the read-once
        grouped-GQA E5M2 pipeline developed for Qwen3.8-27B.
        """
        if self._sm70_dense_decode_positions is None:
            self._sm70_dense_decode_positions = torch.arange(
                0,
                self.max_context_len,
                self.page_size,
                dtype=torch.long,
                device=q.device,
            )
        req_indices = metadata.row_req_pool_indices
        if req_indices is None:
            raise RuntimeError("SM70 dense QSA decode requires request indices")
        page_slots = self.req_to_token[
            req_indices.long().unsqueeze(1),
            self._sm70_dense_decode_positions.unsqueeze(0),
        ]
        page_table = torch.div(
            page_slots,
            self.page_size,
            rounding_mode="floor",
        ).to(torch.int32)
        if k_buffer.ndim == 3:
            k_buffer = k_buffer.view(
                -1, self.page_size, k_buffer.shape[-2], k_buffer.shape[-1]
            )
            v_buffer = v_buffer.view(
                -1, self.page_size, v_buffer.shape[-2], v_buffer.shape[-1]
            )

        if not self._sm70_dense_decode_logged:
            logger.info(
                "SM70 QSA decode: using native dense E5M2 grouped paged "
                "attention through %d tokens.",
                self.max_context_len,
            )
            self._sm70_dense_decode_logged = True
        from sglang.srt.layers.attention.tilelang_fa_v100 import (
            grouped_decode_forward,
        )

        output = grouped_decode_forward(
            q,
            k_buffer,
            v_buffer,
            page_table,
            metadata.sequence_lengths,
            softmax_scale=layer.scaling,
            k_scale=(layer.k_scale_float if layer.k_scale is not None else 1.0),
            v_scale=(layer.v_scale_float if layer.v_scale is not None else 1.0),
        )
        return output.reshape(q.shape[0], -1)


class QwenSparseMultiStepDraftBackend:
    """Per-step QSA metadata for consecutive Qwen4-Exp MTP draft decoding."""

    needs_cpu_seq_lens: bool = False

    def __init__(self, model_runner, topk: int, speculative_num_steps: int):
        if topk != 1:
            raise NotImplementedError(
                "Qwen4-Exp QSA MTP currently supports speculative_eagle_topk=1"
            )
        self.model_runner = model_runner
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self._draft_graph_metadata_args = {}
        self.attn_backends = [
            QwenSparseAttnBackend(model_runner)
            for _ in range(speculative_num_steps - 1)
        ]

    @staticmethod
    def _as_cpu_lengths(seq_lens_cpu, seq_lens: torch.Tensor) -> torch.Tensor:
        if seq_lens_cpu is None:
            return seq_lens.detach().cpu().to(torch.int32)
        if isinstance(seq_lens_cpu, torch.Tensor):
            return seq_lens_cpu.to(dtype=torch.int32)
        return torch.tensor(seq_lens_cpu, dtype=torch.int32)

    def _step_out_cache_loc(self, forward_batch, step: int):
        """Slice ``forward_batch.out_cache_loc`` the way ``draft_forward`` does.

        ``EAGLEWorker.draft_forward`` reshapes the flat locations to
        ``(batch_size, topk, speculative_num_steps)`` and permutes to
        per-step rows before assigning ``forward_batch.out_cache_loc =
        out_cache_loc[i]`` in step ``i``.  The step metadata must reference
        exactly the same slice; otherwise every QSA step writes its key state
        into the first ``batch_size`` slots of the shared buffer.
        """

        out_cache_loc = getattr(forward_batch, "out_cache_loc", None)
        steps = self.speculative_num_steps
        batch_rows = int(
            getattr(
                forward_batch,
                "batch_size",
                forward_batch.seq_lens.numel(),
            )
        )
        if out_cache_loc is None or steps <= 1:
            return out_cache_loc
        if out_cache_loc.numel() != batch_rows * self.topk * steps:
            # Idle/zero-row batches and any non-draft layout do not follow
            # the interleaved convention; keep the original view rather than
            # inventing slots.
            return out_cache_loc
        # Same expression chain as EAGLEWorker.draft_forward (views only).
        return (
            out_cache_loc.reshape(batch_rows, self.topk, steps)
            .permute(2, 0, 1)
            .reshape(steps, -1)[step]
        )

    def _make_step_forward_batch(self, forward_batch, step: int, num_padding: int = 0):
        step_forward_batch = copy(forward_batch)
        step_forward_batch.forward_mode = ForwardMode.DECODE
        step_forward_batch.seq_lens = (forward_batch.seq_lens + step + 1).to(
            torch.int32
        )
        if forward_batch.seq_lens_cpu is None:
            # GPU-only serving: downstream metadata paths derive host bounds
            # from batch shape; do not force a per-step D2H here.
            step_forward_batch.seq_lens_cpu = None
        else:
            step_forward_batch.seq_lens_cpu = self._as_cpu_lengths(
                forward_batch.seq_lens_cpu, forward_batch.seq_lens
            ) + (step + 1)
        num_padding = max(
            0,
            min(int(num_padding), int(step_forward_batch.seq_lens.numel())),
        )
        if num_padding:
            step_forward_batch.seq_lens = step_forward_batch.seq_lens.clone()
            step_forward_batch.seq_lens[-num_padding:] = 1
            if step_forward_batch.seq_lens_cpu is not None:
                step_forward_batch.seq_lens_cpu = (
                    step_forward_batch.seq_lens_cpu.clone()
                )
                step_forward_batch.seq_lens_cpu[-num_padding:] = 1
        step_forward_batch.batch_size = int(step_forward_batch.seq_lens.numel())
        step_forward_batch.out_cache_loc = self._step_out_cache_loc(forward_batch, step)
        return step_forward_batch

    def set_mtp_shared_sparse_indices(self, state) -> None:
        for backend in self.attn_backends:
            backend.set_mtp_shared_sparse_indices(state)

    def init_forward_metadata(self, forward_batch):
        for step, backend in enumerate(self.attn_backends):
            backend.init_forward_metadata(
                self._make_step_forward_batch(forward_batch, step)
            )

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        self._draft_graph_metadata_args = {}
        for backend in self.attn_backends:
            backend.init_cuda_graph_state(max_bs, max_num_tokens)

    def init_forward_metadata_out_graph(self, forward_batch, in_capture: bool = False):
        if in_capture:
            self._draft_graph_metadata_args = {}
            for step, backend in enumerate(self.attn_backends):
                # Every capture row is synthetic.  Keep its sequence length
                # below the first compression boundary so graph warmup cannot
                # mutate a real request slot through the shared dummy
                # req_pool_idx=0.
                step_batch = self._make_step_forward_batch(
                    forward_batch,
                    step,
                    num_padding=forward_batch.batch_size,
                )
                backend._capture_cuda_graph_metadata(
                    bs=step_batch.batch_size,
                    num_tokens=step_batch.batch_size,
                    req_pool_indices=step_batch.req_pool_indices,
                    seq_lens=step_batch.seq_lens,
                    forward_mode=ForwardMode.DECODE,
                    spec_info=step_batch.spec_info,
                )
            return

        num_padding = getattr(forward_batch, "num_padding", None)
        num_padding = num_padding if num_padding is not None else 0
        if os.environ.get(
            "SGLANG_SM70_QSA_FUSED_GRAPH_METADATA", "0"
        ) == "1" and self._try_fused_draft_graph_metadata(forward_batch, num_padding):
            return
        for step, backend in enumerate(self.attn_backends):
            step_batch = self._make_step_forward_batch(
                forward_batch, step, num_padding=num_padding
            )
            backend._replay_cuda_graph_metadata(
                bs=step_batch.batch_size,
                req_pool_indices=step_batch.req_pool_indices,
                seq_lens=step_batch.seq_lens,
                forward_mode=ForwardMode.DECODE,
                spec_info=step_batch.spec_info,
                seq_lens_cpu=step_batch.seq_lens_cpu,
                num_padding=num_padding,
            )

    def _try_fused_draft_graph_metadata(self, forward_batch, num_padding):
        if not forward_batch.seq_lens.is_cuda or not self.attn_backends:
            return False
        from sglang.srt.layers.attention.qsa.graph_metadata_fused import (
            launch_draft_graph_metadata,
            prepare_draft_graph_metadata,
        )

        bs = forward_batch.batch_size
        cached = self._draft_graph_metadata_args.get(bs)
        if cached is None:
            metadata = tuple(
                backend._cuda_graph_metadata.get((ForwardMode.DECODE, bs))
                for backend in self.attn_backends
            )
            first = self.attn_backends[0]
            if not all(m is not None for m in metadata):
                return False
            if not all(
                backend.req_to_token is first.req_to_token
                and backend._can_replay_with_gpu_kernels(m, forward_batch.seq_lens)
                and m.indexer_metadata.token_to_kv_pool
                is metadata[0].indexer_metadata.token_to_kv_pool
                and m.sequence_lengths.numel() == bs
                and m.indexer_metadata.graph_compressed_page_table.shape
                == metadata[0].indexer_metadata.graph_compressed_page_table.shape
                for backend, m in zip(self.attn_backends, metadata)
            ):
                return False
            args = prepare_draft_graph_metadata(
                metadata,
                first.req_to_token,
                metadata[0].indexer_metadata.token_to_kv_pool,
            )
            cached = (metadata, args)
            self._draft_graph_metadata_args[bs] = cached
        metadata, args = cached
        launch_draft_graph_metadata(
            args,
            forward_batch.seq_lens,
            forward_batch.req_pool_indices,
            bs,
            num_padding,
        )
        for backend, m in zip(self.attn_backends, metadata):
            backend.forward_metadata = m
        return True

    def init_forward_metadata_capture_cuda_graph(self, forward_batch) -> None:
        """Compatibility hook used by ``EagleDraftCudaGraphRunner``.

        QSA builds its graph-stable metadata outside the captured graph.  Keep
        the legacy draft-runner entry point as a thin alias so every MTP step
        uses the same capture layout as the newer model-runner interface.
        """

        self.init_forward_metadata_out_graph(forward_batch, in_capture=True)

    def init_forward_metadata_replay_cuda_graph(self, forward_batch, bs: int) -> None:
        """Refresh per-step QSA graph metadata before replay."""

        if forward_batch.batch_size != bs:
            raise RuntimeError(
                "QSA MTP replay batch size does not match the captured graph: "
                f"forward_batch.batch_size={forward_batch.batch_size}, bs={bs}"
            )
        self.init_forward_metadata_out_graph(forward_batch, in_capture=False)

    def init_forward_metadata_in_graph(self, forward_batch) -> None:
        pass


__all__ = [
    "is_qwen_qsa",
    "QwenSparseAttnMetadata",
    "QwenSparseAttnBackend",
    "QwenSparseMultiStepDraftBackend",
]
