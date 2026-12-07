from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional

import torch
from sglang.jit_kernel.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_FAST_TOPK_SUPPORTED_K = (512, 2048)

# Pre-allocated per-(device, stream) self-resetting Split-K workspaces
# (100% CUDA-graph safe: allocated outside capture, d_hist & d_done start and end at 0).
_SPLITK_MAX_BATCH = 32
_SPLITK_RADIX = 2048
_SPLITK_META_STRIDE = 8
_SPLITK_MAX_CANDS = 32768
_SPLITK_NUM_SLOTS = 6
_ZERO_STARTS: dict[int, torch.Tensor] = {}
_ZERO_STARTS_CAP = 65536
_SPLITK_POOL: dict[
    int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
] = {}
_SPLITK_STREAM_SLOTS: dict[tuple[int, int], int] = {}
_SPLITK_NEXT_SLOT: dict[int, int] = {}


@torch.inference_mode(False)
def ensure_fast_topk_splitk_pool(device: torch.device) -> None:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _ZERO_STARTS and not torch.cuda.is_current_stream_capturing():
        _ZERO_STARTS[idx] = torch.zeros(
            _ZERO_STARTS_CAP, dtype=torch.int32, device=device
        )
    if idx in _SPLITK_POOL:
        return
    if torch.cuda.is_current_stream_capturing():
        return
    pool = []
    for _ in range(_SPLITK_NUM_SLOTS):
        d_hist = torch.zeros(
            (_SPLITK_MAX_BATCH, _SPLITK_RADIX), dtype=torch.int32, device=device
        )
        d_done = torch.zeros((_SPLITK_MAX_BATCH,), dtype=torch.int32, device=device)
        d_meta = torch.zeros(
            (_SPLITK_MAX_BATCH, _SPLITK_META_STRIDE), dtype=torch.int32, device=device
        )
        d_cands = torch.empty(
            (_SPLITK_MAX_BATCH, _SPLITK_MAX_CANDS), dtype=torch.int32, device=device
        )
        pool.append((d_hist, d_done, d_meta, d_cands))
    _SPLITK_POOL[idx] = pool
    _SPLITK_NEXT_SLOT[idx] = 0


def _get_splitk_workspace(
    device: torch.device,
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    pool = _SPLITK_POOL.get(idx)
    if pool is None:
        ensure_fast_topk_splitk_pool(device)
        pool = _SPLITK_POOL.get(idx)
        if pool is None:
            return None
    stream_id = torch.cuda.current_stream(device).cuda_stream
    key = (idx, stream_id)
    slot = _SPLITK_STREAM_SLOTS.get(key)
    if slot is None:
        slot = _SPLITK_NEXT_SLOT[idx] % _SPLITK_NUM_SLOTS
        _SPLITK_NEXT_SLOT[idx] += 1
        _SPLITK_STREAM_SLOTS[key] = slot
    return pool[slot]


@cache_once
def _jit_fast_topk_module(topk: int) -> Module:
    """Compile and cache the JIT fast top-k module for a given k."""
    if topk not in _FAST_TOPK_SUPPORTED_K:
        raise RuntimeError(
            f"Unsupported topk {topk}. Supported: {_FAST_TOPK_SUPPORTED_K}"
        )
    args = make_cpp_args(topk, is_arch_support_pdl())
    return load_jit(
        "fast_topk",
        *args,
        cuda_files=["elementwise/fast_topk.cuh"],
        cuda_wrappers=[
            ("fast_topk", f"sglang::FastTopKKernel<{args}>::run"),
            ("fast_topk_f16", f"sglang::FastTopKKernel<{args}>::run_f16"),
            ("fast_topk_splitk", f"sglang::FastTopKKernel<{args}>::run_splitk"),
        ],
    )


def fast_topk(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Per-row top-k selection over a fp32 score matrix.

    Row b selects the `topk` largest values in
    ``score[b, row_starts[b] : row_starts[b] + lengths[b]]`` and returns their
    indices relative to ``row_starts[b]``. Slots beyond ``lengths[b]`` are -1.
    Output order within a row is unspecified (atomic collection order).
    """
    batch = score.shape[0]
    if row_starts is None:
        dev_idx = score.device.index if score.device.index is not None else torch.cuda.current_device()
        zs = _ZERO_STARTS.get(dev_idx)
        if zs is None and not torch.cuda.is_current_stream_capturing():
            zs = torch.zeros(_ZERO_STARTS_CAP, dtype=torch.int32, device=score.device)
            _ZERO_STARTS[dev_idx] = zs
        if zs is not None and batch <= _ZERO_STARTS_CAP:
            row_starts = zs[:batch]
        else:
            row_starts = torch.zeros(batch, dtype=torch.int32, device=score.device)
    indices = score.new_empty((batch, topk), dtype=torch.int32)
    if batch == 0:
        return indices

    module = _jit_fast_topk_module(topk)

    if score.dtype == torch.float16:
        module.fast_topk_f16(score, row_starts, indices, lengths)
        return indices

    # Multi-CTA Split-K path for small-batch long-context decode (saturates all 80 SMs).
    if (
        batch <= _SPLITK_MAX_BATCH
        and score.shape[1] >= 4096
        and os.environ.get("SGLANG_FAST_TOPK_SPLITK", "1") != "0"
    ):
        ws = _get_splitk_workspace(score.device)
        if ws is not None:
            sms = torch.cuda.get_device_properties(score.device).multi_processor_count
            target_ctas = max(sms * 2, 160)
            splits = max(2, min(40, (target_ctas + batch - 1) // batch))
            d_hist, d_done, d_meta, d_cands = ws
            module.fast_topk_splitk(
                score, row_starts, indices, lengths, d_hist, d_done, d_meta, d_cands, splits
            )
            return indices

    module.fast_topk(score, row_starts, indices, lengths)
    return indices
