"""Native Volta (SM70) 4-GPU Full-Mesh NV2 (300 GB/s) Direct P2P Collectives
and Fused Branch-Sharded HyperConnection Primitives.
"""

from __future__ import annotations

import fcntl
import logging
import os
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist
from torch.utils.cpp_extension import load

logger = logging.getLogger(__name__)

_EXT = None
_EXT_FAILED = False
_INITIALIZED = False
_INIT_ATTEMPTED = False
_NV2_RANK = -1

MAX_PULL_BYTES = 80 * 1024 * 1024
MAX_PUSH_BYTES = 3 * 1024 * 1024


_NV2_ENABLED_CACHE: Optional[bool] = None


def enabled() -> bool:
    global _NV2_ENABLED_CACHE
    if _NV2_ENABLED_CACHE is not None:
        return _NV2_ENABLED_CACHE
    if os.environ.get("SGLANG_SM70_NV2_P2P", "1") != "1":
        _NV2_ENABLED_CACHE = False
        return False
    if not torch.cuda.is_available():
        return False
    _NV2_ENABLED_CACHE = torch.cuda.get_device_capability(torch.cuda.current_device()) == (7, 0)
    return _NV2_ENABLED_CACHE


def is_initialized() -> bool:
    return _INITIALIZED


def _load_ext():
    global _EXT, _EXT_FAILED
    if _EXT is not None:
        return _EXT
    if _EXT_FAILED:
        return None
    src = Path(__file__).resolve().parent / "csrc" / "sm70_nv2_p2p.cu"
    env_dir = os.environ.get("SGLANG_SM70_NV2_BUILD_DIR")
    if env_dir:
        build_dir = Path(env_dir)
    elif Path("/opt/sglang-v100-prebuilt/nv2").is_dir():
        build_dir = Path("/opt/sglang-v100-prebuilt/nv2")
    else:
        import tempfile
        home_cache = Path(os.path.expanduser("~/.cache/sglang-v100/sm70_nv2_p2p"))
        try:
            home_cache.mkdir(parents=True, exist_ok=True)
            build_dir = home_cache if os.access(home_cache, os.W_OK) else Path(tempfile.gettempdir()) / "sglang-v100-cache" / "sm70_nv2_p2p"
        except OSError:
            build_dir = Path(tempfile.gettempdir()) / "sglang-v100-cache" / "sm70_nv2_p2p"
    so_path = build_dir / "sm70_nv2_p2p_ops.so"
    if so_path.is_file() and (not src.is_file() or so_path.stat().st_mtime >= src.stat().st_mtime):
        import importlib.util
        spec = importlib.util.spec_from_file_location("sm70_nv2_p2p_ops", str(so_path))
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _EXT = mod
            return _EXT
    build_dir.mkdir(parents=True, exist_ok=True)
    lock_path = build_dir / ".build.lock"
    try:
        with open(lock_path, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            _EXT = load(
                name="sm70_nv2_p2p_ops",
                sources=[str(src)],
                build_directory=str(build_dir),
                extra_cuda_cflags=[
                    "-O3",
                    "--use_fast_math",
                    "-gencode=arch=compute_70,code=sm_70",
                    "-std=c++17",
                ],
                verbose=False,
            )
    except Exception as exc:
        logger.warning("Failed to build SM70 NV2 P2P extension: %s", exc)
        _EXT_FAILED = True
        return None
    return _EXT


def init_nv2_p2p(tp_group) -> bool:
    """Initialize 4-GPU direct NV2 CUDA IPC buffers over an existing TP4 group."""
    global _INITIALIZED, _INIT_ATTEMPTED, _NV2_RANK
    if _INITIALIZED:
        return True
    if _INIT_ATTEMPTED:
        return False
    _INIT_ATTEMPTED = True
    if not enabled():
        return False
    try:
        world_size = tp_group.world_size
        rank = tp_group.rank_in_group
        cpu_group = getattr(tp_group, "cpu_group", None)
    except AttributeError:
        # Plain torch.distributed ProcessGroup
        world_size = dist.get_world_size(tp_group)
        rank = dist.get_rank(tp_group)
        cpu_group = tp_group

    if world_size != 4:
        return False

    ext = _load_ext()
    if ext is None:
        return False

    dev_id = torch.cuda.current_device()
    # Verify all 3 peers have direct P2P access
    for other in range(4):
        if other != dev_id:
            if not torch.cuda.can_device_access_peer(dev_id, other):
                logger.info("SM70 NV2 P2P disabled: peer access %d->%d unavailable", dev_id, other)
                return False

    local_handles = ext.init_local_and_get_handles(rank, dev_id)
    payload = (dev_id, local_handles)
    gathered = [None for _ in range(4)]
    dist.all_gather_object(gathered, payload, group=cpu_group)
    peer_devices = [item[0] for item in gathered]
    all_handles = [item[1] for item in gathered]

    ext.open_peer_handles(dev_id, all_handles, peer_devices)
    dist.barrier(group=cpu_group)
    _NV2_RANK = rank
    _INITIALIZED = True
    if rank == 0:
        logger.info("SM70 NV2 full-mesh 300 GB/s direct P2P collectives initialized (4x V100).")
    return True


def can_reduce_scatter(out: torch.Tensor, inp: torch.Tensor) -> bool:
    return (
        _INITIALIZED
        and inp.is_cuda
        and out.is_cuda
        and inp.dtype == torch.float16
        and out.dtype == torch.float16
        and inp.is_contiguous()
        and out.is_contiguous()
        and inp.data_ptr() % 16 == 0
        and out.data_ptr() % 16 == 0
        and inp.numel() == out.numel() * 4
        and inp.numel() % 32 == 0
        and inp.numel() * 2 <= MAX_PULL_BYTES
    )


def reduce_scatter_f16(out: torch.Tensor, inp: torch.Tensor) -> None:
    _EXT.nv2_reduce_scatter_f16(out, inp)


def can_all_gather(out: torch.Tensor, inp: torch.Tensor) -> bool:
    return (
        _INITIALIZED
        and inp.is_cuda
        and out.is_cuda
        and inp.dtype == torch.float16
        and out.dtype == torch.float16
        and inp.is_contiguous()
        and out.is_contiguous()
        and inp.data_ptr() % 16 == 0
        and out.data_ptr() % 16 == 0
        and out.numel() == inp.numel() * 4
        and inp.numel() % 8 == 0
        and inp.numel() * 2 <= MAX_PULL_BYTES
    )


def all_gather_f16(out: torch.Tensor, inp: torch.Tensor) -> None:
    _EXT.nv2_all_gather_f16(out, inp)


def can_all_reduce_2shot(inp: torch.Tensor) -> bool:
    return (
        _INITIALIZED
        and inp.is_cuda
        and inp.dtype == torch.float16
        and inp.is_contiguous()
        and inp.data_ptr() % 16 == 0
        and inp.numel() % 8 == 0
        and 64 * 1024 <= inp.numel() * 2 <= MAX_PULL_BYTES
    )


def all_reduce_2shot_f16(inp: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    if out is None:
        out = inp
    _EXT.nv2_all_reduce_2shot_f16(out, inp)
    return out


def can_push_ar(inp: torch.Tensor) -> bool:
    return (
        _INITIALIZED
        and inp.is_cuda
        and inp.dtype == torch.float16
        and inp.is_contiguous()
        and inp.data_ptr() % 16 == 0
        and inp.numel() % 8 == 0
        and inp.numel() * 2 <= MAX_PUSH_BYTES
    )


def push_ar_f16(inp: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    if out is None:
        out = inp
    _EXT.nv2_push_ar_f16(out, inp)
    return out


def push_ar_hc_down_gate_f16(
    partial_down_gate: torch.Tensor,
    need_gate: bool = True,
    hc_lowrank: Optional[int] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    m = partial_down_gate.shape[0]
    d = hc_lowrank if hc_lowrank is not None else (
        partial_down_gate.shape[1] - 8 if need_gate else partial_down_gate.shape[1]
    )
    down_silu = torch.empty((m, d), dtype=torch.float16, device=partial_down_gate.device)
    gate_r = torch.empty((m,), dtype=torch.float32, device=partial_down_gate.device) if need_gate else None
    _EXT.nv2_push_ar_hc_down_gate_f16(partial_down_gate, down_silu, gate_r)
    return down_silu, gate_r


def push_ar_branch_combine_norm_f16(
    block_out_partial: torch.Tensor,
    res_r: torch.Tensor,
    gate_r: torch.Tensor,
    gamma_r: Optional[torch.Tensor],
    eps: float = 1e-6,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    out_res_r = torch.empty_like(res_r)
    out_normed_r = torch.empty_like(res_r) if gamma_r is not None else None
    _EXT.nv2_push_ar_branch_combine_norm_f16(
        block_out_partial, res_r, gate_r, gamma_r, out_res_r, out_normed_r, float(eps)
    )
    return out_res_r, out_normed_r


def branch_hc_enter_f16(
    full_hidden: torch.Tensor,
    gamma_r: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = full_hidden.shape[0]
    h = full_hidden.shape[1] // 4
    out_res_r = torch.empty((m, h), dtype=torch.float16, device=full_hidden.device)
    out_normed_r = torch.empty((m, h), dtype=torch.float16, device=full_hidden.device)
    if m > 0:
        _EXT.nv2_branch_hc_enter_f16(full_hidden, gamma_r, out_res_r, out_normed_r, float(eps))
    return out_res_r, out_normed_r


def branch_hc_down_gate_gemv_push_ar_f16(
    x_norm_r: torch.Tensor,
    w_down_gate_r: torch.Tensor,
    need_gate: bool = True,
    hc_lowrank: Optional[int] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    m = x_norm_r.shape[0]
    d = hc_lowrank if hc_lowrank is not None else (
        w_down_gate_r.shape[0] - 8 if need_gate else w_down_gate_r.shape[0]
    )
    down_silu = torch.empty((m, d), dtype=torch.float16, device=x_norm_r.device)
    gate_r = torch.empty((m,), dtype=torch.float32, device=x_norm_r.device) if need_gate else None
    _EXT.nv2_branch_hc_down_gate_gemv_push_ar_f16(x_norm_r, w_down_gate_r, down_silu, gate_r)
    return down_silu, gate_r


def branch_hc_up_mul_push_ar_gemv_f16(
    down_silu: torch.Tensor,
    w_up_r: torch.Tensor,
    x_norm_r: torch.Tensor,
) -> torch.Tensor:
    out_mixed = torch.empty_like(x_norm_r)
    _EXT.nv2_branch_hc_up_mul_push_ar_gemv_f16(down_silu, w_up_r, x_norm_r, out_mixed)
    return out_mixed


def branch_hc_down_up_hmma_push_ar_f16(
    x_norm_r: torch.Tensor,
    w_down_gate_r: torch.Tensor,
    w_up_r: torch.Tensor,
    need_gate: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    m = x_norm_r.shape[0]
    out_mixed = torch.empty_like(x_norm_r)
    gate_r = torch.empty((m,), dtype=torch.float32, device=x_norm_r.device) if need_gate else None
    _EXT.nv2_branch_hc_down_up_hmma_push_ar_f16(
        x_norm_r, w_down_gate_r, w_up_r, out_mixed, gate_r
    )
    return out_mixed, gate_r


def branch_hc_sig_mul_push_ar_f16(
    up_r: torch.Tensor,
    x_norm_r: torch.Tensor,
) -> torch.Tensor:
    out_mixed = torch.empty_like(x_norm_r)
    _EXT.nv2_branch_hc_sig_mul_push_ar_f16(up_r, x_norm_r, out_mixed)
    return out_mixed


def branch_gather_f16(res_r: torch.Tensor) -> torch.Tensor:
    m, h = res_r.shape
    out_full = torch.empty((m, h * 4), dtype=torch.float16, device=res_r.device)
    if m > 0:
        _EXT.nv2_branch_gather_f16(res_r, out_full)
    return out_full


def branch_mean_f16(res_r: torch.Tensor) -> torch.Tensor:
    m, h = res_r.shape
    out_mean = torch.empty((m, h), dtype=torch.float16, device=res_r.device)
    if m > 0:
        _EXT.nv2_branch_mean_f16(res_r, out_mean)
    return out_mean


_HC_WEIGHT_AG_BUFS: dict[tuple[int, int, int], list[tuple[torch.Tensor, torch.Tensor]]] = {}
_WEIGHT_ARENA_TENSOR: Optional[torch.Tensor] = None
_WEIGHT_ARENA_READY: bool = False
_WEIGHT_ARENA_H: int = 2560
_WEIGHT_ARENA_D: int = 320
_PREFETCH_STREAM: Optional[torch.cuda.Stream] = None
_SLOT_READY: list[torch.cuda.Event] = []
_SLOT_FREE: list[torch.cuda.Event] = []
_SLOT_FREE_RECORDED: list[bool] = [False, False]
_PENDING_PREFETCH: list[int] = [-1, -1]
_PREFETCH_CTAS: int = int(os.environ.get("SGLANG_SM70_NV2_PREFETCH_CTAS", "16"))
_ASYNC_PREFETCH_ENABLED: bool = os.environ.get("SGLANG_SM70_NV2_ASYNC_PREFETCH", "0") == "1"


def _ensure_hc_ag_slots(
    dev: torch.device,
    hidden_size: Optional[int] = None,
    hc_lowrank: Optional[int] = None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    h = _WEIGHT_ARENA_H if hidden_size is None else hidden_size
    d = _WEIGHT_ARENA_D if hc_lowrank is None else hc_lowrank
    key = (idx, h, d)
    slots = _HC_WEIGHT_AG_BUFS.get(key)
    if slots is None:
        slots = [
            (
                torch.empty((d, h * 4), dtype=torch.float16, device=dev),
                torch.empty((h * 4, d), dtype=torch.float16, device=dev),
            )
            for _ in range(2)
        ]
        _HC_WEIGHT_AG_BUFS[key] = slots
    return slots


def register_branch_weight_arena(blocks: list, tp_group) -> bool:
    """Pack all branch-sharded HC weights into one static read-only CUDA IPC arena
    for zero-barrier direct NV2 pulls and async prefill weight prefetch."""
    global _WEIGHT_ARENA_TENSOR, _WEIGHT_ARENA_READY, _WEIGHT_ARENA_H, _WEIGHT_ARENA_D
    global _PREFETCH_STREAM, _SLOT_READY, _SLOT_FREE
    if not _INITIALIZED or _WEIGHT_ARENA_READY or not blocks:
        return _WEIGHT_ARENA_READY
    if os.environ.get("SGLANG_SM70_NV2_WEIGHT_ARENA", "1") != "1":
        return False
    try:
        cpu_group = getattr(tp_group, "cpu_group", tp_group)
        dev_id = torch.cuda.current_device()
        num_blocks = len(blocks)
        d, h = int(blocks[0]._branch_w_down_r.shape[0]), int(blocks[0]._branch_w_down_r.shape[1])
        arena_view, local_handle = _EXT.alloc_and_export_weight_arena(dev_id, num_blocks, h, d)
        for idx, blk in enumerate(blocks):
            arena_view[idx, 0].copy_(blk._branch_w_down_r.reshape(-1))
            arena_view[idx, 1].copy_(blk._branch_w_up_r.reshape(-1))
            # Point _branch_w_up_r directly into the static arena to free replicated VRAM
            blk._branch_w_up_r.data = arena_view[idx, 1].view(h, d)
            blk._sm70_branch_arena_idx = idx
        torch.cuda.synchronize(dev_id)

        gathered = [None for _ in range(4)]
        dist.all_gather_object(gathered, local_handle, group=cpu_group)
        _EXT.open_weight_arena_handles(dev_id, gathered)
        dist.barrier(group=cpu_group)

        _WEIGHT_ARENA_TENSOR = arena_view
        _WEIGHT_ARENA_H = h
        _WEIGHT_ARENA_D = d
        _PREFETCH_STREAM = torch.cuda.Stream(device=dev_id)
        _SLOT_READY = [torch.cuda.Event(), torch.cuda.Event()]
        _SLOT_FREE = [torch.cuda.Event(), torch.cuda.Event()]
        _SLOT_FREE_RECORDED[0] = False
        _SLOT_FREE_RECORDED[1] = False
        _PENDING_PREFETCH[0] = -1
        _PENDING_PREFETCH[1] = -1
        _ensure_hc_ag_slots(torch.device("cuda", dev_id), h, d)
        _WEIGHT_ARENA_READY = True
        if _NV2_RANK == 0:
            logger.info(
                "SM70 NV2 static Branch-HC weight arena registered (%d blocks, H=%d, D=%d, zero-barrier async prefetch active).",
                num_blocks, h, d,
            )
        return True
    except Exception as exc:
        logger.warning("Failed to register SM70 NV2 Branch-HC weight arena: %s", exc)
        return False


def prefetch_hc_weights(block_idx: int, slot: int) -> None:
    """Asynchronously pull block_idx's full FP16 HC weights over NV2 on _PREFETCH_STREAM."""
    if (
        not _ASYNC_PREFETCH_ENABLED
        or not _WEIGHT_ARENA_READY
        or block_idx < 0
        or _PREFETCH_STREAM is None
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    slot = slot & 1
    slots = _ensure_hc_ag_slots(_WEIGHT_ARENA_TENSOR.device, _WEIGHT_ARENA_H, _WEIGHT_ARENA_D)
    out_w_down, out_w_up = slots[slot]
    with torch.cuda.stream(_PREFETCH_STREAM):
        if _SLOT_FREE_RECORDED[slot]:
            _PREFETCH_STREAM.wait_event(_SLOT_FREE[slot])
            _SLOT_FREE_RECORDED[slot] = False
        _EXT.nv2_direct_gather_hc_weights_f16(block_idx, out_w_down, out_w_up, _PREFETCH_CTAS)
        _SLOT_READY[slot].record(_PREFETCH_STREAM)
    _PENDING_PREFETCH[slot] = block_idx


def acquire_hc_weights(
    block_idx: int,
    w_down_r: torch.Tensor,
    w_up_r: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return full [D, 4*H] and [4*H, D] FP16 HC weights and slot index."""
    dev = w_down_r.device
    d, h = int(w_down_r.shape[0]), int(w_down_r.shape[1])
    slots = _ensure_hc_ag_slots(dev, h, d)
    if _WEIGHT_ARENA_READY and block_idx >= 0:
        cur = torch.cuda.current_stream(dev)
        if _PENDING_PREFETCH[0] == block_idx:
            cur.wait_event(_SLOT_READY[0])
            _PENDING_PREFETCH[0] = -1
            return slots[0][0], slots[0][1], 0
        if _PENDING_PREFETCH[1] == block_idx:
            cur.wait_event(_SLOT_READY[1])
            _PENDING_PREFETCH[1] = -1
            return slots[1][0], slots[1][1], 1
        # Inline zero-barrier direct gather into slot 0 (wait if slot 0 had a stale prefetch)
        if _PENDING_PREFETCH[0] != -1:
            cur.wait_event(_SLOT_READY[0])
            _PENDING_PREFETCH[0] = -1
        out_w_down, out_w_up = slots[0]
        _EXT.nv2_direct_gather_hc_weights_f16(block_idx, out_w_down, out_w_up, 80)
        return out_w_down, out_w_up, 0

    out_w_down, out_w_up = slots[0]
    _EXT.nv2_all_gather_hc_weights_f16(w_down_r, w_up_r, out_w_down, out_w_up)
    return out_w_down, out_w_up, -1


def release_hc_weights(slot: int) -> None:
    if slot in (0, 1) and _WEIGHT_ARENA_READY:
        _SLOT_FREE[slot].record(torch.cuda.current_stream())
        _SLOT_FREE_RECORDED[slot] = True


def all_gather_hc_weights_f16(
    w_down_r: torch.Tensor,
    w_up_r: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_w_down, out_w_up, _ = acquire_hc_weights(-1, w_down_r, w_up_r)
    return out_w_down, out_w_up


_ALLOW_MOE_RS: bool = False
_PENDING_MOE_RS_SHARED: Optional[torch.Tensor] = None
_PENDING_MOE_RS_ACTIVE: bool = False


def set_allow_moe_rs(flag: bool) -> None:
    global _ALLOW_MOE_RS
    _ALLOW_MOE_RS = flag


def is_moe_rs_allowed() -> bool:
    return _ALLOW_MOE_RS


_PENDING_MOE_RS_SHARED_GATE: Optional[torch.Tensor] = None
_CONSUMED_MOE_RS_SHARED_GATE: Optional[torch.Tensor] = None


def set_pending_moe_rs(
    shared_out: Optional[torch.Tensor],
    shared_gate: Optional[torch.Tensor] = None,
) -> None:
    global _PENDING_MOE_RS_SHARED, _PENDING_MOE_RS_SHARED_GATE, _PENDING_MOE_RS_ACTIVE, _CONSUMED_MOE_RS_SHARED_GATE
    _PENDING_MOE_RS_SHARED = shared_out
    _PENDING_MOE_RS_SHARED_GATE = shared_gate
    _CONSUMED_MOE_RS_SHARED_GATE = None
    _PENDING_MOE_RS_ACTIVE = True


def clear_pending_moe_rs() -> None:
    global _PENDING_MOE_RS_SHARED, _PENDING_MOE_RS_SHARED_GATE, _PENDING_MOE_RS_ACTIVE, _CONSUMED_MOE_RS_SHARED_GATE
    _PENDING_MOE_RS_SHARED = None
    _PENDING_MOE_RS_SHARED_GATE = None
    _CONSUMED_MOE_RS_SHARED_GATE = None
    _PENDING_MOE_RS_ACTIVE = False


def pop_pending_moe_rs() -> tuple[bool, Optional[torch.Tensor]]:
    global _PENDING_MOE_RS_SHARED, _PENDING_MOE_RS_SHARED_GATE, _PENDING_MOE_RS_ACTIVE, _CONSUMED_MOE_RS_SHARED_GATE
    if not _PENDING_MOE_RS_ACTIVE:
        _CONSUMED_MOE_RS_SHARED_GATE = None
        return False, None
    s = _PENDING_MOE_RS_SHARED
    _CONSUMED_MOE_RS_SHARED_GATE = _PENDING_MOE_RS_SHARED_GATE
    _PENDING_MOE_RS_SHARED = None
    _PENDING_MOE_RS_SHARED_GATE = None
    _PENDING_MOE_RS_ACTIVE = False
    return True, s


def can_moe_sum_add_rs(m: int, h: int, dtype: torch.dtype, device: torch.device) -> bool:
    return (
        _INITIALIZED
        and os.environ.get("SGLANG_SM70_NV2_FUSED_MOE_RS", "1") == "1"
        and device.type == "cuda"
        and dtype == torch.float16
        and m >= 4
        and m % 4 == 0
        and h % 8 == 0
        and m * h * 2 <= MAX_PULL_BYTES
    )


def moe_sum_add_reduce_scatter_f16(
    down_out: torch.Tensor,
    shared_out: Optional[torch.Tensor],
    shared_gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    global _CONSUMED_MOE_RS_SHARED_GATE
    if shared_gate is None:
        shared_gate = _CONSUMED_MOE_RS_SHARED_GATE
    _CONSUMED_MOE_RS_SHARED_GATE = None
    m, _topk, h = down_out.shape
    out_local = torch.empty((m // 4, h), dtype=torch.float16, device=down_out.device)
    _EXT.nv2_moe_sum_add_reduce_scatter_f16(
        down_out.contiguous(),
        shared_out.contiguous() if shared_out is not None else None,
        shared_gate.to(dtype=torch.float16).contiguous() if shared_gate is not None else None,
        out_local,
    )
    return out_local


def moe_unpermute_add_reduce_scatter_f16(
    sorted_out: torch.Tensor,
    topk_weights: Optional[torch.Tensor],
    inv_perm_idx: torch.Tensor,
    shared_out: Optional[torch.Tensor],
    shared_gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    global _CONSUMED_MOE_RS_SHARED_GATE
    if shared_gate is None:
        shared_gate = _CONSUMED_MOE_RS_SHARED_GATE
    _CONSUMED_MOE_RS_SHARED_GATE = None
    m = inv_perm_idx.shape[0]
    h = sorted_out.shape[1]
    out_local = torch.empty((m // 4, h), dtype=torch.float16, device=sorted_out.device)
    _EXT.nv2_moe_unpermute_add_reduce_scatter_f16(
        sorted_out.contiguous(),
        topk_weights.to(dtype=torch.float32).contiguous() if topk_weights is not None else None,
        inv_perm_idx.to(dtype=torch.int32).contiguous(),
        shared_out.contiguous() if shared_out is not None else None,
        shared_gate.to(dtype=torch.float16).contiguous() if shared_gate is not None else None,
        out_local,
    )
    return out_local


def can_local_top1(local_logits: torch.Tensor, valid_cols: int) -> bool:
    return (
        _INITIALIZED
        and local_logits.is_cuda
        and local_logits.dtype == torch.float16
        and local_logits.ndim == 2
        and local_logits.stride(1) == 1
        and 1 <= local_logits.shape[0] <= 1024
        and 0 < valid_cols <= local_logits.shape[1]
    )


def local_top1_f16(
    local_logits: torch.Tensor, valid_cols: int, shard_start: int
) -> torch.Tensor:
    out_ids = torch.empty(
        (local_logits.shape[0],), dtype=torch.int64, device=local_logits.device
    )
    _EXT.nv2_local_top1_f16(local_logits, int(valid_cols), int(shard_start), out_ids)
    return out_ids


def can_broadcast_rank0(buf: torch.Tensor) -> bool:
    if not (_INITIALIZED and buf.is_cuda and buf.is_contiguous()):
        return False
    nbytes = buf.numel() * buf.element_size()
    return (nbytes & 3) == 0 and nbytes <= MAX_PULL_BYTES


def broadcast_rank0_inplace(buf: torch.Tensor) -> torch.Tensor:
    _EXT.nv2_broadcast_rank0_u32(buf)
    return buf


def can_all_gather_dim1_f16_to_f32(local_in: torch.Tensor, vocab_size: int) -> bool:
    if not (
        _INITIALIZED
        and local_in.is_cuda
        and local_in.dtype == torch.float16
        and local_in.ndim == 2
        and local_in.is_contiguous()
    ):
        return False
    m, n_local = local_in.shape
    return (
        m > 0
        and (n_local & 7) == 0
        and vocab_size <= 4 * n_local
        and m * n_local * 2 <= MAX_PULL_BYTES
    )


def all_gather_dim1_f16_to_f32(
    local_in: torch.Tensor, vocab_size: int
) -> torch.Tensor:
    out = torch.empty(
        (local_in.shape[0], vocab_size),
        dtype=torch.float32,
        device=local_in.device,
    )
    _EXT.nv2_all_gather_dim1_f16_to_f32(local_in, out)
    return out


def can_hc_sig_mul_mean(
    up: torch.Tensor, x: torch.Tensor, hc_count: int, hidden_size: int
) -> bool:
    ext = _EXT if _EXT is not None else _load_ext()
    return (
        ext is not None
        and hc_count == 4
        and (hidden_size & 7) == 0
        and up.is_cuda
        and x.is_cuda
        and up.dtype == torch.float16
        and x.dtype == torch.float16
        and up.ndim == 2
        and up.shape == x.shape
        and up.shape[1] == 4 * hidden_size
        and up.is_contiguous()
        and x.is_contiguous()
        and up.data_ptr() % 16 == 0
        and x.data_ptr() % 16 == 0
    )


def hc_sig_mul_mean_f16(
    up: torch.Tensor, x: torch.Tensor, hidden_size: int
) -> torch.Tensor:
    ext = _EXT if _EXT is not None else _load_ext()
    out = torch.empty((up.shape[0], hidden_size), dtype=torch.float16, device=up.device)
    ext.hc_sig_mul_mean_f16(up, x, out)
    return out


def can_hc_sig_mul_mean_all_gather(
    up_or_x: torch.Tensor, hc_count: int, hidden_size: int
) -> bool:
    return (
        _INITIALIZED
        and hc_count == 4
        and (hidden_size & 7) == 0
        and up_or_x.is_cuda
        and up_or_x.dtype == torch.float16
        and up_or_x.ndim == 2
        and up_or_x.shape[1] == 4 * hidden_size
        and up_or_x.is_contiguous()
        and up_or_x.data_ptr() % 16 == 0
        and up_or_x.shape[0] > 0
        and up_or_x.shape[0] * 4 * hidden_size * 2 <= MAX_PULL_BYTES
    )


def hc_sig_mul_mean_all_gather_f16(
    up: torch.Tensor, x: torch.Tensor, hidden_size: int
) -> torch.Tensor:
    out = torch.empty(
        (up.shape[0] * 4, hidden_size), dtype=torch.float16, device=up.device
    )
    _EXT.nv2_hc_sig_mul_mean_push_ag_f16(up, x, out)
    return out


def hc_sig_mul_mean_all_gather_gate_f16(
    up: torch.Tensor,
    x: torch.Tensor,
    inject_weight: torch.Tensor,
    hidden_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    gate_out = torch.empty((up.shape[0], 4), dtype=torch.float16, device=up.device)
    if (
        hidden_size == 2048
        and os.environ.get("SGLANG_SM70_NV2_AG_ZEROCOPY", "1") != "0"
        and hasattr(_EXT, "nv2_hc_sig_mul_mean_push_ag_gate_zc_f16")
    ):
        out = _EXT.nv2_hc_sig_mul_mean_push_ag_gate_zc_f16(up, x, inject_weight, gate_out)
        return out, gate_out
    out = torch.empty(
        (up.shape[0] * 4, hidden_size), dtype=torch.float16, device=up.device
    )
    _EXT.nv2_hc_sig_mul_mean_push_ag_gate_f16(up, x, inject_weight, out, gate_out)
    return out, gate_out


def hc_combine_norm_precomputed_gate_f16(
    y: torch.Tensor,
    residual: torch.Tensor,
    gate_buf: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    ext = _EXT if _EXT is not None else _load_ext()
    out = torch.empty_like(residual)
    normed = torch.empty_like(residual)
    ext.hc_combine_norm_precomputed_gate_f16(
        y, residual, gate_buf, gamma, out, normed, float(eps)
    )
    return out, normed


def can_hc_combine_norm_large_m(
    y: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    gamma: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> bool:
    ext = _EXT if _EXT is not None else _load_ext()
    return (
        ext is not None
        and hc_count == 4
        and hidden_size in (2048, 2560)
        and y.is_cuda
        and y.dtype == torch.float16
        and y.ndim == 2
        and y.shape[0] > 128
        and y.shape[1] == hidden_size
        and residual.shape == (y.shape[0], 4 * hidden_size)
        and normed_residual.shape == residual.shape
        and inject_weight.shape == (4, 4 * hidden_size)
        and gamma.shape == (4 * hidden_size,)
        and all(
            t.is_cuda
            and t.dtype == torch.float16
            and t.is_contiguous()
            and t.data_ptr() % 16 == 0
            for t in (y, residual, normed_residual, inject_weight, gamma)
        )
    )


def hc_combine_norm_large_m_f16(
    y: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    ext = _EXT if _EXT is not None else _load_ext()
    gate_buf = torch.empty((y.shape[0], 4), dtype=torch.float16, device=y.device)
    out = torch.empty_like(residual)
    normed = torch.empty_like(residual)
    ext.hc_combine_norm_large_m_f16(
        y, residual, normed_residual, inject_weight, gamma, gate_buf, out, normed, float(eps)
    )
    return out, normed


def can_push_ar_wide(
    partial1: torch.Tensor,
    streams: torch.Tensor,
) -> bool:
    return (
        _INITIALIZED
        and partial1.is_cuda
        and partial1.dtype == torch.float16
        and streams.dtype == torch.float16
        and partial1.ndim == 2
        and partial1.shape[1] == 3072
        and streams.shape[1] == 9216
        and 1 <= partial1.shape[0] <= 512
        and partial1.is_contiguous()
        and streams.is_contiguous()
        and partial1.data_ptr() % 16 == 0
        and streams.data_ptr() % 16 == 0
    )


def push_ar_wide_write_read_rmsnorm_f16(
    partial1: torch.Tensor,
    streams: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    read_logit1: torch.Tensor,
    norm_w1: torch.Tensor,
    eps1: float,
    max_forget: float,
    partial2: Optional[torch.Tensor] = None,
    read_logit2: Optional[torch.Tensor] = None,
    norm_w2: Optional[torch.Tensor] = None,
    eps2: float = 1e-6,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    out1 = torch.empty_like(partial1)
    out2 = torch.empty_like(partial1) if (read_logit2 is not None and norm_w2 is not None) else None
    _EXT.nv2_push_ar_wide_write_read_rmsnorm_f16(
        partial1,
        partial2,
        streams,
        write_logit,
        retention_logit,
        read_logit1,
        norm_w1,
        out1,
        read_logit2,
        norm_w2,
        out2,
        float(eps1),
        float(eps2),
        float(max_forget),
    )
    return out1, out2


def can_push_ar_rmsnorm_slice(
    partial: torch.Tensor,
    slice_start: int,
    slice_len: int,
) -> bool:
    return (
        _INITIALIZED
        and partial.is_cuda
        and partial.dtype == torch.float16
        and partial.ndim == 2
        and partial.shape[1] == 768
        and 1 <= partial.shape[0] <= 2048
        and (slice_start % 8) == 0
        and (slice_len % 8) == 0
        and partial.is_contiguous()
        and partial.data_ptr() % 16 == 0
    )


def push_ar_rmsnorm_slice_f16(
    partial: torch.Tensor,
    norm_w: torch.Tensor,
    slice_start: int,
    slice_len: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    out = torch.empty((partial.shape[0], slice_len), dtype=torch.float16, device=partial.device)
    _EXT.nv2_push_ar_rmsnorm_slice_f16(
        partial, norm_w, out, int(slice_start), int(slice_len), float(eps)
    )
    return out


def can_2shot_sp4_wide(
    partial1: torch.Tensor,
    streams_shard: torch.Tensor,
) -> bool:
    if not (
        _INITIALIZED
        and partial1.is_cuda
        and partial1.dtype == torch.float16
        and streams_shard.dtype == torch.float16
        and partial1.ndim == 2
        and partial1.shape[1] == 3072
        and streams_shard.shape[1] == 9216
        and partial1.shape[0] >= 256
        and partial1.is_contiguous()
        and streams_shard.is_contiguous()
        and partial1.data_ptr() % 16 == 0
        and streams_shard.data_ptr() % 16 == 0
    ):
        return False
    m_shard = (partial1.shape[0] + 3) // 4
    return (
        streams_shard.shape[0] == m_shard
        and m_shard * 4 * 3072 * 2 <= MAX_PULL_BYTES
    )


def sp4_wide_write_read_rmsnorm_f16(
    partial1: torch.Tensor,
    streams_shard: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    read_logit1: torch.Tensor,
    norm_w1: torch.Tensor,
    eps1: float,
    max_forget: float,
    partial2: Optional[torch.Tensor] = None,
    read_logit2: Optional[torch.Tensor] = None,
    norm_w2: Optional[torch.Tensor] = None,
    eps2: float = 1e-6,
    out1_buf: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    out1 = out1_buf if (out1_buf is not None and out1_buf.shape == partial1.shape) else torch.empty_like(partial1)
    m_shard = (partial1.shape[0] + 3) // 4
    out2 = (
        torch.empty((m_shard, partial1.shape[1]), dtype=torch.float16, device=partial1.device)
        if (read_logit2 is not None and norm_w2 is not None)
        else None
    )
    _EXT.nv2_2shot_wide_write_read_rmsnorm_f16(
        partial1,
        partial2,
        streams_shard,
        write_logit,
        retention_logit,
        read_logit1,
        norm_w1,
        out1,
        read_logit2,
        norm_w2,
        out2,
        float(eps1),
        float(eps2),
        float(max_forget),
    )
    return out1, out2


def can_2shot_rmsnorm_slice(
    partial: torch.Tensor,
    slice_start: int,
    slice_len: int,
) -> bool:
    if not (
        _INITIALIZED
        and partial.is_cuda
        and partial.dtype == torch.float16
        and partial.ndim == 2
        and partial.shape[1] == 768
        and partial.shape[0] >= 1
        and (slice_start % 8) == 0
        and (slice_len % 8) == 0
        and partial.is_contiguous()
        and partial.data_ptr() % 16 == 0
    ):
        return False
    m_shard = (partial.shape[0] + 3) // 4
    return m_shard * 4 * 768 * 2 <= MAX_PULL_BYTES


def ar_2shot_rmsnorm_slice_f16(
    partial: torch.Tensor,
    norm_w: torch.Tensor,
    slice_start: int,
    slice_len: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    out = torch.empty((partial.shape[0], slice_len), dtype=torch.float16, device=partial.device)
    _EXT.nv2_2shot_rmsnorm_slice_f16(
        partial, norm_w, out, int(slice_start), int(slice_len), float(eps)
    )
    return out


def can_sandwich_norm_push(inp: torch.Tensor) -> bool:
    return (
        _INITIALIZED
        and _EXT is not None
        and hasattr(_EXT, "nv2_push_ar_sandwich_norm_f16")
        and inp.is_cuda
        and inp.dtype == torch.float16
        and inp.ndim == 2
        and inp.shape[0] >= 1
        and inp.shape[1] <= 8192
        and (inp.shape[1] % 8) == 0
        and inp.is_contiguous()
        and (inp.data_ptr() % 16) == 0
        and inp.numel() * 2 <= MAX_PUSH_BYTES
    )


def can_sandwich_norm_2shot_sp4(inp: torch.Tensor) -> bool:
    if not (
        _INITIALIZED
        and _EXT is not None
        and hasattr(_EXT, "nv2_2shot_sp4_sandwich_norm_f16")
        and inp.is_cuda
        and inp.dtype == torch.float16
        and inp.ndim == 2
        and inp.shape[0] >= 1
        and inp.shape[1] <= 8192
        and (inp.shape[1] % 8) == 0
        and inp.is_contiguous()
        and (inp.data_ptr() % 16) == 0
    ):
        return False
    m_shard = (inp.shape[0] + 3) // 4
    return m_shard * 4 * inp.shape[1] * 2 <= MAX_PULL_BYTES


def push_ar_sandwich_norm_f16(
    inp: torch.Tensor,
    residual: torch.Tensor,
    hidden_out: torch.Tensor,
    post_w: torch.Tensor,
    next_w: torch.Tensor,
    post_eps: float,
    next_eps: float,
    next_gemma: bool = True,
) -> None:
    _EXT.nv2_push_ar_sandwich_norm_f16(
        inp,
        residual,
        hidden_out,
        post_w,
        next_w,
        float(post_eps),
        float(next_eps),
        bool(next_gemma),
    )


def sp4_2shot_sandwich_norm_f16(
    inp: torch.Tensor,
    residual: torch.Tensor,
    hidden_out: torch.Tensor,
    post_w: torch.Tensor,
    next_w: torch.Tensor,
    post_eps: float,
    next_eps: float,
    next_gemma: bool = True,
) -> None:
    m = inp.shape[0]
    h = inp.shape[1]
    max_chunk = (MAX_PULL_BYTES // (h * 2)) // 4 * 4
    if m <= max_chunk:
        _EXT.nv2_2shot_sp4_sandwich_norm_f16(
            inp,
            residual,
            hidden_out,
            post_w,
            next_w,
            float(post_eps),
            float(next_eps),
            bool(next_gemma),
        )
    else:
        for start in range(0, m, max_chunk):
            end = min(start + max_chunk, m)
            _EXT.nv2_2shot_sp4_sandwich_norm_f16(
                inp[start:end].contiguous(),
                residual[start:end],
                hidden_out[start:end],
                post_w,
                next_w,
                float(post_eps),
                float(next_eps),
                bool(next_gemma),
            )


def get_push_epilogue_ptrs() -> tuple[int, int, int, int, int, int]:
    """Return (self_ptr, push1, push2, push3, d_epoch_ptr, epoch_stride_bytes)."""
    ptrs = _EXT.get_push_epilogue_ptrs()
    return (int(ptrs[0]), int(ptrs[1]), int(ptrs[2]), int(ptrs[3]), int(ptrs[4]), int(ptrs[5]))


def recv_ar_sandwich_norm_f16(
    residual: torch.Tensor,
    hidden_out: torch.Tensor,
    post_w: torch.Tensor,
    next_w: torch.Tensor,
    post_eps: float,
    next_eps: float,
    next_gemma: bool = True,
) -> None:
    _EXT.nv2_recv_ar_sandwich_norm_f16(
        residual,
        hidden_out,
        post_w,
        next_w,
        float(post_eps),
        float(next_eps),
        bool(next_gemma),
    )
