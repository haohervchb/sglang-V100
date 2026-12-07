"""Native Volta (SM70) Block-128x128 FP8 (E4M3FN) W8A16 MoE extension."""

from __future__ import annotations

import fcntl
import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

import torch
from torch.utils.cpp_extension import load

logger = logging.getLogger(__name__)

_EXT = None
_EXT_FAILED = False
# Immutable 1-element dummy tensors for unused HMMA args on the sel==0 decode path.
# Never mutated, never resized, never replaced (100% CUDA-graph safe).
_DUMMY_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_DEV_TOTAL_MEM: dict[int, int] = {}
_ENV_MOE_MODE: Optional[int] = None
_ENV_MOE_V5: Optional[bool] = None
_ENV_MOE_FUSE_RS: Optional[bool] = None
_ENV_MOE_SORTED_RS: Optional[bool] = None
_ENV_FAST_TOPK8: Optional[bool] = None


def _default_build_dir() -> Path:
    env_dir = os.environ.get("SGLANG_SM70_FP8_MOE_BUILD_DIR")
    if env_dir:
        return Path(env_dir)
    prebuilt = Path("/opt/sglang-v100-prebuilt/fp8_moe")
    if prebuilt.is_dir():
        return prebuilt
    home_cache = Path(os.path.expanduser("~/.cache/sglang-v100/sm70_fp8_moe"))
    try:
        home_cache.mkdir(parents=True, exist_ok=True)
        if os.access(home_cache, os.W_OK):
            return home_cache
    except OSError:
        pass
    return Path(tempfile.gettempdir()) / "sglang-v100-cache" / "sm70_fp8_moe"


def load_fp8_moe_ext():
    global _EXT, _EXT_FAILED
    if _EXT is not None:
        return _EXT
    if _EXT_FAILED:
        return None
    prebuild = os.environ.get("SGLANG_SM70_PREBUILD", "0") == "1"
    if not prebuild:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
            return None
    src = Path(__file__).resolve().parent / "csrc" / "sm70_fp8_moe.cu"
    build_dir = _default_build_dir()
    so_path = build_dir / "sm70_fp8_moe_ext.so"
    if so_path.is_file() and (not src.is_file() or so_path.stat().st_mtime >= src.stat().st_mtime):
        import importlib.util

        spec = importlib.util.spec_from_file_location("sm70_fp8_moe_ext", str(so_path))
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _EXT = mod
            return _EXT
    build_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.0")
    lock_path = build_dir / ".build.lock"
    try:
        with open(lock_path, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            stale_baton = build_dir / "lock"
            if stale_baton.exists():
                stale_baton.unlink(missing_ok=True)
            _EXT = load(
                name="sm70_fp8_moe_ext",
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
        logger.warning("Failed to build sm70_fp8_moe_ext: %s", exc)
        _EXT_FAILED = True
        return None
    return _EXT


def can_use_sm70_fp8_moe(
    block_shape: Optional[list[int]],
    num_experts: int,
    intermediate_size: int,
    hidden_size: int,
) -> bool:
    if os.environ.get("SGLANG_SM70_FP8_MOE", "1") == "0":
        return False
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        return False
    if block_shape != [128, 128]:
        return False
    if (
        num_experts > 512
        or intermediate_size % 128 != 0
        or hidden_size % 128 != 0
    ):
        return False
    return load_fp8_moe_ext() is not None


def repack_fp8_moe_weights(
    w13: torch.Tensor,
    w13_scale_inv: torch.Tensor,
    w2: torch.Tensor,
    w2_scale_inv: torch.Tensor,
):
    ext = load_fp8_moe_ext()
    assert ext is not None, "sm70_fp8_moe_ext is unavailable"
    w13_u8 = w13.view(torch.uint8).contiguous()
    w13_q = ext.repack_fp8_weight(w13_u8, True)
    s13_256 = (w13_scale_inv.to(torch.float32) * 256.0).contiguous()
    w2_u8 = w2.view(torch.uint8).contiguous()
    w2_q = ext.repack_fp8_weight(w2_u8, False)
    s2_256 = (w2_scale_inv.to(torch.float32) * 256.0).contiguous()
    return w13_q, s13_256, w2_q, s2_256


def _get_dummy(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    idx = device.index if device.index is not None else 0
    pair = _DUMMY_CACHE.get(idx)
    if pair is None:
        pair = (
            torch.empty(1, dtype=torch.float32, device=device),
            torch.empty(1, dtype=torch.int32, device=device),
        )
        _DUMMY_CACHE[idx] = pair
    return pair


import threading as _threading

_PENDING_SD_REDUCE = _threading.local()


def set_pending_shared_down_reduce(
    shared_inter: torch.Tensor,
    w_down: torch.Tensor,
    x: torch.Tensor,
    w_gate: torch.Tensor,
    pre_gate: Optional[torch.Tensor] = None,
) -> None:
    _PENDING_SD_REDUCE.payload = (shared_inter, w_down, x, w_gate, pre_gate)
    _PENDING_SD_REDUCE.consumed = False


def pop_pending_shared_down_reduce():
    p = getattr(_PENDING_SD_REDUCE, "payload", None)
    _PENDING_SD_REDUCE.payload = None
    return p


def mark_shared_down_reduce_consumed() -> None:
    _PENDING_SD_REDUCE.consumed = True


def was_shared_down_reduce_consumed() -> bool:
    c = bool(getattr(_PENDING_SD_REDUCE, "consumed", False))
    _PENDING_SD_REDUCE.consumed = False
    return c


def clear_pending_shared_down_reduce() -> None:
    _PENDING_SD_REDUCE.payload = None


_PENDING_SORTED_ROUTES = _threading.local()


def set_pending_sorted_routes(
    sorted_routes: torch.Tensor,
    tile_experts: torch.Tensor,
    total_tiles: torch.Tensor,
    m: int,
    top_k: int,
    num_experts: int,
) -> None:
    _PENDING_SORTED_ROUTES.payload = (
        sorted_routes,
        tile_experts,
        total_tiles,
        m,
        top_k,
        num_experts,
    )


def pop_pending_sorted_routes():
    p = getattr(_PENDING_SORTED_ROUTES, "payload", None)
    _PENDING_SORTED_ROUTES.payload = None
    return p


def clear_pending_sorted_routes() -> None:
    _PENDING_SORTED_ROUTES.payload = None

def sm70_fp8_moe_forward(
    x: torch.Tensor,
    w13_q: torch.Tensor,
    s13_256: torch.Tensor,
    w2_q: torch.Tensor,
    s2_256: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    mode: int = -1,
) -> torch.Tensor:
    ext = load_fp8_moe_ext()
    assert ext is not None, "sm70_fp8_moe_ext is unavailable"
    if not x.is_contiguous():
        x = x.contiguous()
    if x.dtype != torch.float16:
        x = x.to(torch.float16)
    M, H = x.shape
    E_local = w13_q.shape[0]
    I = w13_q.shape[2] * 32
    top_k = topk_ids.shape[1]
    if out is None:
        out = torch.empty((M, H), dtype=torch.float16, device=x.device)
    if M == 0:
        return out
    ids32 = (
        topk_ids.to(torch.int32).contiguous()
        if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous()
        else topk_ids
    )
    wt32 = (
        topk_weights.to(torch.float32).contiguous()
        if topk_weights.dtype != torch.float32 or not topk_weights.is_contiguous()
        else topk_weights
    )

    num_routes = M * top_k
    # Always allocate transient per-call workspaces so CUDA graph capture owns
    # private-pool buffers that can never be freed or overwritten by a larger
    # eager prefill call later.

    global _ENV_MOE_MODE, _ENV_MOE_V5, _ENV_MOE_FUSE_RS, _ENV_MOE_SORTED_RS
    if _ENV_MOE_MODE is None:
        _ENV_MOE_MODE = int(os.environ.get("SGLANG_SM70_FP8_MOE_MODE", "-1"))
        _ENV_MOE_V5 = os.environ.get("SGLANG_SM70_FP8_MOE_V5", "1") != "0"
        _ENV_MOE_FUSE_RS = os.environ.get("SGLANG_SM70_FP8_MOE_FUSE_RS", "1") != "0"
        _ENV_MOE_SORTED_RS = os.environ.get("SGLANG_SM70_FP8_MOE_SORTED_RS", "1") != "0"
    env_mode = _ENV_MOE_MODE
    if mode < 0 and env_mode >= 0:
        mode = env_mode
    sel = mode
    if sel < 0:
        if M <= 4:
            sel = 0
        elif M <= 256:
            sel = 1
        elif M <= 448:
            sel = 2
        elif M <= 2048:
            sel = 3
        else:
            sel = 4
    use_decode = sel == 0 and (H % 128 == 0) and (I % 128 == 0) and top_k <= 16
    rs_active = False
    rs_shared = None
    _nv2 = None
    if M >= 256:
        from sglang.jit_kernel import sm70_nv2_p2p as _nv2_mod

        rs_active, rs_shared = _nv2_mod.pop_pending_moe_rs()
        if rs_active and _nv2_mod.can_moe_sum_add_rs(M, H, out.dtype, x.device):
            _nv2 = _nv2_mod
        else:
            rs_active = False
            rs_shared = None

    sd_reduce_payload = pop_pending_shared_down_reduce()
    sr_payload = pop_pending_sorted_routes()
    sd_reduce_active = False
    skip_reduce = False
    skip_sort = False
    inv_perm = None
    if use_decode:
        inter = torch.empty((num_routes, I), dtype=torch.float16, device=x.device)
        base_ctas = (I >> 5) * num_routes
        if base_ctas <= 32:
            out_f32 = torch.empty(num_routes * 2 * I * 4, dtype=torch.float32, device=x.device)
        elif base_ctas <= 64:
            out_f32 = torch.empty(num_routes * 2 * I * 2, dtype=torch.float32, device=x.device)
        else:
            out_f32 = torch.empty(0, dtype=torch.float32, device=x.device)
        sorted_routes = torch.empty(0, dtype=torch.int32, device=x.device)
        tile_experts = sorted_routes
        total_tiles = sorted_routes
    else:
        bm = 8 if sel == 1 else (16 if sel == 2 else (32 if sel == 3 else 64))
        max_tiles = min(num_routes, (num_routes + bm - 1) // bm + E_local)
        _inter_rows = (max_tiles * bm) if (bm in (32, 64) and I == 128 and _ENV_MOE_V5) else num_routes
        inter = torch.empty((_inter_rows, I), dtype=torch.float16, device=x.device)
        dev_idx = x.device.index if x.device.index is not None else 0
        total_mem = _DEV_TOTAL_MEM.get(dev_idx)
        if total_mem is None:
            total_mem = torch.cuda.get_device_properties(x.device).total_memory
            _DEV_TOTAL_MEM[dev_idx] = total_mem
        if H % 128 == 0:
            if M > 2048 and total_mem < 24 * 1024 * 1024 * 1024:
                n_slice = max(128, (((H * 2) // max(1, top_k)) // 128) * 128)
                n_slice = min(H, n_slice)
            else:
                n_slice = H
            if rs_active and n_slice == H and _ENV_MOE_FUSE_RS:
                skip_reduce = True
                use_sorted_rs = (
                    _ENV_MOE_SORTED_RS
                    and _ENV_MOE_V5
                    and I == 128
                    and H % 256 == 0
                    and bm in (32, 64)
                    and total_mem >= 24 * 1024 * 1024 * 1024
                )
                if use_sorted_rs:
                    inv_perm = torch.full((M, top_k), -1, dtype=torch.int32, device=x.device)
                    out_f32 = torch.empty((max_tiles * bm, H), dtype=torch.float16, device=x.device)
                else:
                    out_f32 = torch.empty((num_routes, H), dtype=torch.float16, device=x.device)
            else:
                if (
                    sd_reduce_payload is not None
                    and sel == 1
                    and n_slice == H
                    and top_k == 8
                    and hasattr(ext, "shared_down_gate_reduce_w2_f16")
                ):
                    skip_reduce = True
                    sd_reduce_active = True
                out_f32 = torch.empty((num_routes, n_slice), dtype=torch.float16, device=x.device)
        else:
            out_f32 = torch.empty((M, H), dtype=torch.float32, device=x.device)
        if (
            sr_payload is not None
            and sel == 1
            and I == 128
            and (H % 256 == 0)
            and sr_payload[3] == M
            and sr_payload[4] == top_k
            and sr_payload[5] == E_local
        ):
            sorted_routes, tile_experts, total_tiles = sr_payload[0], sr_payload[1], sr_payload[2]
            skip_sort = True
        else:
            sorted_routes = torch.empty(max_tiles * bm, dtype=torch.int32, device=x.device)
            tile_experts = torch.empty(max_tiles, dtype=torch.int32, device=x.device)
            total_tiles = torch.empty(1, dtype=torch.int32, device=x.device)

    if skip_sort:
        ext.fp8_moe_forward(
            x,
            w13_q,
            s13_256,
            w2_q,
            s2_256,
            ids32,
            wt32,
            inter,
            out_f32,
            sorted_routes,
            tile_experts,
            total_tiles,
            out,
            mode,
            skip_reduce,
            inv_perm,
            True,
        )
    else:
        ext.fp8_moe_forward(
            x,
            w13_q,
            s13_256,
            w2_q,
            s2_256,
            ids32,
            wt32,
            inter,
            out_f32,
            sorted_routes,
            tile_experts,
            total_tiles,
            out,
            mode,
            skip_reduce,
            inv_perm,
        )
    if rs_active and _nv2 is not None:
        if skip_reduce:
            if inv_perm is not None:
                return _nv2.moe_unpermute_add_reduce_scatter_f16(
                    out_f32, None, inv_perm, rs_shared
                )
            return _nv2.moe_sum_add_reduce_scatter_f16(
                out_f32.view(M, top_k, H), rs_shared
            )
        return _nv2.moe_sum_add_reduce_scatter_f16(out.unsqueeze(1), rs_shared)
    if sd_reduce_active and sd_reduce_payload is not None:
        si_p, wd_p, x_p, wg_p, pg_p = sd_reduce_payload
        si_c = si_p if si_p.is_contiguous() else si_p.contiguous()
        wd_c = wd_p if wd_p.is_contiguous() else wd_p.contiguous()
        x_c = x_p if x_p.is_contiguous() else x_p.contiguous()
        wg_c = wg_p if wg_p.is_contiguous() else wg_p.contiguous()
        pg_c = (pg_p if pg_p.is_contiguous() else pg_p.contiguous()) if pg_p is not None else None
        ext.shared_down_gate_reduce_w2_f16(out, out_f32, si_c, wd_c, x_c, wg_c, pg_c)
        mark_shared_down_reduce_consumed()
    return out


def sm70_topk8_e256_softmax(
    gating_output: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> bool:
    if os.environ.get("SGLANG_SM70_FAST_TOPK8", "1") == "0":
        return False
    ext = load_fp8_moe_ext()
    if ext is None or not hasattr(ext, "topk8_e256_softmax"):
        return False
    logits = gating_output if gating_output.is_contiguous() else gating_output.contiguous()
    ext.topk8_e256_softmax(logits, topk_weights, topk_ids)
    return True


def sm70_topk8_e256_softmax_silu_mul(
    fused_out: torch.Tensor,
    shared_inter_dim: int,
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    ext = load_fp8_moe_ext()
    if ext is None or not hasattr(ext, "topk8_e256_softmax_silu_mul"):
        return None
    M = fused_out.shape[0]
    dev = fused_out.device
    topk_weights = torch.empty((M, 8), dtype=torch.float32, device=dev)
    topk_ids = torch.empty((M, 8), dtype=torch.int32, device=dev)
    shared_inter = torch.empty((M, shared_inter_dim), dtype=torch.float16, device=dev)
    fo = fused_out if fused_out.is_contiguous() else fused_out.contiguous()
    ext.topk8_e256_softmax_silu_mul(fo, topk_weights, topk_ids, shared_inter)
    return topk_weights, topk_ids, shared_inter


def sm70_topk8_e256_softmax_silu_mul_gate(
    fused_out: torch.Tensor,
    inter_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ext = load_fp8_moe_ext()
    if ext is None or not hasattr(ext, "topk8_e256_softmax_silu_mul_gate"):
        raise RuntimeError("topk8_e256_softmax_silu_mul_gate unavailable")
    M = fused_out.shape[0]
    topk_weights = torch.empty((M, 8), dtype=torch.float32, device=fused_out.device)
    topk_ids = torch.empty((M, 8), dtype=torch.int32, device=fused_out.device)
    shared_inter = torch.empty(
        (M, inter_size), dtype=torch.float16, device=fused_out.device
    )
    shared_gate = torch.empty((M, 1), dtype=torch.float16, device=fused_out.device)
    fo = fused_out if fused_out.is_contiguous() else fused_out.contiguous()
    ext.topk8_e256_softmax_silu_mul_gate(
        fo, topk_weights, topk_ids, shared_inter, shared_gate
    )
    return topk_weights, topk_ids, shared_inter, shared_gate


def sm70_topk8_e256_softmax_silu_mul_sort_v4(
    fused_out: torch.Tensor,
    inter_size: int,
) -> Optional[
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]
]:
    ext = load_fp8_moe_ext()
    if ext is None or not hasattr(ext, "topk8_e256_softmax_silu_mul_sort_v4"):
        return None
    M = fused_out.shape[0]
    dev = fused_out.device
    topk_weights = torch.empty((M, 8), dtype=torch.float32, device=dev)
    topk_ids = torch.empty((M, 8), dtype=torch.int32, device=dev)
    shared_inter = torch.empty((M, inter_size), dtype=torch.float16, device=dev)
    shared_gate = torch.empty((M, 1), dtype=torch.float16, device=dev)
    num_routes = M * 8
    max_tiles = min(num_routes, (num_routes + 7) // 8 + 256)
    sorted_routes = torch.empty(max_tiles * 8, dtype=torch.int32, device=dev)
    tile_experts = torch.empty(max_tiles, dtype=torch.int32, device=dev)
    total_tiles = torch.empty(1, dtype=torch.int32, device=dev)
    fo = fused_out if fused_out.is_contiguous() else fused_out.contiguous()
    ext.topk8_e256_softmax_silu_mul_sort_v4(
        fo,
        topk_weights,
        topk_ids,
        shared_inter,
        shared_gate,
        sorted_routes,
        tile_experts,
        total_tiles,
    )
    return (
        topk_weights,
        topk_ids,
        shared_inter,
        shared_gate,
        sorted_routes,
        tile_experts,
        total_tiles,
    )


def sm70_shared_gate_add_inplace(
    final_out: torch.Tensor,
    x: torch.Tensor,
    w_gate: torch.Tensor,
    shared_out: torch.Tensor,
) -> bool:
    ext = load_fp8_moe_ext()
    if ext is None or not hasattr(ext, "shared_gate_add_inplace"):
        return False
    if not (
        final_out.is_cuda
        and x.is_cuda
        and w_gate.is_cuda
        and shared_out.is_cuda
        and final_out.dtype == torch.float16
        and x.dtype == torch.float16
        and w_gate.dtype == torch.float16
        and shared_out.dtype == torch.float16
        and final_out.is_contiguous()
        and x.is_contiguous()
        and w_gate.is_contiguous()
        and shared_out.is_contiguous()
        and final_out.shape == x.shape == shared_out.shape
        and w_gate.numel() == final_out.shape[1]
        and final_out.shape[1] % 8 == 0
    ):
        return False
    ext.shared_gate_add_inplace(final_out, x, w_gate, shared_out)
    return True


def sm70_shared_down_gate_add_inplace(
    final_out: torch.Tensor,
    shared_inter: torch.Tensor,
    w_down: torch.Tensor,
    x: torch.Tensor,
    w_gate: torch.Tensor,
    pre_gate: Optional[torch.Tensor] = None,
) -> bool:
    ext = load_fp8_moe_ext()
    if ext is None or not hasattr(ext, "shared_down_gate_add_inplace"):
        return False
    if (
        not final_out.is_cuda
        or final_out.dtype != torch.float16
        or shared_inter.dtype != torch.float16
        or w_down.dtype != torch.float16
        or x.dtype != torch.float16
        or w_gate.dtype != torch.float16
        or final_out.ndim != 2
        or not (1 <= final_out.shape[0] <= 64)
        or (final_out.shape[1] % 32 != 0)
        or shared_inter.shape[1] not in (128, 160, 256, 320, 512)
        or not final_out.is_contiguous()
    ):
        return False
    si = shared_inter if shared_inter.is_contiguous() else shared_inter.contiguous()
    wd = w_down if w_down.is_contiguous() else w_down.contiguous()
    xc = x if x.is_contiguous() else x.contiguous()
    wg = w_gate if w_gate.is_contiguous() else w_gate.contiguous()
    if pre_gate is not None:
        pg = pre_gate if pre_gate.is_contiguous() else pre_gate.contiguous()
        ext.shared_down_gate_add_inplace(final_out, si, wd, xc, wg, pg)
    else:
        ext.shared_down_gate_add_inplace(final_out, si, wd, xc, wg)
    return True
