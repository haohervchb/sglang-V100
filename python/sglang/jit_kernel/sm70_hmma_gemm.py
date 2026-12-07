"""Software-pipelined Volta SM70 hmma.884 tall-skinny FP16 GEMM and HC mix kernels.

Covers M in [5, 64] (C2-C64 decode & MTP verification) where SM70 cuBLASLt falls
back to slow cutlass_70_wmma_16x16/32x32 + splitKreduce_kernel (28-265 GB/s).
Operates directly on raw row-major FP16 weights with zero repacking and
single-launch deterministic self-resetting split-K (100% CUDA-graph safe).
"""

from __future__ import annotations

import os
from typing import Optional

import torch

from sglang.jit_kernel.utils import cache_once, load_jit

# Pre-allocated per-device pool of split-K workspaces, assigned one slot per
# unique CUDA stream handle. Pre-allocating outside CUDA graph capture avoids
# ever creating persistent workspace tensors inside a graph's private memory
# pool while still guaranteeing concurrent streams (e.g. QSA alt_stream vs main
# / capture stream) never share partials or counters.
_NUM_STREAM_SLOTS = 12
_PARTIALS_FLOATS = 1024 * 1024  # 4 MB per slot (max needed is 655,360 floats)
_COUNTERS_INTS = 4096
_WORKSPACE_POOL: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
_STREAM_SLOTS: dict[tuple[int, int], int] = {}
_NEXT_SLOT: dict[int, int] = {}
_SM70_DEV_CACHE: dict[int, bool] = {}


def _ensure_pool(device: torch.device) -> list[tuple[torch.Tensor, torch.Tensor]]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    pool = _WORKSPACE_POOL.get(idx)
    if pool is None:
        pool = [
            (
                torch.empty(_PARTIALS_FLOATS, dtype=torch.float32, device=device),
                torch.zeros(_COUNTERS_INTS, dtype=torch.int32, device=device),
            )
            for _ in range(_NUM_STREAM_SLOTS)
        ]
        _WORKSPACE_POOL[idx] = pool
        _NEXT_SLOT[idx] = 0
    return pool


def _get_workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    pool = _ensure_pool(device)
    stream_id = torch.cuda.current_stream(device).cuda_stream
    key = (idx, stream_id)
    slot = _STREAM_SLOTS.get(key)
    if slot is None:
        slot = _NEXT_SLOT[idx] % _NUM_STREAM_SLOTS
        _NEXT_SLOT[idx] += 1
        _STREAM_SLOTS[key] = slot
    return pool[slot]


_ENABLED_HMMA: Optional[bool] = None


def enabled() -> bool:
    global _ENABLED_HMMA
    if _ENABLED_HMMA is None:
        _ENABLED_HMMA = os.environ.get("SGLANG_SM70_HMMA_GEMM", "1") == "1"
    return _ENABLED_HMMA


def _is_sm70(device: torch.device) -> bool:
    dev_idx = device.index if device.index is not None else 0
    val = _SM70_DEV_CACHE.get(dev_idx)
    if val is None:
        val = torch.cuda.get_device_capability(device) == (7, 0)
        _SM70_DEV_CACHE[dev_idx] = val
    return val


# (N, K) -> config (mb_16, mb_32, wn, wk, kt, sk) for M<=16 vs M>16.
# Measured directly on Tesla V100-SXM2-32GB (1.2x - 4.76x faster than cuBLAS).
_GEMM_CONFIGS: dict[tuple[int, int], tuple[tuple[int, int, int, int, int], tuple[int, int, int, int, int], tuple[int, int, int, int, int]]] = {
    # (N, K): (cfg_M<=16, cfg_17..32, cfg_33..64) where cfg = (MB, WN, WK, KT, SK)
    (320, 10240):  ((2, 1, 4, 64, 16), (2, 1, 4, 64, 16), (4, 1, 4, 64, 16)),  # HC_down (2.0-2.6x)
    (10240, 320):  ((2, 2, 2, 64,  1), (4, 2, 2, 64,  1), (4, 2, 2, 64,  1)),  # HC_up   (1.7-2.9x)
    (4120, 2560):  ((2, 2, 2, 64,  4), (4, 1, 4, 64,  4), (4, 2, 2, 64,  1)),  # GDN_qkvzba (1.2-1.3x + ba fused!)
    (4096, 2560):  ((2, 2, 2, 64,  4), (4, 1, 4, 64,  4), (4, 2, 2, 64,  1)),  # GDN_qkvz
    (2560, 1536):  ((2, 1, 4, 64,  4), (2, 2, 2, 64,  4), (4, 2, 2, 64,  4)),  # GDN/QSA out_proj (1.4-2.7x)
    (3584, 2560):  ((2, 2, 2, 64,  4), (4, 2, 2, 64,  4), (4, 2, 2, 64,  1)),  # QSA qkv_proj (1.1-1.25x)
    (640,  2560):  ((2, 1, 4, 64,  8), (2, 1, 4, 64,  8), (4, 1, 4, 64,  4)),  # QSA idx_qk (2.5-3.9x)
    (512,  2560):  ((2, 1, 4, 64,  8), (2, 1, 4, 64,  8), (4, 1, 4, 64,  4)),  # MoE router (2.5-3.9x)
    (320,  2560):  ((2, 1, 4, 64,  8), (2, 1, 4, 64,  8), (2, 1, 4, 64,  4)),  # Shared gate_up (3.6-4.7x)
    (328,  2560):  ((2, 1, 4, 64,  8), (2, 1, 4, 64,  8), (4, 1, 4, 64,  4)),  # Branch-HC down+gate
    (2560,  160):  ((2, 1, 2, 32,  1), (4, 1, 2, 32,  1), (2, 1, 2, 32,  1)),  # Shared down (4.6-4.8x)
    (2560, 2560):  ((2, 1, 4, 64,  4), (2, 2, 2, 64,  4), (4, 2, 2, 64,  4)),  # MTP fc / dense 2560
    # EP4 / TP2 shapes (2x wider!)
    (2560,  640):  ((2, 1, 4, 64,  2), (2, 2, 2, 64,  2), (4, 2, 2, 64,  2)),
    (1280, 2560):  ((2, 1, 4, 64,  4), (2, 2, 2, 64,  4), (4, 2, 2, 64,  4)),
    (8192, 2560):  ((2, 2, 2, 64,  2), (4, 2, 2, 64,  1), (4, 2, 2, 64,  1)),  # GDN_qkvz TP2
    (7168, 2560):  ((2, 2, 2, 64,  2), (4, 2, 2, 64,  1), (4, 2, 2, 64,  1)),  # QSA_qkv TP2
    (2560, 3072):  ((2, 1, 4, 64,  4), (2, 2, 2, 64,  4), (4, 2, 2, 64,  2)),  # GDN/QSA out TP2
    (2560,  320):  ((2, 2, 2, 64,  1), (4, 2, 2, 64,  1), (4, 2, 2, 64,  1)),  # Shared down TP2
    # Qwen4-35B-A3B (H=2048, HC_lowrank=256, I=512, E=256) TP4 & TP2 shapes
    (256,  8192):  ((2, 1, 4, 64, 16), (2, 1, 4, 64, 16), (4, 1, 4, 64, 16)),  # HC_down
    (8192,  256):  ((2, 2, 2, 64,  1), (4, 2, 2, 64,  1), (4, 2, 2, 64,  1)),  # HC_up
    (2048,  256):  ((2, 1, 4, 64,  1), (2, 1, 4, 64,  1), (4, 1, 4, 64,  1)),  # Branch-HC up TP4
    (3088, 2048):  ((2, 2, 2, 64,  4), (4, 1, 4, 64,  2), (4, 1, 4, 64,  2)),  # GDN_qkvzba TP4
    (3072, 2048):  ((2, 2, 2, 64,  4), (4, 1, 4, 64,  4), (4, 1, 4, 64,  2)),  # GDN_qkvz / DFlash gate_up TP4
    (2048, 1024):  ((2, 1, 4, 64,  4), (4, 1, 4, 64,  2), (4, 1, 4, 64,  1)),  # GDN/QSA out_proj TP4
    (2560, 2048):  ((2, 1, 4, 64,  4), (4, 1, 4, 64,  2), (4, 1, 4, 64,  2)),  # QSA qkv_proj TP4
    (640,  2048):  ((2, 1, 4, 64,  8), (2, 1, 4, 64,  8), (4, 1, 4, 64,  4)),  # QSA idx_qk
    (256,  2048):  ((2, 1, 4, 64,  8), (2, 1, 4, 64,  8), (2, 1, 4, 64,  8)),  # MoE router / Branch-HC down
    (264,  2048):  ((2, 1, 4, 64,  8), (2, 1, 4, 64,  8), (2, 1, 4, 64,  8)),  # Branch-HC down+gate
    (2048, 2048):  ((2, 1, 4, 64,  4), (2, 2, 2, 64,  4), (4, 1, 4, 64,  2)),  # MTP fc / dense 2048
    (6144, 2048):  ((2, 2, 2, 64,  2), (4, 2, 2, 64,  1), (4, 2, 2, 64,  1)),  # GDN_qkvz TP2
    (5120, 2048):  ((2, 2, 2, 64,  2), (4, 2, 2, 64,  1), (4, 2, 2, 64,  1)),  # QSA_qkv TP2
    (1024, 2048):  ((2, 1, 4, 64,  4), (2, 2, 2, 64,  4), (4, 2, 2, 64,  4)),  # Shared gate_up EP4
    (2048,  512):  ((2, 1, 4, 64,  2), (2, 2, 2, 64,  2), (4, 2, 2, 64,  2)),  # Shared down EP4
    # Fused MoE Router+Shared gate_up, PLE key_proj, and DFlash2 draft shapes (benchmarked on V100)
    (512,  2048):  ((2, 1, 4, 64,  8), (2, 1, 4, 64,  8), (4, 1, 4, 64,  4)),  # Fused router+shared
    (520,  2048):  ((2, 1, 4, 64,  8), (2, 1, 4, 64,  4), (4, 1, 4, 64,  4)),  # Fused router+shared+gate (520)
    (768,  2048):  ((2, 1, 4, 64,  8), (2, 1, 4, 64,  8), (4, 1, 4, 64,  4)),  # DFlash qkv_proj (zero splitKreduce)
    (1280, 2048):  ((2, 1, 4, 64,  4), (4, 1, 4, 64,  4), (4, 1, 4, 64,  4)),  # DFlash stacked KV proj
    (2048, 1536):  ((2, 1, 4, 64,  4), (2, 2, 2, 64,  4), (4, 1, 4, 64,  2)),  # DFlash down_proj (2.80x-2.93x)
    (2048, 2560):  ((2, 1, 4, 64,  4), (2, 2, 2, 64,  4), (4, 2, 2, 64,  2)),  # DFlash fc K-shard TP4 (1.3-1.7x)
    (2048,10240):  ((2, 1, 4, 64,  8), None,               None),               # DFlash fc (cuBLAS wins M>16)
    (8192, 2048):  ((2, 2, 2, 64,  1), (4, 2, 2, 64,  1), (4, 2, 2, 64,  1)),  # PLE key_proj (2.12x-3.08x)
}

# L2-cold CUDA-graphed configs for M in [65, 128] (e.g. BS=16 with DFlash block=8)
# where SM70 cuBLASLt still falls back to slow cutlass_70_wmma_s161616.
_GEMM_CONFIGS_M128: dict[tuple[int, int], tuple[int, int, int, int, int]] = {
    (2048,  256): (4, 2, 2, 64, 1),  # Branch-HC up TP4
    (2048, 1024): (4, 2, 2, 64, 1),  # GDN/QSA out_proj TP4 (1.37x)
    (2048, 1536): (4, 1, 4, 64, 1),  # DFlash down_proj (1.21x)
    (2560, 2048): (4, 2, 2, 64, 1),  # QSA qkv_proj TP4
    (3088, 2048): (4, 2, 2, 64, 1),  # GDN qkvzba TP4 (1.12x + fused split)
    (640,  2048): (4, 1, 4, 64, 4),  # QSA idx_qk
}


_GEMM_CONFIGS_M8: dict[tuple[int, int], tuple[int, int, int, int, int]] = {
    (3088, 2048): (1, 1, 4, 64, 4),  # GDN_qkvzba TP4 (-2.82 us/L at M=8)
    (2048, 1024): (1, 1, 4, 64, 4),  # GDN/QSA out_proj TP4 (-1.02 us/L at M=8)
    (2560, 2048): (1, 1, 4, 64, 4),  # QSA qkv_proj TP4 (-1.28 us/L at M=8)
    (3072, 2048): (1, 1, 4, 64, 4),  # GDN_qkvz / DFlash gate_up (-1.79 us/L at M=8)
    (768,  2048): (1, 1, 4, 64, 4),  # DFlash qkv_proj
    (1280, 2048): (1, 1, 4, 64, 4),  # DFlash stacked KV proj
    (2048, 2048): (1, 1, 4, 64, 4),  # DFlash o_proj / dense 2048
    (2048, 1536): (1, 1, 4, 64, 4),  # DFlash down_proj
    (2048, 2560): (1, 1, 4, 64, 4),  # DFlash fc K-shard TP4
}


def _select_cfg(m: int, n: int, k: int) -> Optional[tuple[int, int, int, int, int]]:
    if m > 64:
        if m <= 128:
            return _GEMM_CONFIGS_M128.get((n, k))
        return None
    if k == 2048 and n >= 32768 and (n & 31) == 0:
        # Lossless FP16 lm_head TP4 shard (e.g. 62080x2048): MB=8 (M_TILE=64) reads
        # the 254 MB weight matrix once at M=33..64 (423-430us vs 671-677us cuBLAS!).
        if m <= 16:
            return (2, 2, 2, 64, 1)
        if m > 32:
            return (8, 2, 2, 64, 1)
        return None
    if m <= 8:
        m8_cfg = _GEMM_CONFIGS_M8.get((n, k))
        if m8_cfg is not None:
            return m8_cfg
    entry = _GEMM_CONFIGS.get((n, k))
    if entry is None:
        return None
    if m <= 16:
        return entry[0]
    if m <= 32:
        return entry[1]
    return entry[2]


def supported(x: torch.Tensor, weight: torch.Tensor, bias=None) -> bool:
    if not enabled() or bias is not None:
        return False
    if not (
        x.is_cuda
        and x.dtype == torch.float16
        and weight.dtype == torch.float16
        and x.ndim == 2
        and weight.ndim == 2
        and 5 <= x.shape[0] <= 128
        and x.shape[1] == weight.shape[1]
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
        and x.device == weight.device
    ):
        return False
    if _select_cfg(x.shape[0], weight.shape[0], weight.shape[1]) is None:
        return False
    dev_idx = x.device.index if x.device.index is not None else 0
    is_sm70 = _SM70_DEV_CACHE.get(dev_idx)
    if is_sm70 is None:
        is_sm70 = torch.cuda.get_device_capability(x.device) == (7, 0)
        _SM70_DEV_CACHE[dev_idx] = is_sm70
    return is_sm70


@cache_once
def _gemm_module(mb: int, wn: int, wk: int, kt: int, sk: int, epi: int):
    return load_jit(
        "sm70_hmma_gemm",
        mb, wn, wk, kt, sk, epi,
        cuda_files=["elementwise/sm70_hmma_gemm.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"sglang::sm70_hmma_gemm::run_gemm<{mb},{wn},{wk},{kt},{sk},{epi}>",
            )
        ],
    )


@cache_once
def _hc_up_module(mb: int):
    return load_jit(
        "sm70_hmma_hc_up",
        mb,
        cuda_files=["elementwise/sm70_hmma_gemm.cuh"],
        cuda_wrappers=[
            ("run", f"sglang::sm70_hmma_gemm::run_hc_up_reduce<{mb}>")
        ],
    )


def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    n = weight.shape[0]
    cfg = _select_cfg(m, n, k)
    assert cfg is not None
    mb, wn, wk, kt, sk = cfg
    out = torch.empty((m, n), dtype=torch.float16, device=x.device)
    partials, counters = _get_workspace(x.device)
    _gemm_module(mb, wn, wk, kt, sk, 0).run(x, weight, out, partials, counters)
    return out


def hc_mix_supported(
    x_norm: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> bool:
    lowrank = w_down.shape[0] if w_down.ndim == 2 else -1
    return (
        enabled()
        and hc_count == 4
        and (hidden_size, lowrank) in ((2560, 320), (2048, 256))
        and x_norm.is_cuda
        and x_norm.dtype == torch.float16
        and w_down.dtype == torch.float16
        and w_up.dtype == torch.float16
        and x_norm.ndim == 2
        and 5 <= x_norm.shape[0] <= 64
        and x_norm.shape[1] == 4 * hidden_size
        and tuple(w_down.shape) == (lowrank, 4 * hidden_size)
        and tuple(w_up.shape) == (4 * hidden_size, lowrank)
        and x_norm.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
        and x_norm.data_ptr() % 16 == 0
        and w_down.data_ptr() % 16 == 0
        and w_up.data_ptr() % 16 == 0
        and _is_sm70(x_norm.device)
    )


def hc_mix(
    x_norm: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
) -> torch.Tensor:
    """Fused HC mix for M in [5, 64]: (HC_down + /4 + SiLU) -> (HC_up + sigmoid*x_norm + mean)."""
    m, hc_h = x_norm.shape
    lowrank = w_down.shape[0]
    hidden_size = hc_h // 4
    cfg = _select_cfg(m, lowrank, hc_h)
    assert cfg is not None
    mb, wn, wk, kt, sk = cfg
    down_act = torch.empty((m, lowrank), dtype=torch.float16, device=x_norm.device)
    partials, counters = _get_workspace(x_norm.device)
    _gemm_module(mb, wn, wk, kt, sk, 1).run(
        x_norm, w_down, down_act, partials, counters
    )
    out = torch.empty((m, hidden_size), dtype=torch.float16, device=x_norm.device)
    up_mb = 2 if m <= 32 else 4
    _hc_up_module(up_mb).run(down_act, x_norm, w_up, out)
    return out


_GDN_LAYOUTS = {
    (4120, 2560): (2560, 2560, 1536, 12),
    (3088, 2048): (2048, 2048, 1024, 8),
}


@cache_once
def _gdn_qkvzba_module(
    mb: int, wn: int, wk: int, kt: int, sk: int,
    k_dim: int = 2560, n_qkv: int = 2560, n_z: int = 1536, n_ba: int = 12,
):
    return load_jit(
        "sm70_hmma_gdn_qkvzba",
        mb, wn, wk, kt, sk, k_dim, n_qkv, n_z, n_ba,
        cuda_files=["elementwise/sm70_hmma_gemm.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"sglang::sm70_hmma_gemm::run_gdn_qkvzba<{mb},{wn},{wk},{kt},{sk},{k_dim},{n_qkv},{n_z},{n_ba}>",
            )
        ],
    )


@cache_once
def _split_gdn_qkvzba_module(n_qkv: int = 2560, n_z: int = 1536, n_ba: int = 12):
    return load_jit(
        "sm70_hmma_split_gdn_qkvzba",
        n_qkv, n_z, n_ba,
        cuda_files=["elementwise/sm70_hmma_gemm.cuh"],
        cuda_wrappers=[
            ("run", f"sglang::sm70_hmma_gemm::run_split_gdn_qkvzba<{n_qkv},{n_z},{n_ba}>"),
        ],
    )


def gdn_qkvzba_supported(x: torch.Tensor, merged_w: torch.Tensor) -> bool:
    layout = _GDN_LAYOUTS.get(tuple(merged_w.shape)) if merged_w.ndim == 2 else None
    return (
        enabled()
        and layout is not None
        and x.is_cuda
        and x.dtype == torch.float16
        and merged_w.dtype == torch.float16
        and x.ndim == 2
        and 5 <= x.shape[0] <= 128
        and x.shape[1] == layout[0]
        and _select_cfg(x.shape[0], merged_w.shape[0], merged_w.shape[1]) is not None
        and x.is_contiguous()
        and merged_w.is_contiguous()
        and x.data_ptr() % 16 == 0
        and merged_w.data_ptr() % 16 == 0
        and x.device == merged_w.device
        and _is_sm70(x.device)
    )


def gdn_qkvzba(x: torch.Tensor, merged_w: torch.Tensor):
    """Fused GDN projection + direct split to (qkv, z, b, a) for M in [5, 64]."""
    m = x.shape[0]
    n_tot, k_dim = merged_w.shape
    _, n_qkv, n_z, n_ba = _GDN_LAYOUTS[(n_tot, k_dim)]
    cfg = _select_cfg(m, n_tot, k_dim)
    assert cfg is not None
    mb, wn, wk, kt, sk = cfg
    qkv = torch.empty((m, n_qkv), dtype=torch.float16, device=x.device)
    z = torch.empty((m, n_z), dtype=torch.float16, device=x.device)
    b = torch.empty((m, n_ba), dtype=torch.float16, device=x.device)
    a = torch.empty((m, n_ba), dtype=torch.float16, device=x.device)
    partials, counters = _get_workspace(x.device)
    _gdn_qkvzba_module(mb, wn, wk, kt, sk, k_dim, n_qkv, n_z, n_ba).run(
        x, merged_w, qkv, z, b, a, partials, counters
    )
    return qkv, z.view(m, n_ba, 128), b, a


def split_gdn_qkvzba(merged_out: torch.Tensor):
    """Single-launch vectorized split of [M, N_tot] -> (qkv, z, b, a) for M > 64."""
    m, n_tot = merged_out.shape
    if n_tot == 4120:
        n_qkv, n_z, n_ba = 2560, 1536, 12
    elif n_tot == 3088:
        n_qkv, n_z, n_ba = 2048, 1024, 8
    else:
        raise ValueError(f"Unsupported GDN merged width: {n_tot}")
    qkv = torch.empty((m, n_qkv), dtype=torch.float16, device=merged_out.device)
    z = torch.empty((m, n_z), dtype=torch.float16, device=merged_out.device)
    b = torch.empty((m, n_ba), dtype=torch.float16, device=merged_out.device)
    a = torch.empty((m, n_ba), dtype=torch.float16, device=merged_out.device)
    _split_gdn_qkvzba_module(n_qkv, n_z, n_ba).run(merged_out, qkv, z, b, a)
    return qkv, z.view(m, n_ba, 128), b, a
