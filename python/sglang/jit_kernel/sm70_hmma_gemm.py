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


def enabled() -> bool:
    return os.environ.get("SGLANG_SM70_HMMA_GEMM", "1") == "1"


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
}


def _select_cfg(m: int, n: int, k: int) -> Optional[tuple[int, int, int, int, int]]:
    entry = _GEMM_CONFIGS.get((n, k))
    if entry is None:
        return None
    if m <= 16:
        return entry[0]
    if m <= 32:
        return entry[1]
    if m <= 64:
        return entry[2]
    return None


def supported(x: torch.Tensor, weight: torch.Tensor, bias=None) -> bool:
    if not enabled() or bias is not None:
        return False
    if not (
        x.is_cuda
        and x.dtype == torch.float16
        and weight.dtype == torch.float16
        and x.ndim == 2
        and weight.ndim == 2
        and 5 <= x.shape[0] <= 64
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
    return torch.cuda.get_device_capability(x.device) == (7, 0)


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
    return (
        enabled()
        and hc_count == 4
        and hidden_size == 2560
        and x_norm.is_cuda
        and x_norm.dtype == torch.float16
        and w_down.dtype == torch.float16
        and w_up.dtype == torch.float16
        and x_norm.ndim == 2
        and 5 <= x_norm.shape[0] <= 64
        and x_norm.shape[1] == 10240
        and tuple(w_down.shape) == (320, 10240)
        and tuple(w_up.shape) == (10240, 320)
        and x_norm.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
        and x_norm.data_ptr() % 16 == 0
        and w_down.data_ptr() % 16 == 0
        and w_up.data_ptr() % 16 == 0
        and torch.cuda.get_device_capability(x_norm.device) == (7, 0)
    )


def hc_mix(
    x_norm: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
) -> torch.Tensor:
    """Fused HC mix for M in [5, 64]: (HC_down + /4 + SiLU) -> (HC_up + sigmoid*x_norm + mean)."""
    m = x_norm.shape[0]
    cfg = _select_cfg(m, 320, 10240)
    assert cfg is not None
    mb, wn, wk, kt, sk = cfg
    down_act = torch.empty((m, 320), dtype=torch.float16, device=x_norm.device)
    partials, counters = _get_workspace(x_norm.device)
    _gemm_module(mb, wn, wk, kt, sk, 1).run(
        x_norm, w_down, down_act, partials, counters
    )
    out = torch.empty((m, 2560), dtype=torch.float16, device=x_norm.device)
    up_mb = 2 if m <= 32 else 4
    _hc_up_module(up_mb).run(down_act, x_norm, w_up, out)
    return out


@cache_once
def _gdn_qkvzba_module(mb: int, wn: int, wk: int, kt: int, sk: int):
    return load_jit(
        "sm70_hmma_gdn_qkvzba",
        mb, wn, wk, kt, sk,
        cuda_files=["elementwise/sm70_hmma_gemm.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"sglang::sm70_hmma_gemm::run_gdn_qkvzba<{mb},{wn},{wk},{kt},{sk}>",
            )
        ],
    )


@cache_once
def _split_gdn_qkvzba_module():
    return load_jit(
        "sm70_hmma_split_gdn_qkvzba",
        cuda_files=["elementwise/sm70_hmma_gemm.cuh"],
        cuda_wrappers=[
            ("run", "sglang::sm70_hmma_gemm::run_split_gdn_qkvzba"),
        ],
    )


def gdn_qkvzba_supported(x: torch.Tensor, merged_w: torch.Tensor) -> bool:
    return (
        enabled()
        and x.is_cuda
        and x.dtype == torch.float16
        and merged_w.dtype == torch.float16
        and x.ndim == 2
        and 5 <= x.shape[0] <= 64
        and x.shape[1] == 2560
        and tuple(merged_w.shape) == (4120, 2560)
        and x.is_contiguous()
        and merged_w.is_contiguous()
        and x.data_ptr() % 16 == 0
        and merged_w.data_ptr() % 16 == 0
        and x.device == merged_w.device
        and torch.cuda.get_device_capability(x.device) == (7, 0)
    )


def gdn_qkvzba(x: torch.Tensor, merged_w: torch.Tensor):
    """Fused GDN projection + direct split to (qkv, z, b, a) for M in [5, 64]."""
    m = x.shape[0]
    cfg = _select_cfg(m, 4120, 2560)
    assert cfg is not None
    mb, wn, wk, kt, sk = cfg
    qkv = torch.empty((m, 2560), dtype=torch.float16, device=x.device)
    z = torch.empty((m, 1536), dtype=torch.float16, device=x.device)
    b = torch.empty((m, 12), dtype=torch.float16, device=x.device)
    a = torch.empty((m, 12), dtype=torch.float16, device=x.device)
    partials, counters = _get_workspace(x.device)
    _gdn_qkvzba_module(mb, wn, wk, kt, sk).run(
        x, merged_w, qkv, z, b, a, partials, counters
    )
    return qkv, z.view(m, 12, 128), b, a


def split_gdn_qkvzba(merged_out: torch.Tensor):
    """Single-launch vectorized split of [M, 4120] -> (qkv, z, b, a) for M > 64."""
    m = merged_out.shape[0]
    qkv = torch.empty((m, 2560), dtype=torch.float16, device=merged_out.device)
    z = torch.empty((m, 1536), dtype=torch.float16, device=merged_out.device)
    b = torch.empty((m, 12), dtype=torch.float16, device=merged_out.device)
    a = torch.empty((m, 12), dtype=torch.float16, device=merged_out.device)
    _split_gdn_qkvzba_module().run(merged_out, qkv, z, b, a)
    return qkv, z.view(m, 12, 128), b, a
