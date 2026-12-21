"""Native Volta (SM70) online W8A16 dense linear & HyperConnection kernels.

Opt-in via SGLANG_SM70_W8A16_DENSE=1. Quantizes qualifying FP16 dense weights
on GPU right after model loading (zero offline checkpoint) into symmetric
per-row INT8 stored as uint8 (q + 128) + FP16 row scales, cutting dense weight
HBM traffic and VRAM by 2x across GDN, QSA, Shared Expert, and HyperConnection.
"""

from __future__ import annotations

import fcntl
import logging
import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load

logger = logging.getLogger(__name__)

_EXT = None
_EXT_FAILED = False

_NUM_STREAM_SLOTS = 6
_PARTIALS_FLOATS = 1536 * 1024  # 6 MB per slot (covers up to N=8192, M=64, SK=2)
_COUNTERS_INTS = 4096
_Y_F32_FLOATS = 32 * 8192  # 1 MB per slot (dedicated self-zeroing L2-FP32 accum for 2N HMMA)
_WORKSPACE_POOL: dict[int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
_STREAM_SLOTS: dict[tuple[int, int], int] = {}
_NEXT_SLOT: dict[int, int] = {}

_ALLOW_SUFFIXES = (
    ".in_proj_qkvz",
    ".out_proj",
    ".qkv_proj",
    ".o_proj",
    ".shared_expert.gate_up_proj",
    ".shared_expert.down_proj",
    # Mistral 5 / NemoChonk dense projections
    ".wqkv_gate",
    ".shared_experts.w1",
    ".shared_experts.w2",
    ".mlp.w1",
    ".mlp.w2",
    ".routed_expert_down_proj",
    ".routed_expert_up_proj",
    ".eagle_linear",
)
_DENY_SUBSTRINGS = (
    "visual",
    "vision",
    ".ple.",
    "indexer",
    "lm_head",
    "embed",
    "conv1d",
)


def w8a16_dense_enabled() -> bool:
    if os.environ.get("SGLANG_SM70_W8A16_DENSE", "0") != "1":
        return False
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(torch.cuda.current_device()) == (7, 0)


def should_quantize_linear(layer: torch.nn.Module) -> bool:
    if not w8a16_dense_enabled():
        return False
    weight = getattr(layer, "weight", None)
    if (
        weight is None
        or not isinstance(weight, torch.Tensor)
        or not weight.is_cuda
        or weight.dtype != torch.float16
        or weight.ndim != 2
    ):
        return False
    prefix = getattr(layer, "prefix", "") or ""
    if any(bad in prefix for bad in _DENY_SUBSTRINGS):
        return False
    if not any(prefix.endswith(suf) for suf in _ALLOW_SUFFIXES):
        return False
    n, k = int(weight.shape[0]), int(weight.shape[1])
    return n >= 160 and k >= 160 and (k % 32 == 0) and (n % 8 == 0)


def quantize_w8a16_weight(w_f16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 stored as uint8 (q + 128) with FP16 row scales."""
    w_f32 = w_f16.float()
    amax = w_f32.abs().amax(dim=1).clamp(min=1e-6)
    scales = (amax / 127.0).to(torch.float16).contiguous()
    q = torch.clamp(torch.round(w_f32 / scales.float().unsqueeze(1)), -127, 127)
    w_u8 = (q.to(torch.int32) + 128).to(torch.uint8).contiguous()
    return w_u8, scales


def should_pack_w8a16(w_u8: torch.Tensor) -> bool:
    if os.environ.get("SGLANG_SM70_W8A16_PACKED", "1") != "1":
        return False
    if not w_u8.is_cuda or w_u8.ndim != 2 or w_u8.dtype != torch.uint8:
        return False
    n, k = int(w_u8.shape[0]), int(w_u8.shape[1])
    return (n % 32 == 0) and (k % 64 == 0) and (n <= 16384)


def pack_w8a16_weight(w_u8: torch.Tensor) -> torch.Tensor:
    ext = _load_ext()
    if ext is None or not hasattr(ext, "pack_w8_mma"):
        return w_u8
    return ext.pack_w8_mma(w_u8)


def _load_ext():
    global _EXT, _EXT_FAILED
    if _EXT is not None:
        return _EXT
    if _EXT_FAILED:
        return None
    src = Path(__file__).resolve().parent / "csrc" / "sm70_w8a16_dense.cu"
    env_dir = os.environ.get("SGLANG_SM70_W8A16_BUILD_DIR")
    if env_dir:
        build_dir = Path(env_dir)
    elif Path("/opt/sglang-v100-prebuilt/w8a16").is_dir():
        build_dir = Path("/opt/sglang-v100-prebuilt/w8a16")
    else:
        import tempfile
        home_cache = Path(os.path.expanduser("~/.cache/sglang-v100/sm70_w8a16_dense"))
        try:
            home_cache.mkdir(parents=True, exist_ok=True)
            build_dir = home_cache if os.access(home_cache, os.W_OK) else Path(tempfile.gettempdir()) / "sglang-v100-cache" / "sm70_w8a16_dense"
        except OSError:
            build_dir = Path(tempfile.gettempdir()) / "sglang-v100-cache" / "sm70_w8a16_dense"
    so_path = build_dir / "sm70_w8a16_dense_ops.so"
    if so_path.is_file() and (not src.is_file() or so_path.stat().st_mtime >= src.stat().st_mtime):
        import importlib.util
        spec = importlib.util.spec_from_file_location("sm70_w8a16_dense_ops", str(so_path))
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _EXT = mod
            return _EXT
    build_dir.mkdir(parents=True, exist_ok=True)
    lock_path = build_dir / ".build.lock"
    try:
        with open(lock_path, "w") as lock_f:
            fcntl.flock(lock_f, fcntl.LOCK_EX)
            _EXT = load(
                name="sm70_w8a16_dense_ops",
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
        logger.warning("Failed to build SM70 W8A16 dense extension: %s", exc)
        _EXT_FAILED = True
        return None
    return _EXT


def _ensure_pool(device: torch.device) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    pool = _WORKSPACE_POOL.get(idx)
    if pool is None:
        pool = [
            (
                torch.empty(_PARTIALS_FLOATS, dtype=torch.float32, device=device),
                torch.zeros(_COUNTERS_INTS, dtype=torch.int32, device=device),
                torch.zeros(_Y_F32_FLOATS, dtype=torch.float32, device=device),
            )
            for _ in range(_NUM_STREAM_SLOTS)
        ]
        _WORKSPACE_POOL[idx] = pool
        _NEXT_SLOT[idx] = 0
    return pool


def _get_workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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


def preinit_w8a16_runtime(device: torch.device) -> None:
    """Eagerly compile extension and pre-allocate split-K workspaces outside graphs."""
    _load_ext()
    _ensure_pool(device)


def w8a16_linear(
    x: torch.Tensor,
    w_u8: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    packed: bool = False,
    clamp_scale: float = 0.0,
) -> torch.Tensor:
    ext = _load_ext()
    if ext is None:
        raise RuntimeError("SM70 W8A16 extension unavailable")
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
    m = x_2d.shape[0]
    n = w_u8.shape[0]
    if m == 0:
        out = torch.empty((0, n), dtype=x.dtype, device=x.device)
        return out.view(*orig_shape[:-1], n)
    if bias is not None and not bias.is_contiguous():
        bias = bias.contiguous()
    if packed:
        if m <= 64 and x_2d.data_ptr() % 16 == 0 and w_u8.data_ptr() % 16 == 0:
            partials, counters, y_f32 = _get_workspace(x_2d.device)
            out = ext.w8a16_hmma_packed(x_2d, w_u8, scales, bias, partials, counters, y_f32, float(clamp_scale))
        else:
            w_f16 = ext.dequant_packed_u8(w_u8, scales)
            out = F.linear(x_2d, w_f16, bias)
        return out.view(*orig_shape[:-1], n)
    if m <= 4 or (m == 5 and n >= 8192):
        out = ext.w8a16_gemv(x_2d, w_u8, scales, bias)
    elif m <= 64 and x_2d.data_ptr() % 16 == 0 and w_u8.data_ptr() % 16 == 0:
        partials, counters, _ = _get_workspace(x_2d.device)
        out = ext.w8a16_hmma(x_2d, w_u8, scales, bias, partials, counters, 0, 1.0)
    else:
        w_f16 = ext.dequant_u8(w_u8, scales)
        out = F.linear(x_2d, w_f16, bias)
    return out.view(*orig_shape[:-1], n)


def w8a16_hc_mix(
    x_norm: torch.Tensor,
    w_down_u8: torch.Tensor,
    s_down: torch.Tensor,
    w_up_u8: torch.Tensor,
    s_up: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:
    ext = _load_ext()
    if ext is None:
        raise RuntimeError("SM70 W8A16 extension unavailable")
    x_2d = x_norm.contiguous()
    m = x_2d.shape[0]
    if m == 0:
        return torch.empty((0, hidden_size), dtype=x_norm.dtype, device=x_norm.device)
    if m <= 4 and w_down_u8.shape[0] <= 512:
        return ext.w8a16_hc_mix_small(
            x_2d, w_down_u8, s_down, w_up_u8, s_up, hc_count, hidden_size
        )
    if m <= 64 and x_2d.data_ptr() % 16 == 0:
        partials, counters, _ = _get_workspace(x_2d.device)
        down = ext.w8a16_hmma(
            x_2d,
            w_down_u8,
            s_down,
            None,
            partials,
            counters,
            1,
            1.0 / float(hc_count),
        )
        up = ext.w8a16_hmma(
            down, w_up_u8, s_up, None, partials, counters, 0, 1.0
        )
        return ext.hc_sigmoid_mul_mean(up, x_2d, hc_count, hidden_size)
    wd = ext.dequant_u8(w_down_u8, s_down)
    wu = ext.dequant_u8(w_up_u8, s_up)
    down = F.silu(F.linear(x_2d, wd) / float(hc_count))
    up = F.linear(down, wu)
    return ext.hc_sigmoid_mul_mean(up, x_2d, hc_count, hidden_size)
