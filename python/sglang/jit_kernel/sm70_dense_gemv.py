"""Native FP16 projections for the measured Qwen3.8 TP4 shapes."""

import os

import torch

from sglang.jit_kernel.utils import cache_once, load_jit

# (output features, input features) -> (threads, lanes per row, vector width).
_CONFIGS = {
    (16384, 2560): (64, 32, 8),  # TP4 shard of the 65,536-token MTP hot head
    (4096, 2560): (64, 16, 8),
    (3584, 2560): (64, 32, 8),
    (2560, 1536): (128, 32, 8),
    (320, 2560): (256, 32, 8),
    (2560, 160): (128, 8, 4),
    (512, 2560): (256, 32, 8),
    (640, 2560): (128, 32, 8),
    (24, 2560): (64, 32, 8),
    (1, 2560): (256, 32, 8),
    (10240, 2560): (64, 32, 8),
    (2560, 2560): (128, 32, 8),
    # Qwen4-35B-A3B (H=2048) TP4 shapes
    (16384, 2048): (64, 32, 8),
    (3072, 2048): (64, 16, 8),
    (2560, 2048): (64, 32, 8),
    (2048, 1024): (128, 32, 8),
    (256, 2048): (256, 32, 8),
    (2048, 128): (128, 8, 4),
    (640, 2048): (128, 32, 8),
    (16, 2048): (64, 32, 8),
    (1, 2048): (256, 32, 8),
    (8192, 2048): (64, 32, 8),
    (2048, 2048): (128, 32, 8),
    (512, 2048): (256, 32, 8),
    (520, 2048): (256, 32, 8),
    (1280, 2048): (128, 32, 8),
    (768, 2048): (128, 32, 8),
    (2048, 1536): (128, 32, 8),
    (2048, 10240): (128, 32, 8),
}


_DGEMV_ENABLED = None
_DGEMV_SM70_CACHE: dict[int, bool] = {}
_HMMA_SUPPORTED = None
_SMALL_SHAPE_SUPPORTED = None


def supported(x: torch.Tensor, weight: torch.Tensor, bias=None) -> bool:
    global _DGEMV_ENABLED, _HMMA_SUPPORTED, _SMALL_SHAPE_SUPPORTED
    if x.ndim != 2 or bias is not None:
        return False
    m = x.shape[0]
    if m > 128 or m <= 0:
        return False
    if _DGEMV_ENABLED is None:
        _DGEMV_ENABLED = os.environ.get("SGLANG_SM70_DENSE_GEMV", "0") == "1"
    if not _DGEMV_ENABLED:
        return False
    if 5 <= m <= 128:
        if _HMMA_SUPPORTED is None:
            from sglang.jit_kernel.sm70_hmma_gemm import supported as _hs
            _HMMA_SUPPORTED = _hs
        if _HMMA_SUPPORTED(x, weight, bias):
            return True
    if m not in (1, 2, 4):
        return False
    if not (
        x.is_cuda
        and x.dtype == torch.float16
        and weight.dtype == torch.float16
        and weight.device == x.device
        and weight.ndim == 2
        and x.shape[1] == weight.shape[1]
        and x.is_contiguous()
        and weight.is_contiguous()
        and (x.data_ptr() & 15) == 0
        and (weight.data_ptr() & 15) == 0
    ):
        return False
    if _SMALL_SHAPE_SUPPORTED is None:
        from sglang.jit_kernel.sm70_small_gemm import shape_supported as _ss
        _SMALL_SHAPE_SUPPORTED = _ss
    if not (
        (
            m == 1
            and (
                (weight.shape[0], weight.shape[1]) in _CONFIGS
                or (weight.shape[1] in (2560, 2048) and weight.shape[0] >= 32768)
            )
        )
        or _SMALL_SHAPE_SUPPORTED(x, weight)
    ):
        return False
    dev_idx = x.device.index if x.device.index is not None else 0
    is_sm70 = _DGEMV_SM70_CACHE.get(dev_idx)
    if is_sm70 is None:
        is_sm70 = torch.cuda.get_device_capability(x.device) == (7, 0)
        _DGEMV_SM70_CACHE[dev_idx] = is_sm70
    return is_sm70


@cache_once
def _module(threads: int, lanes: int, vector: int):
    return load_jit(
        "sm70_dense_gemv",
        threads,
        lanes,
        vector,
        cuda_files=["elementwise/sm70_dense_gemv.cuh"],
        cuda_wrappers=[
            ("gemv", f"sglang::sm70_dense_gemv::gemv<{threads},{lanes},{vector}>")
        ],
    )


def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if 5 <= x.shape[0] <= 128:
        from sglang.jit_kernel.sm70_hmma_gemm import linear as hmma_linear

        return hmma_linear(x, weight)
    if x.shape[0] != 1:
        from sglang.jit_kernel.sm70_small_gemm import linear as small_linear

        return small_linear(x, weight)
    config = _CONFIGS.get(tuple(weight.shape), (64, 32, 8))
    out = torch.empty((1, weight.shape[0]), dtype=x.dtype, device=x.device)
    _module(*config).gemv(x, weight, out)
    return out
