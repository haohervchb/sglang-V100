"""Measured small-batch FP16 fusions for Qwen3.8 on Volta."""

import os

import torch

_QF_SM70_CACHE: dict[int, bool] = {}
def _qf_is_sm70(device):
    idx = device.index if device.index is not None else 0
    v = _QF_SM70_CACHE.get(idx)
    if v is None:
        v = torch.cuda.get_device_capability(device) == (7, 0)
        _QF_SM70_CACHE[idx] = v
    return v

from sglang.jit_kernel.sm70_dense_gemv import supported as gemv_supported
from sglang.jit_kernel.utils import cache_once, load_jit


def enabled() -> bool:
    return os.environ.get("SGLANG_SM70_QWEN_FUSIONS", "0") == "1"


def gate_supported(x, weight, value, bias=None) -> bool:
    return (
        enabled()
        and x.ndim == 2
        and (
            x.shape[0] == 1
            or (
                os.environ.get("SGLANG_SM70_MTP_SHARED_GATE", "0") == "1"
                and (
                    x.shape[0] in (2, 4)
                    or (
                        os.environ.get("SGLANG_SM70_BATCHED_FUSIONS", "0") == "1"
                        and 1 <= x.shape[0] <= 128
                    )
                )
            )
        )
        and x.is_contiguous()
        and tuple(weight.shape) in ((1, 2560), (1, 2048))
        and value.shape == x.shape
        and value.dtype == torch.float16
        and value.device == x.device
        and value.is_contiguous()
        and gemv_supported(x[:1], weight, bias)
    )


def gate_up_supported(x, weight) -> bool:
    return (
        enabled()
        and x.ndim == 2
        and x.shape[0] == 1
        and tuple(weight.shape) in ((320, 2560), (256, 2048))
        and gemv_supported(x, weight)
    )


def qkv_ba_supported(x, weight, tail) -> bool:
    return (
        enabled()
        and x.ndim == 2
        and x.shape[0] == 1
        and isinstance(weight, torch.Tensor)
        and isinstance(tail, torch.Tensor)
        and (
            (tuple(weight.shape) == (4096, 2560) and tuple(tail.shape) == (24, 2560))
            or (tuple(weight.shape) == (3072, 2048) and tuple(tail.shape) == (16, 2048))
        )
        and tail.dtype == torch.float16
        and tail.device == x.device
        and tail.is_contiguous()
        and tail.data_ptr() % 16 == 0
        and gemv_supported(x, weight)
    )


def qkvzba_supported(x, weight, tail) -> bool:
    return (
        os.environ.get("SGLANG_SM70_MTP_QKVZBA", "1") == "1"
        and x.ndim == 2
        and (
            x.shape[0] in (2, 4)
            or (
                os.environ.get("SGLANG_SM70_BATCHED_FUSIONS", "0") == "1"
                and x.shape[0] == 8
            )
        )
        and x.is_contiguous()
        and qkv_ba_supported(x[:1], weight, tail)
    )


def reuse_qkv_prefix(projected, query, key, value):
    # GDN layout is [Q, K, V, Z]; for one row its Q/K/V prefix is contiguous.
    if (
        enabled()
        and projected.is_cuda
        and projected.dtype == torch.float16
        and projected.ndim == 2
        and projected.shape[0] == 1
        and projected.is_contiguous()
        and query.is_contiguous()
        and key.is_contiguous()
        and value.is_contiguous()
        and _qf_is_sm70(projected.device)
    ):
        if (
            projected.shape == (1, 4096)
            and query.shape == (1, 512)
            and key.shape == (1, 512)
            and value.shape == (1, 1536)
            and query.data_ptr() == projected.data_ptr()
            and key.data_ptr() == projected.data_ptr() + 1024
            and value.data_ptr() == projected.data_ptr() + 2048
        ):
            return projected[:, :2560]
        if (
            projected.shape == (1, 3072)
            and query.shape == (1, 512)
            and key.shape == (1, 512)
            and value.shape == (1, 1024)
            and query.data_ptr() == projected.data_ptr()
            and key.data_ptr() == projected.data_ptr() + 1024
            and value.data_ptr() == projected.data_ptr() + 2048
        ):
            return projected[:, :2048]
    return None


@cache_once
def _module():
    return load_jit(
        "sm70_qwen_fusions",
        cuda_files=["elementwise/sm70_qwen_fusions.cuh"],
        cuda_wrappers=[
            ("gate", "sglang::sm70_qwen_fusions::run<512>"),
            ("gate_up", "sglang::sm70_qwen_fusions::gate_up"),
            ("kv_fp4_pair", "sglang::sm70_qwen_fusions::kv_fp4_pair"),
        ],
        extra_cuda_cflags=["--fmad=false"],
    )


def kv_fp4_round_trip_pair(k: torch.Tensor, v: torch.Tensor):
    """Fused block-16 NVFP4 fake-quant round-trip for (K, V) in one CUDA kernel."""
    if k.ndim == 2 and v.ndim == 2 and k.stride(-1) == 1 and v.stride(-1) == 1:
        k2, v2 = k, v
    elif k.ndim == 3 and v.ndim == 3 and k.is_contiguous() and v.is_contiguous():
        k2 = k.view(k.shape[0], -1)
        v2 = v.view(v.shape[0], -1)
    else:
        k2 = k.contiguous().view(k.shape[0], -1)
        v2 = v.contiguous().view(v.shape[0], -1)
    k_out = torch.empty(k2.shape, dtype=k.dtype, device=k.device)
    v_out = torch.empty(v2.shape, dtype=v.dtype, device=v.device)
    _module().kv_fp4_pair(k2, v2, k_out, v_out, int(k2.stride(0)), int(v2.stride(0)))
    return k_out.view(k.shape), v_out.view(v.shape)


@cache_once
def _projection_module():
    return load_jit(
        "sm70_qwen_qkv_ba",
        cuda_files=["elementwise/sm70_dense_gemv.cuh"],
        cuda_wrappers=[("qkv_ba", "sglang::sm70_dense_gemv::qkv_ba")],
    )


def gate(x, weight, value):
    output = torch.empty_like(value)
    _module().gate(x, weight, value, output)
    return output


def gate_up(x, weight):
    output = torch.empty((1, weight.shape[0] // 2), dtype=x.dtype, device=x.device)
    _module().gate_up(x, weight, output)
    return output


def qkv_ba(x, weight, tail):
    n0 = weight.shape[0]
    n1 = tail.shape[0]
    output = torch.empty((1, n0 + n1), dtype=x.dtype, device=x.device)
    _projection_module().qkv_ba(x, weight, tail, output)
    return output[:, :n0], output[:, n0:]


@cache_once
def _gdn_module(rows, k_dim=2560, n_qkv=2560, n_z=1536, n_ba=12):
    return load_jit(
        "sm70_qwen_gdn",
        rows, k_dim, n_qkv, n_z, n_ba,
        cuda_files=["elementwise/sm70_qwen_gdn.cuh"],
        cuda_wrappers=[("run", f"sglang::sm70_qwen_gdn::run<{rows},128,{k_dim},{n_qkv},{n_z},{n_ba},64>")],
    )


def qkvzba(x, weight, tail):
    rows = x.shape[0]
    if weight.shape == (4096, 2560):
        k_dim, n_qkv, n_z, n_ba = 2560, 2560, 1536, 12
    elif weight.shape == (3072, 2048):
        k_dim, n_qkv, n_z, n_ba = 2048, 2048, 1024, 8
    else:
        raise ValueError(f"Unsupported GDN qkvzba weight shape: {tuple(weight.shape)}")
    qkv = torch.empty((rows, n_qkv), dtype=x.dtype, device=x.device)
    z = torch.empty((rows, n_z), dtype=x.dtype, device=x.device)
    b = torch.empty((rows, n_ba), dtype=x.dtype, device=x.device)
    a = torch.empty_like(b)
    _gdn_module(rows, k_dim, n_qkv, n_z, n_ba).run(x, weight, tail, qkv, z, b, a)
    return qkv, z.view(rows, n_ba, 128), b, a
