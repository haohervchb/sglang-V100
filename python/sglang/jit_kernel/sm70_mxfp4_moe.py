"""Native Volta (SM70) TP-sharded register-decoded MXFP4 LatentMoE extension for Mistral 5 / NemoChonk."""

from __future__ import annotations

import fcntl
import importlib.util
import logging
import os
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.cpp_extension import load

logger = logging.getLogger(__name__)

_EXT = None
_EXT_FAILED = False


def load_mxfp4_moe_ext():
    global _EXT, _EXT_FAILED
    if _EXT is not None:
        return _EXT
    if _EXT_FAILED:
        return None
    if os.environ.get("SGLANG_SM70_PREBUILD") != "1":
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
            return None
    src = Path(__file__).resolve().parent / "csrc" / "sm70_mxfp4_moe.cu"
    default_dir = os.path.expanduser("~/.cache/sglang-v100/sm70_mxfp4_moe")
    build_dir = Path(os.environ.get("SGLANG_SM70_MXFP4_MOE_BUILD_DIR", default_dir))
    so_path = build_dir / "sm70_mxfp4_moe_ext.so"
    if so_path.is_file() and so_path.stat().st_mtime >= src.stat().st_mtime:
        spec = importlib.util.spec_from_file_location("sm70_mxfp4_moe_ext", str(so_path))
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
                name="sm70_mxfp4_moe_ext",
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
        logger.warning("Failed to build sm70_mxfp4_moe_ext: %s", exc)
        _EXT_FAILED = True
        return None
    return _EXT


def repack_mxfp4(raw_w: torch.Tensor, raw_s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    ext = load_mxfp4_moe_ext()
    assert ext is not None, "sm70_mxfp4_moe_ext unavailable"
    return ext.repack_mxfp4(raw_w, raw_s)


def router_topk10_sigmoid(
    logits: torch.Tensor,
    bias: torch.Tensor,
    routed_scale: float = 3.16,
    bias_on_logits: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    ext = load_mxfp4_moe_ext()
    assert ext is not None, "sm70_mxfp4_moe_ext unavailable"
    return ext.router_topk10_sigmoid(logits, bias, float(routed_scale), bool(bias_on_logits))


def mxfp4_moe_forward(
    x: torch.Tensor,
    w1_q: torch.Tensor,
    w1_s: torch.Tensor,
    w2_q: torch.Tensor,
    w2_s: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp_scale: float = 16.0,
) -> torch.Tensor:
    ext = load_mxfp4_moe_ext()
    assert ext is not None, "sm70_mxfp4_moe_ext unavailable"
    return ext.mxfp4_moe_forward(x, w1_q, w1_s, w2_q, w2_s, topk_ids, topk_weights, float(clamp_scale))


def router_gemv_topk10_f32w(
    x_f16: torch.Tensor,
    w_f32: torch.Tensor,
    bias: torch.Tensor,
    routed_scale: float = 3.16,
    bias_on_logits: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    ext = load_mxfp4_moe_ext()
    assert ext is not None, "sm70_mxfp4_moe_ext unavailable"
    return ext.router_gemv_topk10_f32w(x_f16, w_f32, bias, float(routed_scale), bool(bias_on_logits))


def router_topk10_sigmoid_f16_fast(
    logits: torch.Tensor,
    bias: torch.Tensor,
    routed_scale: float = 3.16,
    bias_on_logits: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    ext = load_mxfp4_moe_ext()
    assert ext is not None, "sm70_mxfp4_moe_ext unavailable"
    return ext.router_topk10_sigmoid_f16_fast(logits, bias, float(routed_scale), bool(bias_on_logits))
