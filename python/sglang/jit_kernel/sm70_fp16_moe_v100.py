"""Native Volta (SM70) FP16 MoE decode (direct + paired-2) & hmma.884 grouped prefill.

Operates directly on raw row-major FP16 expert weights:
  - w13_weight: [E, 2*I, H] FP16 ([:I] = gate, [I:] = up)
  - w2_weight : [E, H, I]   FP16
Zero weight repacking, zero duplicate VRAM, 100% CUDA-graph safe, and plugs
directly into SM70 NV2 fused MoE-Sum + Shared-Expert Add + 3-Peer ReduceScatter.
"""

from __future__ import annotations

import fcntl
import logging
import os
from pathlib import Path
from typing import Optional

import torch
from torch.utils.cpp_extension import load

logger = logging.getLogger(__name__)

_EXT = None
_EXT_FAILED = False


def enabled() -> bool:
    if os.environ.get("SGLANG_SM70_FP16_MOE_NATIVE", "1") != "1":
        return False
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(torch.cuda.current_device()) == (7, 0)


def _load_ext():
    global _EXT, _EXT_FAILED
    if _EXT is not None:
        return _EXT
    if _EXT_FAILED:
        return None
    src = Path(__file__).resolve().parent / "csrc" / "sm70_fp16_moe_v100.cu"
    env_dir = os.environ.get("SGLANG_SM70_FP16_MOE_BUILD_DIR")
    if env_dir:
        build_dir = Path(env_dir)
    elif Path("/opt/sglang-v100-prebuilt/fp16_moe").is_dir():
        build_dir = Path("/opt/sglang-v100-prebuilt/fp16_moe")
    else:
        import tempfile
        home_cache = Path(os.path.expanduser("~/.cache/sglang-v100/sm70_fp16_moe_v100"))
        try:
            home_cache.mkdir(parents=True, exist_ok=True)
            build_dir = home_cache if os.access(home_cache, os.W_OK) else Path(tempfile.gettempdir()) / "sglang-v100-cache" / "sm70_fp16_moe_v100"
        except OSError:
            build_dir = Path(tempfile.gettempdir()) / "sglang-v100-cache" / "sm70_fp16_moe_v100" 
    so_path = build_dir / "sm70_fp16_moe_v100_ops.so"
    if so_path.is_file() and (not src.is_file() or so_path.stat().st_mtime >= src.stat().st_mtime):
        import importlib.util

        spec = importlib.util.spec_from_file_location("sm70_fp16_moe_v100_ops", str(so_path))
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
                name="sm70_fp16_moe_v100_ops",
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
        logger.warning("Failed to build SM70 native FP16 MoE extension: %s", exc)
        _EXT_FAILED = True
        return None
    return _EXT


def can_use_native_fp16_moe(
    num_experts: int, hidden_size: int, intermediate_size: int, top_k: int
) -> bool:
    if not enabled():
        return False
    if (
        hidden_size % 32 != 0
        or intermediate_size % 32 != 0
        or top_k <= 0
        or top_k > 16
        or num_experts <= 0
    ):
        return False
    return _load_ext() is not None


def run_fp16_moe(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    is_ep: bool = False,
    scratch: Optional[dict] = None,
) -> torch.Tensor:
    ext = _load_ext()
    if ext is None:
        raise RuntimeError("SM70 native FP16 MoE extension unavailable")

    m, h = x.shape
    num_experts = w13.shape[0]
    inter = w2.shape[2]
    topk = topk_ids.shape[1]
    device = x.device
    if m == 0:
        return torch.empty((0, h), dtype=torch.float16, device=device)

    x_c = x.contiguous()
    ids32 = topk_ids.to(dtype=torch.int32).contiguous()
    wts32 = topk_weights.to(dtype=torch.float32).contiguous()

    decode_max_m = int(os.environ.get("SGLANG_SM70_FP16_MOE_DECODE_MAX_M", "31"))
    default_paired_min = "1024" if num_experts >= 128 else "12"
    paired_min_m = int(os.environ.get("SGLANG_SM70_FP16_MOE_PAIRED_MIN_M", default_paired_min))

    # Small/medium batch decode: direct (M < paired_min_m) or paired-2 (M <= decode_max_m)
    if m <= decode_max_m:
        slots = m * topk
        if scratch is not None and m <= scratch["max_m"]:
            activated = scratch["activated"][:slots]
            output = scratch["output"][:m]
            pairs_buf = scratch["pairs"][:slots]
            pair_count = scratch["pair_count"]
            down_out = scratch["down_out"][:slots]
        else:
            activated = torch.empty((slots, inter), dtype=torch.float16, device=device)
            output = torch.empty((m, h), dtype=torch.float16, device=device)
            pairs_buf = torch.empty((slots, 3), dtype=torch.int32, device=device)
            pair_count = torch.empty((1,), dtype=torch.int32, device=device)
            down_out = torch.empty((slots, h), dtype=torch.float16, device=device)

        if m >= paired_min_m and slots <= 1024 and not is_ep:
            ext.decode_paired2(
                x_c, w13, w2, ids32, wts32, None,
                pairs_buf, pair_count, activated, down_out, output,
            )
            return output

        ext.decode_direct(
            x_c, w13, w2, ids32, wts32, None, activated, output,
        )
        return output

    # Prefill (M > decode_max_m): Volta hmma.884 double-buffered grouped GEMM
    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
        moe_align_block_size,
    )

    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        ids32, 64, num_experts
    )
    slots = m * topk
    activated = torch.empty((slots, inter), dtype=torch.float16, device=device)
    ext.prefill_w13_silu(
        x_c, w13, sorted_token_ids, expert_ids, num_tokens_post_padded, activated, topk
    )
    down_out = torch.empty((slots, h), dtype=torch.float16, device=device)
    if is_ep:
        down_out.zero_()
    ext.prefill_w2(
        activated, w2, sorted_token_ids, expert_ids, num_tokens_post_padded, wts32, down_out
    )
    del activated

    from sglang.jit_kernel import sm70_nv2_p2p as _nv2

    rs_active, rs_shared = _nv2.pop_pending_moe_rs()
    if rs_active and _nv2.can_moe_sum_add_rs(m, h, down_out.dtype, device):
        return _nv2.moe_sum_add_reduce_scatter_f16(
            down_out.view(m, topk, h), rs_shared
        )

    output = torch.empty((m, h), dtype=torch.float16, device=device)
    ext.reduce_topk(down_out.view(m, topk, h), None, output)
    return output
