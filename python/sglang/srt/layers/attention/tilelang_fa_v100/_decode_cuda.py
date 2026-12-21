"""Opt-in hand-written CUDA long-context grouped-decode partial (SM70).

Replaces the TileLang split-KV decode partial with a native SM70 kernel for the
exact Qwen3.8-27B TP4 shape (H6 / Hkv1 / D256, E5M2 byte KV, page size 16).
The kernel streams each split's K/V from the paged cache exactly once, which
cuts DRAM traffic versus the TileLang codegen on the same layout. The partial
output ABI matches ``_decode_partial_kernel`` exactly so downstream code can
reuse the unchanged TileLang combine kernel.

Gated by ``SGLANG_V100_DECODE_CUDA=1``; falls back to TileLang otherwise.
"""

from __future__ import annotations

import fcntl
import importlib.util
import logging
import math
import os
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

_SRC_PATH = (
    Path(__file__).resolve().parents[4]
    / "jit_kernel"
    / "csrc"
    / "sm70_longctx_decode.cu"
)
_EXT = None
_OPS_LOAD_ATTEMPTED = False

PAGE_SIZE = 16  # fixed page granularity supported by the CUDA kernel
QSA_DECODE_TARGET_CTAS = 160
QSA_DECODE_TOKENS_PER_SPLIT = 32


def sm70_cuda_decode_enabled() -> bool:
    """Whether the CUDA decode partial is requested.

    Defaults to on for SM70 (the kernel is bit-exact and faster than the
    TileLang codegen on the same layout); set ``SGLANG_V100_DECODE_CUDA=0`` to
    fall back to the TileLang partial.
    """
    return os.environ.get("SGLANG_V100_DECODE_CUDA", "1") == "1"


def sm70_cuda_decode_available() -> bool:
    """Whether the CUDA partial can be used on this GPU."""
    if not sm70_cuda_decode_enabled():
        return False
    if not torch.cuda.is_available():
        return False
    try:
        capability = torch.cuda.get_device_capability()
    except Exception:
        return False
    return capability == (7, 0)


def _dlopen_prebuilt_so(so_path: Path):
    spec = importlib.util.spec_from_file_location(
        "sglang_sm70_longctx_decode_v100", str(so_path)
    )
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_sm70_cuda_decode_ops():
    """Lazy-load the standalone SM70 long-context decode extension (prebuilt or JIT)."""
    global _EXT, _OPS_LOAD_ATTEMPTED
    if _EXT is not None:
        return _EXT
    if _OPS_LOAD_ATTEMPTED:
        return None
    _OPS_LOAD_ATTEMPTED = True
    if not _SRC_PATH.is_file():
        logger.warning("SM70 CUDA decode partial source not found: %s", _SRC_PATH)
        return None

    build_directory = Path(
        os.environ.get(
            "SGLANG_V100_DECODE_CUDA_BUILD_DIR", "/tmp/sglang_sm70_longctx_decode"
        )
    )
    so_path = build_directory / "sglang_sm70_longctx_decode_v100.so"
    src_mtime = _SRC_PATH.stat().st_mtime
    if so_path.is_file() and so_path.stat().st_mtime >= src_mtime:
        try:
            mod = _dlopen_prebuilt_so(so_path)
            if mod is not None:
                _EXT = mod
                logger.info_once("SM70 (V100): CUDA long-context decode partial loaded (prebuilt).")
                return _EXT
        except Exception:
            logger.exception("SM70 CUDA decode prebuilt load failed, falling back to JIT")

    from torch.utils.cpp_extension import load_inline

    build_directory.mkdir(parents=True, exist_ok=True)
    lock_path = build_directory / ".build.lock"
    try:
        with open(lock_path, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            if so_path.is_file() and so_path.stat().st_mtime >= src_mtime:
                mod = _dlopen_prebuilt_so(so_path)
                if mod is not None:
                    _EXT = mod
                    logger.info_once("SM70 (V100): CUDA long-context decode partial loaded (prebuilt).")
                    return _EXT
            stale_baton = build_directory / "lock"
            if stale_baton.exists():
                stale_baton.unlink(missing_ok=True)
            _EXT = load_inline(
                name="sglang_sm70_longctx_decode_v100",
                cpp_sources="",
                cuda_sources=_SRC_PATH.read_text(),
                functions=None,
                is_python_module=True,
                verbose=False,
                build_directory=str(build_directory),
                extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"],
            )
    except Exception:  # pragma: no cover - build/environment failures
        logger.exception("SM70 CUDA decode partial failed to build")
        return None
    logger.info_once("SM70 (V100): CUDA long-context decode partial loaded.")
    return _EXT


def sm70_cuda_decode_partial(
    q,
    k_cache,
    v_cache,
    page_table,
    seq_lens,
    max_splits,
    min_tokens_per_split,
    softmax_scale,
    k_scale,
    v_scale,
):
    """Run the CUDA split-KV partial, returning (partial_o, partial_lse)."""
    ext = _load_sm70_cuda_decode_ops()
    if ext is None:
        raise RuntimeError(
            "SM70 CUDA decode partial requested but extension is unavailable."
        )
    batch, heads, dim = q.shape
    partial_o = torch.empty(
        (batch, max_splits, heads, dim), dtype=torch.float16, device=q.device
    )
    partial_lse = torch.empty(
        (batch, max_splits, heads), dtype=torch.float32, device=q.device
    )
    ext.sm70_longctx_decode(
        q.contiguous(),
        k_cache.view(torch.uint8).contiguous(),
        v_cache.view(torch.uint8).contiguous(),
        page_table.to(dtype=torch.int32).contiguous(),
        seq_lens.to(dtype=torch.int32).contiguous(),
        int(max_splits),
        int(min_tokens_per_split),
        float(softmax_scale),
        float(k_scale),
        float(v_scale),
        partial_o,
        partial_lse,
    )
    return partial_o, partial_lse


_HOST_KV_STAGING_POOL = {}
_HOST_KV_LAYER_STAGING_POOL = {}


def _host_kv_layer_staging_max_tokens() -> int:
    return int(os.environ.get("SGLANG_SM70_HOST_KV_STAGING_MAX_TOKENS", "262144"))


def _get_host_kv_prefill_staging(device, slen: int, dtype: torch.dtype, head_dim: int):
    if slen > 65536:
        sk = torch.empty((slen, 1, head_dim), dtype=dtype, device=device)
        sv = torch.empty((slen, 1, head_dim), dtype=dtype, device=device)
        return sk, sv
    key = (device.index, dtype, head_dim)
    cap_slen = max(4096, ((slen + 4095) // 4096) * 4096)
    entry = _HOST_KV_STAGING_POOL.get(key)
    if entry is None or entry[0].shape[0] < cap_slen:
        sk = torch.empty((cap_slen, 1, head_dim), dtype=dtype, device=device)
        sv = torch.empty((cap_slen, 1, head_dim), dtype=dtype, device=device)
        entry = (sk, sv)
        _HOST_KV_STAGING_POOL[key] = entry
    return entry[0][:slen], entry[1][:slen]


def _get_host_kv_layer_staging(
    device, layer_offset: int, slen: int, dtype: torch.dtype, head_dim: int
):
    max_cap = _host_kv_layer_staging_max_tokens()
    if slen > max_cap:
        return None
    key = (device.index, int(layer_offset), dtype, head_dim)
    # Grow in 32K steps (16 MiB/layer E5M2) while preserving already-staged prefix!
    cap_slen = min(max_cap, max(32768, ((slen + 32767) // 32768) * 32768))
    entry = _HOST_KV_LAYER_STAGING_POOL.get(key)
    if entry is None:
        sk = torch.empty((cap_slen, 1, head_dim), dtype=dtype, device=device)
        sv = torch.empty((cap_slen, 1, head_dim), dtype=dtype, device=device)
        stag = torch.full((cap_slen,), -1, dtype=torch.int64, device=device)
        entry = (sk, sv, stag)
        _HOST_KV_LAYER_STAGING_POOL[key] = entry
    elif entry[0].shape[0] < cap_slen:
        old_sk, old_sv, old_stag = entry
        old_n = old_sk.shape[0]
        sk = torch.empty((cap_slen, 1, head_dim), dtype=dtype, device=device)
        sv = torch.empty((cap_slen, 1, head_dim), dtype=dtype, device=device)
        stag = torch.full((cap_slen,), -1, dtype=torch.int64, device=device)
        sk[:old_n].copy_(old_sk)
        sv[:old_n].copy_(old_sv)
        stag[:old_n].copy_(old_stag)
        entry = (sk, sv, stag)
        _HOST_KV_LAYER_STAGING_POOL[key] = entry
    return entry[0][:slen], entry[1][:slen], entry[2][:slen]


def sm70_cuda_qsa_prefill(
    q,
    k_cache,
    v_cache,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    softmax_scale,
    page_size=None,
    host_kv_cache=None,
    layer_offset: int = 0,
    slen_cpu: int | None = None,
):
    """Run exact-shape QSA chunk-prefill directly from E5M2 or FP16 KV."""
    if os.environ.get("SGLANG_SM70_QSA_GROUPED_PREFILL", "0") == "1":
        from ._grouped_qsa import can_use_grouped_qsa, grouped_qsa_prefill

        if can_use_grouped_qsa(q, k_cache, v_cache, indices, page_size):
            result = grouped_qsa_prefill(
                q,
                k_cache,
                v_cache,
                req_to_token,
                req_indices,
                indices,
                seq_lens,
                softmax_scale,
                page_size,
                host_kv_cache=host_kv_cache,
                layer_offset=layer_offset,
            )
            if result is not None:
                return result
    if indices.ndim == 2 and indices.shape[1] == 512:
        raise RuntimeError(
            "Direct QSA compressed block_indices (width=512) require SM70 grouped-12 HMMA prefill."
        )
    ext = _load_sm70_cuda_decode_ops()
    if ext is None:
        raise RuntimeError("SM70 CUDA QSA prefill extension is unavailable.")
    output = torch.empty_like(q)
    k_view = _qsa_cache_view(k_cache)
    v_view = _qsa_cache_view(v_cache)
    rtt_i32 = req_to_token.to(dtype=torch.int32).contiguous()
    ri_i32 = req_indices.to(dtype=torch.int32).contiguous()
    idx_i32 = indices.to(dtype=torch.int32).contiguous()
    sl_i32 = seq_lens.to(dtype=torch.int32).contiguous()
    if (
        not k_cache.is_cuda
        and rtt_i32.numel() > 0
        and hasattr(ext, "sm70_host_kv_gather_seq")
    ):
        # Stage the active sequence [slen, 1, 256] ONCE from pinned Host RAM to GPU HBM2
        # at full 12 GB/s coalesced PCIe DMA, then run HMMA sparse prefill at 900 GB/s HBM2!
        slen = int(slen_cpu) if slen_cpu is not None else int(sl_i32[0].item())
        if slen > 0:
            layer_staged = None
            if (
                host_kv_cache is not None
                and hasattr(host_kv_cache, "get_slot_ver")
                and hasattr(ext, "sm70_host_kv_gather_seq_cached")
            ):
                layer_staged = _get_host_kv_layer_staging(
                    q.device, layer_offset, slen, k_view.dtype, k_view.shape[2]
                )
            if layer_staged is not None:
                staged_k, staged_v, staged_tag = layer_staged
                slot_ver = host_kv_cache.get_slot_ver(layer_offset, int(k_view.shape[0]))
                ext.sm70_host_kv_gather_seq_cached(
                    k_view, v_view, rtt_i32, ri_i32, slot_ver, slen,
                    staged_k, staged_v, staged_tag,
                )
            else:
                staged_k, staged_v = _get_host_kv_prefill_staging(
                    q.device, slen, k_view.dtype, k_view.shape[2]
                )
                ext.sm70_host_kv_gather_seq(
                    k_view, v_view, rtt_i32, ri_i32, slen, staged_k, staged_v
                )
            empty_i32 = rtt_i32.new_empty((0,), dtype=torch.int32)
            if (
                q.shape[1] == 4
                and q.shape[2] == 256
                and q.shape[0] >= 16
                and idx_i32.shape[1] <= 2048
                and os.environ.get("SGLANG_SM70_QSA_PREFILL_G4", "1") != "0"
            ):
                from sglang.jit_kernel.sm70_nemochonk_ops import sm70_qsa_prefill_grouped4

                sm70_qsa_prefill_grouped4(
                    q.contiguous(),
                    staged_k,
                    staged_v,
                    empty_i32,
                    empty_i32,
                    idx_i32,
                    sl_i32,
                    float(softmax_scale),
                    output,
                )
            else:
                ext.sm70_qsa_prefill(
                    q.contiguous(),
                    staged_k,
                    staged_v,
                    empty_i32,
                    empty_i32,
                    idx_i32,
                    sl_i32,
                    float(softmax_scale),
                    output,
                )
            return output
    if (
        q.shape[1] == 4
        and q.shape[2] == 256
        and q.shape[0] >= 16
        and idx_i32.shape[1] <= 2048
        and k_cache.is_cuda
        and os.environ.get("SGLANG_SM70_QSA_PREFILL_G4", "1") != "0"
    ):
        from sglang.jit_kernel.sm70_nemochonk_ops import sm70_qsa_prefill_grouped4

        sm70_qsa_prefill_grouped4(
            q.contiguous(),
            k_view,
            v_view,
            rtt_i32,
            ri_i32,
            idx_i32,
            sl_i32,
            float(softmax_scale),
            output,
        )
    else:
        ext.sm70_qsa_prefill(
            q.contiguous(),
            k_view,
            v_view,
            rtt_i32,
            ri_i32,
            idx_i32,
            sl_i32,
            float(softmax_scale),
            output,
        )
    return output


def sm70_cuda_qsa_decode(
    q,
    k_cache,
    v_cache,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    softmax_scale,
    host_kv_cache=None,
    layer_offset: int = 0,
):
    """Run QSA split-KV decode directly from selected E5M2 or FP16 rows."""
    ext = _load_sm70_cuda_decode_ops()
    if ext is None:
        raise RuntimeError("SM70 CUDA QSA decode extension is unavailable.")
    batch, heads, dim = q.shape
    max_splits = max(1, math.ceil(QSA_DECODE_TARGET_CTAS / batch))
    partial_o = torch.empty(
        (batch, max_splits, heads, dim), dtype=torch.float16, device=q.device
    )
    partial_lse = torch.empty(
        (batch, max_splits, heads), dtype=torch.float32, device=q.device
    )
    seq_lens = seq_lens if (seq_lens.dtype == torch.int32 and seq_lens.is_contiguous()) else seq_lens.to(dtype=torch.int32).contiguous()
    indices = indices if (indices.dtype == torch.int32 and indices.is_contiguous()) else indices.to(dtype=torch.int32).contiguous()
    rtt_arg = req_to_token if (req_to_token.dtype == torch.int32 and req_to_token.is_contiguous()) else req_to_token.to(dtype=torch.int32).contiguous()
    ri_arg = req_indices if (req_indices.dtype == torch.int32 and req_indices.is_contiguous()) else req_indices.to(dtype=torch.int32).contiguous()
    k_view = _qsa_cache_view(k_cache)
    v_view = _qsa_cache_view(v_cache)
    if host_kv_cache is not None and not k_cache.is_cuda and hasattr(ext, "sm70_qsa_decode_hostkv"):
        ext.sm70_qsa_decode_hostkv(
            q.contiguous(),
            host_kv_cache.gpu_k_cache[layer_offset],
            host_kv_cache.gpu_v_cache[layer_offset],
            k_view,
            v_view,
            host_kv_cache.miss_k_buf,
            host_kv_cache.miss_v_buf,
            host_kv_cache.cache_tags[layer_offset],
            host_kv_cache.cache_stamps[layer_offset],
            host_kv_cache.step_counters[layer_offset],
            host_kv_cache.miss_pages,
            host_kv_cache.fetch_page_ids,
            host_kv_cache.fetch_dst_pages,
            host_kv_cache.counters,
            host_kv_cache.stats_accum[layer_offset],
            rtt_arg,
            ri_arg,
            indices,
            seq_lens,
            max_splits,
            QSA_DECODE_TOKENS_PER_SPLIT,
            float(softmax_scale),
            partial_o,
            partial_lse,
        )
    else:
        ext.sm70_qsa_decode(
            q.contiguous(),
            k_view,
            v_view,
            rtt_arg,
            ri_arg,
            indices,
            seq_lens,
            max_splits,
            QSA_DECODE_TOKENS_PER_SPLIT,
            float(softmax_scale),
            partial_o,
            partial_lse,
        )
    if (
        1 <= batch <= 256
        and heads in (4, 6, 8)
        and dim == 256
        and max_splits <= 160
        and torch.cuda.get_device_capability(q.device) == (7, 0)
        and os.environ.get("SGLANG_SM70_QSA_COMBINE", "1") == "1"
    ):
        from sglang.jit_kernel.sm70_qsa_combine import (
            combine,
            mark_qsa_gate_consumed,
            pop_pending_qsa_gate,
        )

        eff_sel = (
            2051
            if (
                indices.shape[1] == 512
                and heads == 4
                and req_to_token is not None
                and req_to_token.numel() > 0
                and not (host_kv_cache is not None and not k_cache.is_cuda)
            )
            else indices.shape[1]
        )
        pgate = pop_pending_qsa_gate()
        use_gate = (
            pgate is not None
            and pgate.is_cuda
            and pgate.dtype == torch.float16
            and pgate.ndim == 3
            and pgate.shape == (batch, heads, 256)
            and pgate.stride(2) == 1
        )
        res = combine(
            partial_o,
            partial_lse,
            seq_lens,
            eff_sel,
            QSA_DECODE_TOKENS_PER_SPLIT,
            gate=pgate if use_gate else None,
        )
        if use_gate:
            mark_qsa_gate_consumed()
        return res
    from ._kernels_paged_decode import _decode_combine_kernel

    combine = _decode_combine_kernel(
        batch,
        heads,
        dim,
        max_splits,
        256,
        QSA_DECODE_TOKENS_PER_SPLIT,
        selected_tokens=indices.shape[1],
    )
    return combine(partial_o, partial_lse, seq_lens)


def _qsa_cache_view(cache):
    if cache.dtype == torch.float8_e5m2:
        return cache.view(torch.uint8).contiguous()
    if cache.dtype == torch.float16:
        return cache.contiguous()
    raise ValueError(f"SM70 QSA requires E5M2 or FP16 KV, got {cache.dtype}")


def sm70_cuda_qsa_indexer_decode(
    q,
    k_cache,
    page_table,
    context_lens,
    max_model_len,
    score_scale,
    verify_group_size: int = 1,
):
    """Score compressed QSA index keys on SM70 (uses WMMA grouped kernel for verify G=4/8)."""
    ext = _load_sm70_cuda_decode_ops()
    if ext is None:
        raise RuntimeError("SM70 CUDA QSA indexer extension is unavailable.")
    logits = torch.empty(
        (q.shape[0], max_model_len), dtype=torch.float32, device=q.device
    )
    pt_i32 = page_table.to(dtype=torch.int32).contiguous()
    cl_i32 = context_lens.to(dtype=torch.int32).contiguous()
    if (
        verify_group_size in (4, 8)
        and q.shape[0] % verify_group_size == 0
        and hasattr(ext, "sm70_qsa_indexer_decode_grouped")
    ):
        ext.sm70_qsa_indexer_decode_grouped(
            q.contiguous(),
            k_cache.contiguous(),
            pt_i32,
            cl_i32,
            int(max_model_len),
            float(score_scale),
            int(verify_group_size),
            logits,
        )
    else:
        ext.sm70_qsa_indexer_decode(
            q.contiguous(),
            k_cache.contiguous(),
            pt_i32,
            cl_i32,
            int(max_model_len),
            float(score_scale),
            logits,
        )
    return logits


import threading as _threading_df

_PENDING_DFLASH_OUT_SCALE = _threading_df.local()


def set_pending_dflash_output_scale(scale: float) -> None:
    _PENDING_DFLASH_OUT_SCALE.scale = float(scale)
    _PENDING_DFLASH_OUT_SCALE.consumed = False


def pop_pending_dflash_output_scale() -> float | None:
    s = getattr(_PENDING_DFLASH_OUT_SCALE, "scale", None)
    _PENDING_DFLASH_OUT_SCALE.scale = None
    return s


def mark_dflash_output_scale_consumed() -> None:
    _PENDING_DFLASH_OUT_SCALE.consumed = True


def was_dflash_output_scale_consumed() -> bool:
    c = bool(getattr(_PENDING_DFLASH_OUT_SCALE, "consumed", False))
    _PENDING_DFLASH_OUT_SCALE.consumed = False
    return c


def clear_pending_dflash_output_scale() -> None:
    _PENDING_DFLASH_OUT_SCALE.scale = None


def sm70_cuda_dflash_sliding_verify(
    q,
    k_cache,
    v_cache,
    req_to_token,
    req_pool_indices,
    prefix_lens,
    draft_token_num: int,
    sliding_window_size: int,
    softmax_scale: float,
    out=None,
    host_kv_cache=None,
    layer_offset: int = 0,
):
    """Volta WMMA split-KV sliding-window causal verify attention for DFlash2 (D=128, HKV=1)."""
    ext = _load_sm70_cuda_decode_ops()
    if ext is None or not hasattr(ext, "sm70_dflash_sliding_verify"):
        return None
    B = int(prefix_lens.numel())
    T = int(draft_token_num)
    HQ = int(q.shape[1])
    num_splits = 16 if B == 1 else (8 if B <= 4 else (4 if B <= 8 else 2))
    if out is None:
        out = torch.empty_like(q)
    # Transient allocations are pooled into CUDA graph private memory during capture.
    partial_o = torch.empty((B, num_splits, T, HQ, 128), dtype=torch.float16, device=q.device)
    partial_lse = torch.empty((B, num_splits, T, HQ), dtype=torch.float32, device=q.device)
    k_view = _qsa_cache_view(k_cache).view(-1, 1, 128)
    v_view = _qsa_cache_view(v_cache).view(-1, 1, 128)
    rpi_arg = req_pool_indices if (req_pool_indices.dtype == torch.int32 and req_pool_indices.is_contiguous()) else req_pool_indices.to(dtype=torch.int32).contiguous()
    pl_arg = prefix_lens if (prefix_lens.dtype == torch.int32 and prefix_lens.is_contiguous()) else prefix_lens.to(dtype=torch.int32).contiguous()
    pending_scale = pop_pending_dflash_output_scale()
    out_scale = float(pending_scale) if pending_scale is not None else 1.0
    if host_kv_cache is not None and not k_cache.is_cuda and hasattr(ext, "sm70_dflash_sliding_verify_hostkv"):
        if pending_scale is not None and out_scale != 1.0:
            try:
                ext.sm70_dflash_sliding_verify_hostkv(
                    q.contiguous(),
                    host_kv_cache.gpu_k_cache[layer_offset].view(-1, 1, 128),
                    host_kv_cache.gpu_v_cache[layer_offset].view(-1, 1, 128),
                    k_view,
                    v_view,
                    host_kv_cache.cache_tags[layer_offset],
                    host_kv_cache.cache_stamps[layer_offset],
                    host_kv_cache.step_counters[layer_offset],
                    host_kv_cache.miss_pages,
                    host_kv_cache.fetch_page_ids,
                    host_kv_cache.fetch_dst_pages,
                    host_kv_cache.counters,
                    host_kv_cache.stats_accum[layer_offset],
                    req_to_token,
                    rpi_arg,
                    pl_arg,
                    T,
                    int(sliding_window_size),
                    float(softmax_scale),
                    partial_o,
                    partial_lse,
                    out,
                    out_scale,
                )
                mark_dflash_output_scale_consumed()
            except TypeError:
                ext.sm70_dflash_sliding_verify_hostkv(
                    q.contiguous(),
                    host_kv_cache.gpu_k_cache[layer_offset].view(-1, 1, 128),
                    host_kv_cache.gpu_v_cache[layer_offset].view(-1, 1, 128),
                    k_view,
                    v_view,
                    host_kv_cache.cache_tags[layer_offset],
                    host_kv_cache.cache_stamps[layer_offset],
                    host_kv_cache.step_counters[layer_offset],
                    host_kv_cache.miss_pages,
                    host_kv_cache.fetch_page_ids,
                    host_kv_cache.fetch_dst_pages,
                    host_kv_cache.counters,
                    host_kv_cache.stats_accum[layer_offset],
                    req_to_token,
                    rpi_arg,
                    pl_arg,
                    T,
                    int(sliding_window_size),
                    float(softmax_scale),
                    partial_o,
                    partial_lse,
                    out,
                )
        else:
            ext.sm70_dflash_sliding_verify_hostkv(
                q.contiguous(),
                host_kv_cache.gpu_k_cache[layer_offset].view(-1, 1, 128),
                host_kv_cache.gpu_v_cache[layer_offset].view(-1, 1, 128),
                k_view,
                v_view,
                host_kv_cache.cache_tags[layer_offset],
                host_kv_cache.cache_stamps[layer_offset],
                host_kv_cache.step_counters[layer_offset],
                host_kv_cache.miss_pages,
                host_kv_cache.fetch_page_ids,
                host_kv_cache.fetch_dst_pages,
                host_kv_cache.counters,
                host_kv_cache.stats_accum[layer_offset],
                req_to_token,
                rpi_arg,
                pl_arg,
                T,
                int(sliding_window_size),
                float(softmax_scale),
                partial_o,
                partial_lse,
                out,
            )
    else:
        if pending_scale is not None and out_scale != 1.0:
            try:
                ext.sm70_dflash_sliding_verify(
                    q.contiguous(),
                    k_view,
                    v_view,
                    req_to_token,
                    rpi_arg,
                    pl_arg,
                    T,
                    int(sliding_window_size),
                    float(softmax_scale),
                    partial_o,
                    partial_lse,
                    out,
                    out_scale,
                )
                mark_dflash_output_scale_consumed()
            except TypeError:
                ext.sm70_dflash_sliding_verify(
                    q.contiguous(),
                    k_view,
                    v_view,
                    req_to_token,
                    rpi_arg,
                    pl_arg,
                    T,
                    int(sliding_window_size),
                    float(softmax_scale),
                    partial_o,
                    partial_lse,
                    out,
                )
        else:
            ext.sm70_dflash_sliding_verify(
                q.contiguous(),
                k_view,
                v_view,
                req_to_token,
                rpi_arg,
                pl_arg,
                T,
                int(sliding_window_size),
                float(softmax_scale),
                partial_o,
                partial_lse,
                out,
            )
    return out


def sm70_cuda_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: float,
) -> torch.Tensor | None:
    """Native Volta hmma.884 QSA indexer MQA prefill (H=4, D=128, FP16)."""
    if os.environ.get("SGLANG_SM70_QSA_MQA_PREFILL_HMMA", "1") == "0":
        return None
    ext = _load_sm70_cuda_decode_ops()
    if ext is None or not hasattr(ext, "sm70_qsa_mqa_prefill"):
        return None
    rows, keys = int(q.shape[0]), int(k.shape[0])
    use_f16 = (
        os.environ.get("SGLANG_SM70_QSA_MQA_PREFILL_FP16", "1") != "0"
        and rows >= 64
        and keys >= 4096
    )
    logits = torch.empty(
        (rows, keys),
        dtype=torch.float16 if use_f16 else torch.float32,
        device=q.device,
    )
    if rows == 0 or keys == 0:
        return logits
    q_c = q if (q.dtype == torch.float16 and q.is_contiguous()) else q.to(torch.float16).contiguous()
    k2 = k[:, 0] if k.ndim == 3 else k
    k_c = k2 if (k2.dtype == torch.float16 and k2.is_contiguous()) else k2.to(torch.float16).contiguous()
    s_c = row_starts if (row_starts.device == q.device and row_starts.dtype == torch.int32 and row_starts.is_contiguous()) else row_starts.to(device=q.device, dtype=torch.int32).contiguous()
    e_c = row_ends if (row_ends.device == q.device and row_ends.dtype == torch.int32 and row_ends.is_contiguous()) else row_ends.to(device=q.device, dtype=torch.int32).contiguous()
    ext.sm70_qsa_mqa_prefill(q_c, k_c, s_c, e_c, logits, float(score_scale))
    return logits


def sm70_cuda_qsa_mqa_prefill_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: float,
    topk: int = 512,
) -> torch.Tensor | None:
    """Fused Volta hmma.884 QSA MQA prefill + 100% exact bmax32-pruned Top-512."""
    if (
        topk != 512
        or os.environ.get("SGLANG_SM70_QSA_MQA_PREFILL_HMMA", "1") == "0"
        or os.environ.get("SGLANG_SM70_QSA_MQA_PREFILL_FP16", "1") == "0"
        or os.environ.get("SGLANG_SM70_QSA_MQA_PREFILL_BMAX_TOPK", "1") == "0"
    ):
        return None
    rows, keys = int(q.shape[0]), int(k.shape[0])
    if rows < 16 or keys < 24576:
        return None
    ext = _load_sm70_cuda_decode_ops()
    if ext is None or not hasattr(ext, "sm70_qsa_mqa_prefill_topk"):
        return None
    q_c = q if (q.dtype == torch.float16 and q.is_contiguous()) else q.to(torch.float16).contiguous()
    k2 = k[:, 0] if k.ndim == 3 else k
    k_c = k2 if (k2.dtype == torch.float16 and k2.is_contiguous()) else k2.to(torch.float16).contiguous()
    s_c = row_starts if (row_starts.device == q.device and row_starts.dtype == torch.int32 and row_starts.is_contiguous()) else row_starts.to(device=q.device, dtype=torch.int32).contiguous()
    e_c = row_ends if (row_ends.device == q.device and row_ends.dtype == torch.int32 and row_ends.is_contiguous()) else row_ends.to(device=q.device, dtype=torch.int32).contiguous()
    num_b32 = (keys + 31) >> 5
    need_logits = rows * keys
    # Round allocation up to 64 MiB buckets (32M FP16 elems) so growing chunks
    # (e.g. 400K->408K->416K) reuse cached allocator blocks with zero cudaMalloc stalls.
    if need_logits > (16 << 20):
        bkt = 32 << 20
        alloc_logits = ((need_logits + bkt - 1) // bkt) * bkt
        logits_f16 = torch.empty((alloc_logits,), dtype=torch.float16, device=q.device)[:need_logits].view(rows, keys)
    else:
        logits_f16 = torch.empty((rows, keys), dtype=torch.float16, device=q.device)
    need_bmax = rows * num_b32
    if need_bmax > (1 << 20):
        bbkt = 2 << 20
        alloc_bmax = ((need_bmax + bbkt - 1) // bbkt) * bbkt
        bmax32_f16 = torch.empty((alloc_bmax,), dtype=torch.float16, device=q.device)[:need_bmax].view(rows, num_b32)
    else:
        bmax32_f16 = torch.empty((rows, num_b32), dtype=torch.float16, device=q.device)
    out_indices = torch.empty((rows, 512), dtype=torch.int32, device=q.device)
    ext.sm70_qsa_mqa_prefill_topk(
        q_c, k_c, s_c, e_c, logits_f16, bmax32_f16, out_indices, float(score_scale)
    )
    del logits_f16, bmax32_f16
    return out_indices


def write_dflash_kv_stacked_prefix_valid(
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    k_ptrs: torch.Tensor,
    v_ptrs: torch.Tensor,
    loc_2d: torch.Tensor,
    commit_lens: torch.Tensor,
    dst_row_stride: int,
    store_e5m2: bool,
) -> bool:
    ext = _load_sm70_cuda_decode_ops()
    if ext is None or not hasattr(ext, "sm70_write_dflash_kv_stacked_prefix_valid"):
        return False
    ext.sm70_write_dflash_kv_stacked_prefix_valid(
        cache_k,
        cache_v,
        k_ptrs,
        v_ptrs,
        loc_2d,
        commit_lens,
        int(dst_row_stride),
        bool(store_e5m2),
    )
    return True
