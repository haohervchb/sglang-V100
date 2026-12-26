"""Native Volta (SM70) fused CUDA kernels for Muse-Glimmer-1.5-30B."""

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
_SM70_CACHE: dict[int, bool] = {}

# Pre-allocated CUDA-graph-safe scratch workspaces per device:
#   - Split-K decode attention workspace (covers up to B=64 * num_splits * 8 * 128 floats)
#   - Shared W8A16 prefill dequant buffer (9984 x 6656 FP16 = 132.9 MB max)
_ATTN_WS: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_DEQUANT_WS: dict[int, torch.Tensor] = {}
# Keep references to any superseded workspaces so pointers already baked into
# captured CUDA graphs can never be freed and recycled by the caching allocator.
_RETIRED_WS: list[object] = []


def is_sm70(device: Optional[torch.device] = None) -> bool:
    if not torch.cuda.is_available():
        return False
    idx = (
        device.index
        if (device is not None and device.index is not None)
        else torch.cuda.current_device()
    )
    cached = _SM70_CACHE.get(idx)
    if cached is not None:
        return cached
    ok = torch.cuda.get_device_capability(idx) == (7, 0)
    _SM70_CACHE[idx] = ok
    return ok


def load_ext():
    global _EXT, _EXT_FAILED
    if _EXT is not None:
        return _EXT
    if _EXT_FAILED:
        return None
    if os.environ.get("SGLANG_SM70_PREBUILD") != "1":
        if not is_sm70():
            return None
    src = Path(__file__).resolve().parent / "csrc" / "sm70_muse_glimmer.cu"
    env_dir = os.environ.get("SGLANG_SM70_MUSE_BUILD_DIR")
    if env_dir:
        build_dir = Path(env_dir)
    elif Path("/opt/sglang-v100-prebuilt/muse_glimmer").is_dir():
        build_dir = Path("/opt/sglang-v100-prebuilt/muse_glimmer")
    else:
        import tempfile

        home_cache = Path(os.path.expanduser("~/.cache/sglang-v100/sm70_muse_glimmer"))
        try:
            home_cache.mkdir(parents=True, exist_ok=True)
            build_dir = (
                home_cache
                if os.access(home_cache, os.W_OK)
                else Path(tempfile.gettempdir()) / "sglang-v100-cache" / "sm70_muse_glimmer"
            )
        except OSError:
            build_dir = (
                Path(tempfile.gettempdir()) / "sglang-v100-cache" / "sm70_muse_glimmer"
            )

    so_path = build_dir / "sm70_muse_glimmer_ops.so"
    if so_path.is_file() and (
        not src.is_file() or so_path.stat().st_mtime >= src.stat().st_mtime
    ):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "sm70_muse_glimmer_ops", str(so_path)
        )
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
                name="sm70_muse_glimmer_ops",
                sources=[str(src)],
                build_directory=str(build_dir),
                extra_cuda_cflags=[
                    "-O3",
                    "--use_fast_math",
                    "-gencode=arch=compute_70,code=sm_70",
                    "-std=c++17",
                ],
                extra_ldflags=["-lcublasLt"],
                verbose=False,
            )
    except Exception as exc:
        logger.warning("Failed to build SM70 Muse-Glimmer extension: %s", exc)
        _EXT_FAILED = True
        return None
    return _EXT


def ensure_workspaces(device: torch.device, max_dequant_elems: int = 9984 * 6656) -> None:
    """Pre-allocate persistent scratch outside CUDA Graph capture."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    # Cover both 1-token DECODE graphs (up to B=64+) and TARGET_VERIFY graphs
    # (up to B=32 * 16 * 3 = 1536 tiles) in one static allocation so later
    # graph captures never grow/reallocate _ATTN_WS after decode graphs bind it.
    max_tiles = 2048
    cur_ws = _ATTN_WS.get(idx)
    if cur_ws is None or cur_ws[0].shape[0] < max_tiles:
        if cur_ws is not None:
            _RETIRED_WS.append(cur_ws)
        _ATTN_WS[idx] = (
            torch.empty((max_tiles, 8, 128), dtype=torch.float32, device=device),
            torch.empty((max_tiles, 8), dtype=torch.float32, device=device),
            torch.empty((max_tiles, 8), dtype=torch.float32, device=device),
        )
    if max_dequant_elems > 0:
        cur = _DEQUANT_WS.get(idx)
        if cur is None or cur.numel() < max_dequant_elems:
            if cur is not None:
                _RETIRED_WS.append(cur)
            _DEQUANT_WS[idx] = torch.empty(
                (max_dequant_elems,), dtype=torch.float16, device=device
            )


def get_attn_ws(
    device: torch.device, batch_size: int, num_splits: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    needed = max(1, batch_size * num_splits)
    ws = _ATTN_WS.get(idx)
    if ws is None or ws[0].shape[0] < needed:
        if ws is not None:
            _RETIRED_WS.append(ws)
        alloc = max(2048, needed)
        ws = (
            torch.empty((alloc, 8, 128), dtype=torch.float32, device=device),
            torch.empty((alloc, 8), dtype=torch.float32, device=device),
            torch.empty((alloc, 8), dtype=torch.float32, device=device),
        )
        _ATTN_WS[idx] = ws
    return ws


def get_dequant_buf(device: torch.device, n: int, k: int) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    needed = n * k
    buf = _DEQUANT_WS.get(idx)
    if buf is None or buf.numel() < needed:
        if buf is not None:
            _RETIRED_WS.append(buf)
        buf = torch.empty((max(needed, 9984 * 6656),), dtype=torch.float16, device=device)
        _DEQUANT_WS[idx] = buf
    return buf[:needed].view(n, k)


def choose_decode_splits(batch_size: int, is_swa: bool) -> int:
    if is_swa:
        if batch_size <= 1:
            return 32
        if batch_size <= 2:
            return 16
        if batch_size <= 4:
            return 16
        if batch_size <= 8:
            return 10
        if batch_size <= 16:
            return 5
        if batch_size <= 32:
            return 2
        if batch_size <= 64:
            return 2
        return 1
    if batch_size <= 1:
        return 80
    if batch_size <= 2:
        return 32
    if batch_size <= 4:
        return 20
    if batch_size <= 8:
        return 10
    if batch_size <= 16:
        return 5
    if batch_size <= 32:
        return 2
    if batch_size <= 64:
        return 2
    return 1


def quantize_and_pack_w8a16(
    w_f16: torch.Tensor, interleave32_gate_up: bool = False
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Symmetric per-row INT8 stored as MMA-packed uint8 + FP16 row scales.

    When ``interleave32_gate_up=True``, input ``w_f16`` has shape ``[2*inter, K]``
    with gate in ``[:inter]`` and up in ``[inter:]``, and is reordered into
    32-row alternating blocks ``[gate[0:32], up[0:32], ...]`` so decode kernels
    can fuse ``silu(gate) * up`` in registers with zero intermediate HBM write.
    """
    ext = load_ext()
    assert ext is not None, "sm70_muse_glimmer extension unavailable"
    w = w_f16
    if interleave32_gate_up:
        n2, k = w.shape
        inter = n2 // 2
        assert inter % 32 == 0
        g = w[:inter].view(inter // 32, 32, k)
        u = w[inter:].view(inter // 32, 32, k)
        w = torch.stack([g, u], dim=1).reshape(n2, k).contiguous()
    w_f32 = w.float()
    amax = w_f32.abs().amax(dim=1).clamp(min=1e-6)
    scales = (amax / 127.0).to(torch.float16).contiguous()
    q = torch.clamp(torch.round(w_f32 / scales.float().unsqueeze(1)), -127, 127)
    w_u8 = (q.to(torch.int32) + 128).to(torch.uint8).contiguous()
    w_pack = ext.pack_w8_mma(w_u8)
    return w_pack, scales, int(w.shape[0])


def interleave32_fp16_gate_up(w_f16: torch.Tensor) -> torch.Tensor:
    """Reorder FP16 [gate; up] into 32-row alternating [g32, u32, ...] blocks."""
    n2, k = w_f16.shape
    inter = n2 // 2
    assert inter % 32 == 0
    g = w_f16[:inter].view(inter // 32, 32, k)
    u = w_f16[inter:].view(inter // 32, 32, k)
    return torch.stack([g, u], dim=1).reshape(n2, k).contiguous()


_DP_REGISTERED: set[int] = set()
_DP_DUMMY: dict[int, torch.Tensor] = {}


def ensure_nv2_direct_push(device: torch.device) -> bool:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx in _DP_REGISTERED:
        return True
    ext = load_ext()
    if ext is None:
        return False
    try:
        from sglang.jit_kernel import sm70_nv2_p2p as nv2
        if not nv2.is_initialized():
            return False
        s_p, p1, p2, p3, ep, stride = nv2.get_push_epilogue_ptrs()
        ext.set_nv2_push_ptrs(idx, s_p, p1, p2, p3, ep, stride)
        _DP_DUMMY[idx] = torch.empty((0,), dtype=torch.float16, device=device)
        _DP_REGISTERED.add(idx)
        return True
    except Exception:
        return False


def fp16_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    fuse_silu_mul: bool = False,
    direct_push: bool = False,
) -> Optional[torch.Tensor]:
    m = x.shape[0]
    n_w = w.shape[0]
    n_out = (n_w // 2) if fuse_silu_mul else n_w
    ext = load_ext()
    if direct_push and not fuse_silu_mul and ext is not None and (m <= 16 or (33 <= m <= 64)) and (x.shape[1] % 64 == 0):
        idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
        dummy = _DP_DUMMY.get(idx)
        if dummy is None:
            dummy = torch.empty((0,), dtype=torch.float16, device=x.device)
            _DP_DUMMY[idx] = dummy
        ext.fp16_decode_linear(x, w, dummy, False, True)
        return None
    if out is None:
        out = torch.empty((m, n_out), dtype=torch.float16, device=x.device)
    if ext is not None and (m <= 16 or (33 <= m <= 64)) and (x.shape[1] % 64 == 0):
        ext.fp16_decode_linear(x, w, out, bool(fuse_silu_mul), False)
        return out
    if not fuse_silu_mul:
        torch.mm(x, w.t(), out=out)
        return out
    tmp = torch.mm(x, w.t())
    ext.silu_mul_interleaved32_f16(tmp, out)
    return out


def w8a16_linear(
    x: torch.Tensor,
    w_pack: torch.Tensor,
    scales: torch.Tensor,
    n_w: int,
    out: Optional[torch.Tensor] = None,
    fuse_silu_mul: bool = False,
    direct_push: bool = False,
) -> Optional[torch.Tensor]:
    m, k = x.shape
    n_out = (n_w // 2) if fuse_silu_mul else n_w
    ext = load_ext()
    if direct_push and not fuse_silu_mul and m <= 64:
        idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
        dummy = _DP_DUMMY.get(idx)
        if dummy is None:
            dummy = torch.empty((0,), dtype=torch.float16, device=x.device)
            _DP_DUMMY[idx] = dummy
        ext.w8a16_decode_linear(x, w_pack, scales, dummy, int(n_w), False, True)
        return None
    if out is None:
        out = torch.empty((m, n_out), dtype=torch.float16, device=x.device)
    if m <= 192:
        ext.w8a16_decode_linear(x, w_pack, scales, out, int(n_w), bool(fuse_silu_mul), False)
        return out
    # Transposed [K, N] W8 dequant + cuBLASLt(OP_N, OP_N) 256x128 s884gemm (~108 TFLOPs on V100!)
    use_nn = (n_w & 31) == 0 and (k & 15) == 0 and x.is_contiguous()
    # Chunk large matrices (e.g. 50512-row lm_head at m>64) through pre-allocated 133 MB _DEQUANT_WS.
    if not fuse_silu_mul and n_w * k > 9984 * 6656:
        chunk_rows = 8192  # 256 tiles -> 109 MB <= 133 MB _DEQUANT_WS
        for r0 in range(0, n_w, chunk_rows):
            r1 = min(r0 + chunk_rows, n_w)
            nc = r1 - r0
            if use_nn and (nc & 31) == 0:
                w_kn = get_dequant_buf(x.device, k, nc)
                ext.dequant_packed_u8_kn(w_pack, scales, w_kn, r0, nc)
                ext.cublaslt_matmul_nn_f16(x, w_kn, out[:, r0:r1])
            else:
                t0 = r0 // 32
                t1 = (r1 + 31) // 32
                w_f16 = get_dequant_buf(x.device, nc, k)
                ext.dequant_packed_u8(w_pack[t0:t1], scales[r0:r1], w_f16)
                torch.mm(x, w_f16.t(), out=out[:, r0:r1])
        return out
    if use_nn:
        w_kn = get_dequant_buf(x.device, k, n_w)
        ext.dequant_packed_u8_kn(w_pack, scales, w_kn, 0, n_w)
        if not fuse_silu_mul:
            ext.cublaslt_matmul_nn_f16(x, w_kn, out)
            return out
        if m <= 2048:
            tmp = torch.empty((m, n_w), dtype=torch.float16, device=x.device)
            ext.cublaslt_matmul_nn_f16(x, w_kn, tmp)
            ext.silu_mul_interleaved32_f16(tmp, out)
            return out
        # Strip-mine M in 2048-row slices so 4K/8K prefill peaks at ~39 MiB instead of 156+ MiB.
        tmp = torch.empty((2048, n_w), dtype=torch.float16, device=x.device)
        for m0 in range(0, m, 2048):
            m1 = min(m0 + 2048, m)
            cur = tmp[: m1 - m0]
            ext.cublaslt_matmul_nn_f16(x[m0:m1], w_kn, cur)
            ext.silu_mul_interleaved32_f16(cur, out[m0:m1])
        return out
    w_f16 = get_dequant_buf(x.device, n_w, k)
    ext.dequant_packed_u8(w_pack, scales, w_f16)
    if not fuse_silu_mul:
        torch.mm(x, w_f16.t(), out=out)
        return out
    if m <= 2048:
        tmp = torch.mm(x, w_f16.t())
        ext.silu_mul_interleaved32_f16(tmp, out)
        return out
    for m0 in range(0, m, 2048):
        m1 = min(m0 + 2048, m)
        tmp = torch.mm(x[m0:m1], w_f16.t())
        ext.silu_mul_interleaved32_f16(tmp, out[m0:m1])
    return out


def embed_norm_input_ln(
    residual: torch.Tensor,
    hidden_out: Optional[torch.Tensor],
    input_ln_w: Optional[torch.Tensor],
    do_embed_norm: bool = True,
    eps: float = 1e-5,
) -> None:
    ext = load_ext()
    ext.embed_norm_input_ln_f16(residual, hidden_out, input_ln_w, bool(do_embed_norm), float(eps))


def sandwich_norm(
    x_in: torch.Tensor,
    residual: torch.Tensor,
    hidden_out: torch.Tensor,
    post_w: torch.Tensor,
    next_w: torch.Tensor,
    post_eps: float = 1e-8,
    next_eps: float = 1e-5,
    next_gemma: bool = True,
) -> None:
    ext = load_ext()
    ext.sandwich_norm_f16(
        x_in,
        residual,
        hidden_out,
        post_w,
        next_w,
        float(post_eps),
        float(next_eps),
        bool(next_gemma),
    )


def qk_norm_rope_kv_write_strided(
    qkvg: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out_cache_loc: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    full_to_swa_map: Optional[torch.Tensor],
    num_q_heads: int,
    num_kv_heads: int,
    use_rope: bool,
    kv_is_fp8: bool,
    eps: float = 1e-5,
) -> None:
    ext = load_ext()
    ext.qk_norm_rope_kv_write_strided(
        qkvg,
        q_out,
        k_cache,
        v_cache,
        out_cache_loc,
        positions,
        cos_sin_cache,
        full_to_swa_map,
        int(num_q_heads),
        int(num_kv_heads),
        bool(use_rope),
        bool(kv_is_fp8),
        float(eps),
    )


def paged_decode_gated_attn(
    q: torch.Tensor,
    qkvg: torch.Tensor,
    out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    full_to_swa_map: Optional[torch.Tensor],
    sliding_window: int,
    softmax_scale: float,
    kv_is_fp8: bool,
) -> None:
    ext = load_ext()
    b = int(q.shape[0])
    num_splits = choose_decode_splits(b, is_swa=(sliding_window > 0))
    split_o, split_m, split_l = get_attn_ws(q.device, b, num_splits)
    ext.paged_decode_gated_attn(
        q,
        qkvg,
        out,
        k_cache,
        v_cache,
        req_to_token,
        req_pool_indices,
        seq_lens,
        full_to_swa_map,
        split_o,
        split_m,
        split_l,
        int(num_splits),
        int(sliding_window),
        float(softmax_scale),
        bool(kv_is_fp8),
    )


def sigmoid_mul_strided(attn_out: torch.Tensor, qkvg: torch.Tensor) -> None:
    ext = load_ext()
    ext.sigmoid_mul_strided_f16(attn_out, qkvg)


def can_direct_push(m: int, is_w8a16: bool) -> bool:
    if m < 1 or m > 64:
        return False
    if is_w8a16:
        return True
    return m <= 16 or (33 <= m <= 64)


def choose_verify_splits(total_rows: int, is_swa: bool) -> int:
    # HMMA Flash-Verify launches B*2*splits CTAs (1 CTA = 8 queries x 8 Q heads = 64 rows).
    if total_rows <= 16:
        return 16 if is_swa else 40
    if total_rows <= 32:
        return 8 if is_swa else 20
    if total_rows <= 64:
        return 4 if is_swa else 10
    if total_rows <= 128:
        return 2 if is_swa else 5
    return 1 if is_swa else 3


def paged_verify_gated_attn(
    q: torch.Tensor,
    qkvg: torch.Tensor,
    out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    prefix_lens: torch.Tensor,
    out_cache_loc: torch.Tensor,
    full_to_swa_map: Optional[torch.Tensor],
    q_len: int,
    sliding_window: int,
    softmax_scale: float,
    kv_is_fp8: bool,
) -> None:
    ext = load_ext()
    total_rows = int(q.shape[0])
    num_splits = choose_verify_splits(total_rows, is_swa=(sliding_window > 0))
    split_o, split_m, split_l = get_attn_ws(
        q.device, total_rows if num_splits > 1 else 1, max(1, num_splits)
    )
    if req_pool_indices.dtype != torch.int64:
        req_pool_indices = req_pool_indices.to(torch.int64)
    if prefix_lens.dtype != torch.int32:
        prefix_lens = prefix_lens.to(torch.int32)
    if out_cache_loc.dtype != torch.int64:
        out_cache_loc = out_cache_loc.to(torch.int64)
    ext.paged_verify_gated_attn(
        q,
        qkvg,
        out,
        k_cache,
        v_cache,
        req_to_token,
        req_pool_indices,
        prefix_lens,
        out_cache_loc,
        full_to_swa_map,
        split_o,
        split_m,
        split_l,
        int(q_len),
        int(num_splits),
        int(sliding_window),
        float(softmax_scale),
        bool(kv_is_fp8),
    )


_DRAFT_ATTN_WS: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_draft_attn_ws(
    device: torch.device, tokens: int, heads: int, splits: int, d: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    need_o = tokens * heads * splits * d
    need_ml = tokens * heads * splits * 2
    buf = _DRAFT_ATTN_WS.get(idx)
    if buf is None or buf[0].numel() < need_o or buf[1].numel() < need_ml:
        if buf is not None:
            _RETIRED_WS.append(buf)
        cap_o = max(need_o, 1024 * 8 * 20 * 128)
        cap_ml = max(need_ml, 1024 * 8 * 20 * 2)
        buf = (
            torch.empty((cap_o,), dtype=torch.float32, device=device),
            torch.empty((cap_ml,), dtype=torch.float32, device=device),
        )
        _DRAFT_ATTN_WS[idx] = buf
    return (
        buf[0][:need_o].view(tokens, heads, splits, d),
        buf[1][:need_ml].view(tokens, heads, splits, 2),
    )


def dflash_draft_attention_sm70(
    q: torch.Tensor,
    k_ext: torch.Tensor,
    v_ext: torch.Tensor,
    o_out: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    max_ext_len: int,
    sm_scale: float,
    *,
    window: int = -1,
    is_causal: bool = False,
    out_scale: float = 1.0,
) -> bool:
    ext = load_ext()
    if ext is None or not hasattr(ext, "dflash_draft_attn"):
        return False
    tokens, heads, d = q.shape
    if tokens == 0:
        return True
    kv_heads = int(k_buf.shape[1])
    if (
        d != 128
        or kv_heads <= 0
        or (heads % kv_heads) != 0
        or (heads // kv_heads) > 4
        or max_ext_len <= 0
        or max_ext_len > 32
        or q.dtype != torch.float16
        or k_buf.dtype != torch.float16
    ):
        return False
    batch_sz = int(qo_indptr.shape[0]) - 1
    q_tiles = (max_ext_len + 7) // 8
    bkq = max(1, batch_sz * kv_heads * q_tiles)
    if bkq <= 4:
        splits = 20
    elif bkq <= 8:
        splits = 10
    elif bkq <= 16:
        splits = 6
    elif bkq <= 32:
        splits = 4
    else:
        splits = 2
    k_ext_3d = k_ext if k_ext.ndim == 3 else k_ext.view(tokens, kv_heads, d)
    v_ext_3d = v_ext if v_ext.ndim == 3 else v_ext.view(tokens, kv_heads, d)
    ws_o, ws_ml = _get_draft_attn_ws(q.device, tokens, heads, splits, d)
    ext.dflash_draft_attn(
        q,
        k_ext_3d,
        v_ext_3d,
        k_buf,
        v_buf,
        qo_indptr,
        kv_indptr,
        kv_indices,
        ws_o,
        ws_ml,
        o_out,
        int(max_ext_len),
        float(sm_scale),
        int(window),
        bool(is_causal),
        float(out_scale),
    )
    return True


_PREFILL_ATTN_WS: dict[int, torch.Tensor] = {}


def _get_prefill_attn_ws(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _PREFILL_ATTN_WS.get(idx)
    if ws is None:
        # 32 MiB FP32 split-K workspace for direct-paged prefill attention.
        ws = torch.empty((8 * 1024 * 1024,), dtype=torch.float32, device=device)
        _PREFILL_ATTN_WS[idx] = ws
    return ws


def paged_prefill_gated_attn_d128(
    q: torch.Tensor,
    qkvg: Optional[torch.Tensor],
    out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    r2t_row: torch.Tensor,
    full_to_swa_map: Optional[torch.Tensor],
    q_len: int,
    kv_len: int,
    sliding_window: int,
    softmax_scale: float,
) -> None:
    ext = load_ext()
    ws = _get_prefill_attn_ws(q.device)
    ext.paged_prefill_gated_attn_d128(
        q,
        qkvg,
        out,
        k_cache,
        v_cache,
        r2t_row,
        full_to_swa_map,
        ws,
        int(q_len),
        int(kv_len),
        int(sliding_window),
        float(softmax_scale),
    )
