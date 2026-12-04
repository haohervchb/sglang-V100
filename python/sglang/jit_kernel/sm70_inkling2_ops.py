"""Native Volta (SM70) CUDA C++ & Triton Kernels for ThinkingMachines Inkling-2."""

from __future__ import annotations

import fcntl
import logging
import math
import os
from pathlib import Path
from typing import Optional

import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load
from triton.language.extra import libdevice

logger = logging.getLogger(__name__)

_EXT = None
_EXT_FAILED = False
LOG2E = 1.4426950408889634
LOG2E_C = tl.constexpr(LOG2E)


def _load_ext():
    global _EXT, _EXT_FAILED
    if _EXT is not None:
        return _EXT
    if _EXT_FAILED:
        return None
    prebuild = os.environ.get("SGLANG_SM70_PREBUILD", "0") == "1"
    if not prebuild:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
            return None
    src = Path(__file__).resolve().parent / "csrc" / "sm70_inkling2_ops.cu"
    default_dir = "/opt/sglang-v100-prebuilt/inkling2"
    if not os.path.isdir(default_dir):
        default_dir = os.path.expanduser("~/.cache/sglang-v100/sm70_inkling2_ops")
    build_dir = Path(os.environ.get("SGLANG_SM70_INKLING2_BUILD_DIR", default_dir))
    so_path = build_dir / "sm70_inkling2_ops_ext.so"
    if so_path.is_file() and (not src.is_file() or so_path.stat().st_mtime >= src.stat().st_mtime):
        import importlib.util
        spec = importlib.util.spec_from_file_location("sm70_inkling2_ops_ext", str(so_path))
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
                name="sm70_inkling2_ops_ext",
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
        logger.warning("Failed to build sm70_inkling2_ops_ext: %s", exc)
        _EXT_FAILED = True
        return None
    return _EXT


# ============================================================================
# 1. RMSNorm & QK L2 Clip (SM70 Triton, FP32 internal math, FP16/FP32 output)
# ============================================================================
@triton.jit
def _rms_norm_kernel(
    X,
    W,
    PW,
    Y,
    stride_x,
    stride_y,
    N,
    eps,
    HAS_W: tl.constexpr,
    HAS_PW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    u = tl.load(X + row * stride_x + cols, mask, other=0.0).to(tl.float32)
    if HAS_PW:
        u = u * tl.load(PW + cols, mask, other=0.0).to(tl.float32)
    inv = tl.math.rsqrt(tl.sum(u * u, 0) / N + eps)
    y = u * inv
    if HAS_W:
        y = y * tl.load(W + cols, mask, other=0.0).to(tl.float32)
    tl.store(Y + row * stride_y + cols, y.to(Y.dtype.element_ty), mask)


def rms_norm(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    *,
    pre_weight: Optional[torch.Tensor] = None,
    output_dtype: Optional[torch.dtype] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    width = x.shape[-1]
    rows = x.reshape(-1, width)
    if rows.stride(-1) != 1:
        rows = rows.contiguous()
    y = out if out is not None else x.new_empty(x.shape, dtype=output_dtype or x.dtype)
    y_rows = y.view(-1, width)
    if rows.shape[0]:
        block = triton.next_power_of_2(width)
        _rms_norm_kernel[(rows.shape[0],)](
            rows,
            weight,
            pre_weight,
            y_rows,
            rows.stride(0),
            y_rows.stride(0),
            width,
            eps,
            weight is not None,
            pre_weight is not None,
            block,
            num_warps=min(8, max(1, block // 512)),
        )
    return y


@triton.jit
def _l2_clip_kernel(
    X,
    S,
    T,
    Y,
    stride_x,
    threshold,
    eps,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    HEADS_P: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_T: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    heads = tl.arange(0, HEADS_P)
    d = tl.arange(0, D)
    mask = (heads < HEADS)[:, None]
    offs = heads[:, None] * D + d[None, :]
    u = tl.load(X + row * stride_x + offs, mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        u = u * tl.load(S + offs, mask, other=0.0).to(tl.float32)
    norm = tl.sqrt(tl.sum(u * u, 1))
    y = u * tl.minimum(threshold / (norm + eps), 1.0)[:, None]
    if HAS_T:
        y = y.to(Y.dtype.element_ty).to(tl.float32) * tl.load(T + row).to(tl.float32)
    tl.store(Y + row * HEADS * D + offs, y.to(Y.dtype.element_ty), mask)


def l2_clip(
    x: torch.Tensor,
    threshold: float,
    eps: float,
    *,
    scale: Optional[torch.Tensor] = None,
    output_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    tokens, heads, d = x.shape
    if x.stride(2) != 1 or x.stride(1) != d:
        x = x.contiguous()
    y = torch.empty((tokens, heads, d), dtype=x.dtype, device=x.device)
    if tokens:
        _l2_clip_kernel[(tokens,)](
            x,
            scale,
            output_scale,
            y,
            x.stride(0),
            threshold,
            eps,
            heads,
            d,
            triton.next_power_of_2(heads),
            scale is not None,
            output_scale is not None,
            num_warps=4,
        )
    return y


# ============================================================================
# 2. Block Attention Residual (Fused with optional RMSNorm, deadlock-free 1-CTA/row)
# ============================================================================
@triton.jit
def _attn_res_1cta_kernel(
    Sources,     # [N, tokens, H] FP32
    Queries,     # [Q, H] FP32 (already scaled by H**-0.5)
    Out,         # [Q, tokens, H] FP32 or FP16
    NormW,       # [Q, H] FP16/FP32 or dummy
    tokens,
    norm_eps,
    H: tl.constexpr,
    N: tl.constexpr,
    NP: tl.constexpr,
    Q: tl.constexpr,
    QP: tl.constexpr,
    NORMALIZE: tl.constexpr,
    DO_NORM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < H
    qs = tl.arange(0, QP)
    q_mask = qs < Q
    ns = tl.arange(0, NP)

    logits = tl.full((QP, NP), float("-inf"), tl.float32)
    invs = tl.zeros((NP,), tl.float32)

    for n in tl.static_range(N):
        v = tl.load(Sources + (n * tokens + row) * H + cols, mask, other=0.0).to(tl.float32)
        ss = tl.sum(v * v, 0)
        inv = tl.math.rsqrt(ss / H + 1e-6)
        qv = tl.load(
            Queries + qs[:, None] * H + cols[None, :],
            q_mask[:, None] & mask[None, :],
            other=0.0,
        ).to(tl.float32)
        dots = tl.sum(qv * v[None, :], 1)
        logits = tl.where(ns[None, :] == n, (dots * inv)[:, None], logits)
        invs = tl.where(ns == n, inv, invs)

    probs = tl.exp(logits - tl.max(logits, 1)[:, None])
    probs = probs / tl.sum(probs, 1)[:, None]

    acc = tl.zeros((QP, BLOCK), tl.float32)
    for n in tl.static_range(N):
        v = tl.load(Sources + (n * tokens + row) * H + cols, mask, other=0.0).to(tl.float32)
        if NORMALIZE:
            inv_n = tl.sum(tl.where(ns == n, invs, 0.0), 0)
            v = v * inv_n
        p_n = tl.sum(tl.where(ns[None, :] == n, probs, 0.0), 1)
        acc += p_n[:, None] * v[None, :]

    m2 = q_mask[:, None] & mask[None, :]
    offs = (qs[:, None] * tokens + row) * H + cols[None, :]
    if DO_NORM:
        norm_ss = tl.sum(tl.where(mask[None, :], acc * acc, 0.0), 1)
        norm_inv = tl.math.rsqrt(norm_ss / H + norm_eps)
        w = tl.load(NormW + qs[:, None] * H + cols[None, :], m2, other=0.0).to(tl.float32)
        y = acc * norm_inv[:, None] * w
        tl.store(Out + offs, y.to(Out.dtype.element_ty), m2)
    else:
        tl.store(Out + offs, acc.to(Out.dtype.element_ty), m2)


def finalize_layer(
    partial: torch.Tensor,
    attn_out: torch.Tensor,
    mlp_out: torch.Tensor,
    is_boundary: bool,
) -> torch.Tensor:
    ext = _load_ext()
    if (
        ext is not None
        and partial.is_cuda
        and partial.dtype == torch.float32
        and attn_out.dtype == torch.float16
        and mlp_out.dtype == torch.float16
        and partial.is_contiguous()
        and attn_out.is_contiguous()
        and mlp_out.is_contiguous()
        and partial.numel() % 8 == 0
    ):
        if is_boundary:
            out = torch.empty_like(partial)
            ext.finalize_layer(out, attn_out, mlp_out, False)
            return out
        ext.finalize_layer(partial, attn_out, mlp_out, True)
        return partial
    delta = attn_out.float() + mlp_out.float()
    return delta if is_boundary else (partial + delta)


def qkvr_norm_clip(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    r: torch.Tensor,
    q_scale: torch.Tensor,
    r_scale: torch.Tensor,
    tau: Optional[torch.Tensor],
    nh: int,
    nkv: int,
    qk_thresh: float,
    rel_thresh: float,
    eps: float,
    do_v_norm: bool,
    *,
    k_buf: Optional[torch.Tensor] = None,
    v_buf: Optional[torch.Tensor] = None,
    cache_loc: Optional[torch.Tensor] = None,
    k_inv_scale: float = 1.0,
    v_inv_scale: float = 1.0,
    write_dense_kv: bool = True,
    k_sw: Optional[torch.Tensor] = None,
    k_scache: Optional[torch.Tensor] = None,
    v_sw: Optional[torch.Tensor] = None,
    v_scache: Optional[torch.Tensor] = None,
    req_slots: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
    tokens = q.shape[0]
    q_out = torch.empty((tokens, nh, 128), dtype=q.dtype, device=q.device)
    k_out = torch.empty((tokens, nkv, 128), dtype=k.dtype, device=k.device) if write_dense_kv else None
    v_out = torch.empty((tokens, nkv, 128), dtype=v.dtype, device=v.device) if write_dense_kv else None
    r_out = torch.empty((tokens, nh, 16), dtype=r.dtype, device=r.device)
    if tokens == 0:
        return q_out, k_out, v_out, r_out
    ext = _load_ext()
    if (
        ext is not None
        and q.dtype == torch.float16
        and q.stride(-1) == 1
        and k.stride(-1) == 1
        and v.stride(-1) == 1
        and r.stride(-1) == 1
    ):
        kb = k_buf.view(-1, nkv, 128) if k_buf is not None else None
        vb = v_buf.view(-1, nkv, 128) if v_buf is not None else None
        ext.qkvr_norm_clip(
            q, k, v, r, q_scale, r_scale, tau,
            q_out, k_out, v_out, r_out,
            kb, vb, cache_loc, float(k_inv_scale), float(v_inv_scale),
            nh, nkv, float(qk_thresh), float(rel_thresh), float(eps), bool(do_v_norm),
            k_sw, k_scache, v_sw, v_scache, req_slots,
        )
        return q_out, k_out, v_out, r_out
    q_out = l2_clip(q.reshape(tokens, nh, 128), qk_thresh, eps, scale=q_scale, output_scale=tau)
    k_out = l2_clip(k.reshape(tokens, nkv, 128), qk_thresh, eps)
    v_3d = v.reshape(tokens, nkv, 128)
    v_out = rms_norm(v_3d, None, eps) if do_v_norm else v_3d.contiguous()
    r_out = l2_clip(r.reshape(tokens, nh, 16), rel_thresh, eps, scale=r_scale, output_scale=tau)
    return q_out, k_out, v_out, r_out


def block_attn_res(
    blocks: list[torch.Tensor],
    partial: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    scaled_queries: torch.Tensor,
    *,
    normalize_values: bool = True,
    norm_weights: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Computes [Q, tokens, H] block attention residual (and optional fused RMSNorm)."""
    ext = _load_ext()
    n_src = len(blocks) + 1
    if ext is not None and 1 <= n_src <= 8:
        if isinstance(partial, tuple):
            p_base, p_add = partial
        else:
            p_base, p_add = partial, None
        hidden = p_base.shape[-1]
        q2d = scaled_queries.reshape(-1, hidden)
        n_q = q2d.shape[0]
        if (
            hidden == 2304
            and n_q in (1, 3)
            and p_base.is_cuda
            and (
                (p_base.dtype == torch.float32 and (p_add is None or (p_add.dtype == torch.float16 and p_add.is_cuda)))
                or (p_base.dtype == torch.float16 and p_add is None)
            )
            and (norm_weights is None or norm_weights.dtype == torch.float16)
        ):
            srcs = [
                b if (b.dtype in (torch.float32, torch.float16) and b.is_contiguous()) else (
                    b.contiguous() if b.dtype == torch.float16 else b.float().contiguous()
                )
                for b in blocks
            ]
            srcs.append(p_base if p_base.is_contiguous() else p_base.contiguous())
            add_h = (p_add if p_add.is_contiguous() else p_add.contiguous()) if p_add is not None else None
            q2d_c = q2d if (q2d.dtype == torch.float32 and q2d.is_contiguous()) else q2d.float().contiguous()
            nw_c = norm_weights.reshape(n_q, hidden).contiguous() if norm_weights is not None else None
            out_fp16 = (out_dtype == torch.float16) if norm_weights is not None else (out_dtype == torch.float16)
            return ext.block_attn_res(srcs, add_h, q2d_c, nw_c, bool(normalize_values), float(norm_eps), bool(out_fp16))
    last = partial[0] + partial[1] if isinstance(partial, tuple) else partial
    src_list = [*blocks, last]
    sources = torch.stack([s.float().contiguous() for s in src_list], dim=0)
    n_src, tokens, hidden = sources.shape
    q2d = scaled_queries.reshape(-1, hidden).contiguous()
    n_q = q2d.shape[0]
    do_norm = norm_weights is not None
    target_dtype = out_dtype if do_norm else torch.float32
    out = torch.empty((n_q, tokens, hidden), dtype=target_dtype, device=sources.device)
    if tokens == 0:
        return out
    nw = norm_weights.reshape(n_q, hidden).contiguous() if do_norm else q2d
    block = triton.next_power_of_2(hidden)
    _attn_res_1cta_kernel[(tokens,)](
        sources,
        q2d,
        out,
        nw,
        tokens,
        norm_eps,
        hidden,
        n_src,
        triton.next_power_of_2(n_src),
        n_q,
        triton.next_power_of_2(n_q),
        normalize_values,
        do_norm,
        block,
        num_warps=8,
    )
    return out


@triton.jit
def _msg_ctrl_prep_sm70(
    Dest,
    Msg,
    Pair,
    T,
    EPS: tl.constexpr,
    H: tl.constexpr,
    DEST_BCAST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    k = pid // T
    t = pid % T
    dk = 0 if DEST_BCAST else k
    cols = tl.arange(0, BLOCK)
    mask = cols < H
    d = tl.load(Dest + (dk * T + t) * H + cols, mask, other=0.0).to(tl.float32)
    m = tl.load(Msg + (k * T + t) * H + cols, mask, other=0.0).to(tl.float32)
    d_inv = tl.math.rsqrt(tl.sum(d * d, 0) / H + EPS)
    m_inv = tl.math.rsqrt(tl.sum(m * m, 0) / H + EPS)
    out_base = Pair + (k * T + t) * (2 * H)
    tl.store(out_base + cols, (d * d_inv).to(Pair.dtype.element_ty), mask)
    tl.store(out_base + H + cols, (m * m_inv).to(Pair.dtype.element_ty), mask)


@triton.jit
def _msg_ctrl_epilogue_sm70(
    Dest,
    Msg,
    GRaw,
    FRaw,
    NormW,
    Out,
    T,
    NORM_EPS: tl.constexpr,
    H: tl.constexpr,
    DEST_BCAST: tl.constexpr,
    DO_NORM: tl.constexpr,
    NORM_BCAST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    k = pid // T
    t = pid % T
    dk = 0 if DEST_BCAST else k
    cols = tl.arange(0, BLOCK)
    mask = cols < H
    d = tl.load(Dest + (dk * T + t) * H + cols, mask, other=0.0).to(tl.float32)
    m = tl.load(Msg + (k * T + t) * H + cols, mask, other=0.0).to(tl.float32)
    g = libdevice.tanh(tl.load(GRaw + (k * T + t) * H + cols, mask, other=0.0).to(tl.float32))
    f = libdevice.tanh(tl.load(FRaw + (k * T + t) * H + cols, mask, other=0.0).to(tl.float32))
    mixed = (1.0 - f) * d + g * m
    if DO_NORM:
        nk = 0 if NORM_BCAST else k
        inv_rms = tl.math.rsqrt(tl.sum(mixed * mixed, 0) / H + NORM_EPS)
        nw = tl.load(NormW + nk * H + cols, mask, other=0.0).to(tl.float32)
        mixed = mixed * inv_rms * nw
    tl.store(Out + (k * T + t) * H + cols, mixed.to(Out.dtype.element_ty), mask)


_ROUTER_LOGITS_WS: dict[int, torch.Tensor] = {}
_W8_DQ_WS: dict[int, torch.Tensor] = {}
_MSG_CTRL_PART_WS: dict[int, torch.Tensor] = {}


def quantize_w8_u8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ext = _load_ext()
    wc = w if (w.dtype == torch.float16 and w.is_contiguous()) else w.to(torch.float16).contiguous()
    if ext is not None and wc.is_cuda:
        return ext.quantize_w8_u8(wc)
    wf = wc.float()
    amax = wf.abs().amax(dim=-1).clamp(min=1e-8)
    scale = (amax / 127.0).to(torch.float16)
    q = torch.clamp(torch.round(wf / scale.float().unsqueeze(-1)), -127, 127).to(torch.int16) + 128
    return q.to(torch.uint8).contiguous(), scale.contiguous()


def dequant_u8_to_f16(w_u8: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    ext = _load_ext()
    wc = w_u8 if w_u8.is_contiguous() else w_u8.contiguous()
    sc = w_scale if w_scale.is_contiguous() else w_scale.contiguous()
    if ext is not None and wc.is_cuda:
        numel = wc.numel()
        dev_idx = wc.device.index or 0
        ws = _W8_DQ_WS.get(dev_idx)
        if ws is None or ws.numel() < numel:
            with torch.inference_mode(False):
                ws = torch.empty(max(numel, 2304 * 4608), dtype=torch.float16, device=wc.device)
            _W8_DQ_WS[dev_idx] = ws
        out = ws[:numel].view(wc.shape)
        ext.dequant_u8_to_f16(wc, sc, out)
        return out
    return ((wc.float() - 128.0) * sc.float().unsqueeze(-1)).to(torch.float16)


def dense_fp16(
    x_q: torch.Tensor,
    w: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    x_k: Optional[torch.Tensor] = None,
    x_v: Optional[torch.Tensor] = None,
    sk: int = 0,
    skv: int = 0,
    w_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    ext = _load_ext()
    if ext is None:
        wf = dequant_u8_to_f16(w, w_scale) if (w.dtype == torch.uint8 and w_scale is not None) else w
        if x_k is not None and x_v is not None:
            k = torch.nn.functional.linear(x_k, wf[:sk], None if bias is None else bias[:sk])
            v = torch.nn.functional.linear(x_v, wf[sk:skv], None if bias is None else bias[sk:skv])
            q = torch.nn.functional.linear(x_q, wf[skv:], None if bias is None else bias[skv:])
            return torch.cat((k, v, q), dim=-1)
        return torch.nn.functional.linear(x_q, wf, bias)
    xq = x_q if x_q.is_contiguous() else x_q.contiguous()
    xk = (x_k if x_k.is_contiguous() else x_k.contiguous()) if x_k is not None else None
    xv = (x_v if x_v.is_contiguous() else x_v.contiguous()) if x_v is not None else None
    wc = w if w.is_contiguous() else w.contiguous()
    ws = (w_scale if w_scale.is_contiguous() else w_scale.contiguous()) if w_scale is not None else None
    bc = (bias if bias.is_contiguous() else bias.contiguous()) if bias is not None else None
    out_shape = (*xq.shape[:-1], wc.shape[-2])
    out = torch.empty(out_shape, dtype=xq.dtype, device=xq.device)
    ext.dense_fp16(xq, xk, xv, wc, ws, bc, out, int(sk), int(skv))
    return out


def router_topk8_sm70(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: Optional[torch.Tensor],
    topk: int,
    route_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    M = x.shape[0]
    E = w.shape[0]
    weights = torch.empty((M, topk), dtype=torch.float32, device=x.device)
    ids = torch.empty((M, topk), dtype=torch.int32, device=x.device)
    if M == 0:
        return weights, ids
    ext = _load_ext()
    if ext is not None and M <= 16 and x.dtype == torch.float16 and w.dtype == torch.float16 and (w.shape[1] % 8 == 0):
        dev_idx = x.device.index or 0
        need_rows = 9 * M
        ws = _ROUTER_LOGITS_WS.get(dev_idx)
        if ws is None or ws.shape[0] < need_rows or ws.shape[1] < E:
            with torch.inference_mode(False):
                ws = torch.empty((max(need_rows, 9 * 32), E), dtype=torch.float32, device=x.device)
            _ROUTER_LOGITS_WS[dev_idx] = ws
        xc = x if x.is_contiguous() else x.contiguous()
        ext.router_topk8(xc, w, bias, ws[:need_rows, :E], weights, ids, float(route_scale))
        return weights, ids
    logits = torch.mm(x, w.t()).float()
    ext.topk8_logsigmoid(logits, bias, weights, ids, float(route_scale))
    return weights, ids


def message_controllers_3d(
    dest_3d: torch.Tensor,
    msgs_3d: torch.Tensor,
    down: torch.Tensor,
    gain: torch.Tensor,
    forget: Optional[torch.Tensor] = None,
    *,
    eps: float = 1e-6,
    norm_weights: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    out_dtype: torch.dtype = torch.float32,
    down_scale: Optional[torch.Tensor] = None,
    gf_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    num, tokens, H = msgs_3d.shape
    if tokens == 0:
        return torch.empty((num, 0, H), dtype=out_dtype, device=msgs_3d.device)
    ext = _load_ext()
    if (
        ext is not None
        and H == 2304
        and down.dtype in (torch.float16, torch.uint8)
        and (norm_weights is None or norm_weights.dtype == torch.float16)
    ):
        use_fp16_src = (dest_3d.dtype == torch.float16 and msgs_3d.dtype == torch.float16)
        if use_fp16_src:
            dest_c = dest_3d if dest_3d.is_contiguous() else dest_3d.contiguous()
            msgs_c = msgs_3d if msgs_3d.is_contiguous() else msgs_3d.contiguous()
        else:
            dest_c = dest_3d if (dest_3d.dtype == torch.float32 and dest_3d.is_contiguous()) else dest_3d.float().contiguous()
            msgs_c = msgs_3d if (msgs_3d.dtype == torch.float32 and msgs_3d.is_contiguous()) else msgs_3d.float().contiguous()
        gf_w = gain if forget is None else torch.cat((gain, forget), dim=1)
        nw = norm_weights.contiguous() if norm_weights is not None else None
        out = torch.empty((num, tokens, H), dtype=out_dtype, device=msgs_c.device)
        if tokens <= 4:
            pair = torch.empty((num, tokens, 2 * H), dtype=torch.float16, device=msgs_c.device)
            h_buf = torch.empty((num, tokens, down.shape[1]), dtype=torch.float16, device=msgs_c.device)
            gf_raw = torch.empty((num, tokens, 2 * H), dtype=torch.float16, device=msgs_c.device)
            ext.msg_ctrl_prep(dest_c, msgs_c, pair, float(eps))
            ext.msg_ctrl_small_gemm(pair, down, down_scale, h_buf, gf_w, gf_scale, gf_raw)
            ext.msg_ctrl_epilogue(dest_c, msgs_c, gf_raw, nw, out, float(norm_eps))
            return out
        if tokens <= 128 and down.shape[1] == 64:
            pair = torch.empty((num, tokens, 2 * H), dtype=torch.float16, device=msgs_c.device)
            h_buf = torch.empty((num, tokens, 64), dtype=torch.float16, device=msgs_c.device)
            gf_raw = torch.empty((num, tokens, 2 * H), dtype=torch.float16, device=msgs_c.device)
            ext.msg_ctrl_prep(dest_c, msgs_c, pair, float(eps))
            if tokens <= 32:
                sp = 16 if tokens <= 16 else 8
                dev_idx = msgs_c.device.index or 0
                need = num * sp * tokens * 64
                pws = _MSG_CTRL_PART_WS.get(dev_idx)
                if pws is None or pws.numel() < need:
                    with torch.inference_mode(False):
                        pws = torch.empty(max(need, 3 * 16 * 32 * 64), dtype=torch.float32, device=msgs_c.device)
                    _MSG_CTRL_PART_WS[dev_idx] = pws
                ext.msg_ctrl_down_splitk(pair, down, down_scale, pws[:need], h_buf)
            else:
                ext.dense_fp16(pair, None, None, down, down_scale, None, h_buf, 0, 0)
            ext.dense_fp16(h_buf, None, None, gf_w, gf_scale, None, gf_raw, 0, 0)
            ext.msg_ctrl_epilogue(dest_c, msgs_c, gf_raw, nw, out, float(norm_eps))
            return out
        if down.shape[1] == 64:
            # Fused 2-kernel HMMA prefill: ZERO 75MB pair tensor & ZERO 75MB gf_raw tensor!
            h_buf = torch.empty((num, tokens, 64), dtype=torch.float16, device=msgs_c.device)
            ext.msg_ctrl_fused_prefill(
                dest_c, msgs_c, down, down_scale, gf_w, gf_scale, nw, h_buf, out, float(eps), float(norm_eps)
            )
            return out
        # Fallback for non-64 rank
        dest_bcast = (dest_c.shape[0] == 1)
        norm_bcast = (nw is not None and (nw.ndim == 1 or nw.shape[0] == 1))
        pair = torch.empty((1, tokens, 2 * H), dtype=torch.float16, device=msgs_c.device)
        for k in range(num):
            dk = dest_c[0:1] if dest_bcast else dest_c[k:k + 1]
            mk = msgs_c[k:k + 1]
            ext.msg_ctrl_prep(dk, mk, pair, float(eps))
            dn_k = dequant_u8_to_f16(down[k], down_scale[k]) if (down.dtype == torch.uint8 and down_scale is not None) else down[k]
            h = torch.mm(pair[0], dn_k.T)
            gf_k = dequant_u8_to_f16(gf_w[k], gf_scale[k]) if (gf_w.dtype == torch.uint8 and gf_scale is not None) else gf_w[k]
            gf_raw = torch.mm(h, gf_k.T).unsqueeze(0)
            del h
            nwk = None if nw is None else (nw if norm_bcast else nw[k:k + 1])
            ext.msg_ctrl_epilogue(dk, mk, gf_raw, nwk, out[k:k + 1], float(norm_eps))
            del gf_raw
        return out
    dest_c = dest_3d if (dest_3d.dtype == torch.float32 and dest_3d.is_contiguous()) else dest_3d.float().contiguous()
    msgs_c = msgs_3d if (msgs_3d.dtype == torch.float32 and msgs_3d.is_contiguous()) else msgs_3d.float().contiguous()

    dest_bcast = (dest_c.shape[0] == 1 and num > 1)
    pair = torch.empty((num, tokens, 2 * H), dtype=down.dtype, device=msgs_c.device)
    block = triton.next_power_of_2(H)
    _msg_ctrl_prep_sm70[(num * tokens,)](
        dest_c, msgs_c, pair, tokens, eps, H, dest_bcast, block, num_warps=4
    )
    h = torch.bmm(pair, down.transpose(1, 2))
    del pair
    if forget is None:
        gf_raw = torch.bmm(h, gain.transpose(1, 2))
        g_raw, f_raw = gf_raw.split(H, dim=-1)
    else:
        g_raw = torch.bmm(h, gain.transpose(1, 2))
        f_raw = torch.bmm(h, forget.transpose(1, 2))
    del h
    do_norm = norm_weights is not None
    nw = norm_weights.contiguous() if do_norm else dest_c
    norm_bcast = bool(do_norm and (nw.ndim == 1 or nw.shape[0] == 1))
    out = torch.empty((num, tokens, H), dtype=out_dtype, device=msgs_c.device)
    _msg_ctrl_epilogue_sm70[(num * tokens,)](
        dest_c, msgs_c, g_raw.contiguous(), f_raw.contiguous(), nw, out,
        tokens, norm_eps, H, dest_bcast, do_norm, norm_bcast, block, num_warps=4,
    )
    return out


def message_controllers(
    dests: tuple[torch.Tensor, ...],
    messages: tuple[torch.Tensor, ...],
    down: torch.Tensor,
    gain: torch.Tensor,
    forget: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    return message_controllers_3d(
        torch.stack(dests, dim=0),
        torch.stack(messages, dim=0),
        down,
        gain,
        forget,
        eps=eps,
        out_dtype=torch.float32,
    )


# ============================================================================
# 3. Relative-Bias Attention (Extend + Split-KV Decode/Verify + Fused GateSink)
# ============================================================================
@triton.jit
def _sigmoid_f32(x):
    return 1.0 / (1.0 + libdevice.exp(-x))


@triton.jit
def _gate_sink_kernel(
    X,
    Gate,
    LSE,
    Sink,
    Y,
    SX,
    SG,
    SL0,
    SS,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < H * D
    head = col // D
    x = tl.load(X + row * SX + head * D + (col % D), mask, other=0.0).to(tl.float32)
    gate = tl.load(Gate + row * SG + col, mask, other=0.0).to(tl.float32)
    lse = tl.load(LSE + row * SL0 + head, mask, other=0.0).to(tl.float32)
    sink = tl.load(Sink + row * SS + head, mask, other=0.0).to(tl.float32)
    res = x * _sigmoid_f32(gate) * _sigmoid_f32(lse - sink)
    tl.store(Y + row * H * D + col, res.to(Y.dtype.element_ty), mask)


def apply_gate_sink(
    o: torch.Tensor,
    gate: torch.Tensor,
    lse: torch.Tensor,
    sinks: torch.Tensor,
) -> torch.Tensor:
    # o: [tokens, H, D], gate: [tokens, H*D], lse: [tokens, H], sinks: [tokens, H]
    tokens, heads, d = o.shape
    y = torch.empty((tokens, heads * d), dtype=o.dtype, device=o.device)
    if tokens:
        o2d = o.reshape(tokens, heads * d)
        block = 256
        _gate_sink_kernel[(tokens, triton.cdiv(heads * d, block))](
            o2d,
            gate,
            lse,
            sinks,
            y,
            o2d.stride(0),
            gate.stride(0),
            lse.stride(0),
            sinks.stride(0),
            heads,
            d,
            block,
            num_warps=4,
        )
    return y


@triton.jit
def _tile_update_sm70(qk, v, q_dtype: tl.constexpr, acc, m_i, l_i):
    m_new = tl.maximum(m_i, tl.max(qk, 1))
    m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2(m_i - m_ref)
    p = tl.exp2(qk - m_ref[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(q_dtype), v.to(q_dtype))
    return acc, m_new, l_i


@triton.jit
def _load_kv_tile_sm70(
    q,
    K_Buf,
    V_Buf,
    kv_indices,
    kv_start,
    start_n,
    kvh,
    d,
    stride_ks,
    stride_kh,
    stride_vs,
    stride_vh,
    k_descale,
    v_descale,
    n_mask,
    BN: tl.constexpr,
    IS_FP8_KV: tl.constexpr,
):
    offs_n = start_n + tl.arange(0, BN)
    loc = tl.load(kv_indices + kv_start + offs_n, n_mask, other=0).to(tl.int64)
    k = tl.load(
        K_Buf + loc[None, :] * stride_ks + kvh * stride_kh + d[:, None],
        n_mask[None, :],
        other=0.0,
    )
    v = tl.load(
        V_Buf + loc[:, None] * stride_vs + kvh * stride_vh + d[None, :],
        n_mask[:, None],
        other=0.0,
    )
    if IS_FP8_KV:
        k = (k.to(tl.float32) * k_descale).to(q.dtype)
        v = (v.to(tl.float32) * v_descale).to(q.dtype)
    return tl.dot(q, k), v


@triton.jit
def _rel_extend_fwd_sm70(
    Q,
    K_Ext,
    V_Ext,
    K_Buf,
    V_Buf,
    Bias,
    O,
    LSE,
    qo_indptr,
    kv_indptr,
    kv_indices,
    scale_log2,
    k_descale,
    v_descale,
    stride_qt,
    stride_qh,
    stride_kt_ext,
    stride_kh_ext,
    stride_vt_ext,
    stride_vh_ext,
    stride_ks,
    stride_kh,
    stride_vs,
    stride_vh,
    stride_bt,
    stride_bh,
    stride_ot,
    stride_oh,
    stride_lt,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    EXTENT: tl.constexpr,
    WINDOW: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    IS_FP8_KV: tl.constexpr,
):
    h = tl.program_id(0)
    mblk = tl.program_id(1)
    b = tl.program_id(2)
    kvh = h // GROUP
    q_start = tl.load(qo_indptr + b).to(tl.int32)
    ext_len = tl.load(qo_indptr + b + 1).to(tl.int32) - q_start
    if mblk * BM >= ext_len:
        return
    kv_start = tl.load(kv_indptr + b).to(tl.int32)
    prefix = tl.load(kv_indptr + b + 1).to(tl.int32) - kv_start
    offs_m = mblk * BM + tl.arange(0, BM)
    m_mask = offs_m < ext_len
    q_rows = (q_start + offs_m).to(tl.int64)
    d = tl.arange(0, D)
    q = tl.load(
        Q + q_rows[:, None] * stride_qt + h * stride_qh + d[None, :],
        m_mask[:, None],
        other=0.0,
    )
    q_pos = prefix + offs_m
    acc = tl.zeros((BM, D), tl.float32)
    m_i = tl.full((BM,), float("-inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)

    far_end = 0
    if WINDOW < 0:
        far_end = tl.maximum(prefix + mblk * BM - EXTENT + 1, 0) // BN * BN
        far_end = tl.minimum(far_end, prefix // BN * BN)
    for start_n in range(0, far_end, BN):
        qk, v = _load_kv_tile_sm70(
            q, K_Buf, V_Buf, kv_indices, kv_start, start_n, kvh, d,
            stride_ks, stride_kh, stride_vs, stride_vh, k_descale, v_descale,
            tl.full((BN,), True, tl.int1), BN, IS_FP8_KV,
        )
        acc, m_i, l_i = _tile_update_sm70(qk * scale_log2, v, q.dtype, acc, m_i, l_i)

    near_start = far_end
    if WINDOW >= 0:
        near_start = tl.maximum(prefix + mblk * BM - WINDOW, 0) // BN * BN
    for start_n in range(near_start, prefix, BN):
        offs_n = start_n + tl.arange(0, BN)
        n_mask = offs_n < prefix
        qk, v = _load_kv_tile_sm70(
            q, K_Buf, V_Buf, kv_indices, kv_start, start_n, kvh, d,
            stride_ks, stride_kh, stride_vs, stride_vh, k_descale, v_descale,
            n_mask, BN, IS_FP8_KV,
        )
        dist = q_pos[:, None] - offs_n[None, :]
        mask = m_mask[:, None] & n_mask[None, :]
        if WINDOW >= 0:
            mask &= dist <= WINDOW
        b_keep = mask & (dist >= 0) & (dist < EXTENT)
        bias = tl.load(
            Bias + q_rows[:, None] * stride_bt + h * stride_bh + dist,
            b_keep,
            other=0.0,
        ).to(tl.float32)
        qk = qk * scale_log2 + bias * LOG2E_C
        acc, m_i, l_i = _tile_update_sm70(
            tl.where(mask, qk, float("-inf")), v, q.dtype, acc, m_i, l_i
        )

    ext_start = 0
    if WINDOW >= 0:
        ext_start = tl.maximum(mblk * BM - WINDOW, 0) // BN * BN
    for start_n in range(ext_start, tl.minimum((mblk + 1) * BM, ext_len), BN):
        offs_n = start_n + tl.arange(0, BN)
        n_mask = offs_n < ext_len
        rows = (q_start + offs_n).to(tl.int64)
        k = tl.load(
            K_Ext + rows[None, :] * stride_kt_ext + kvh * stride_kh_ext + d[:, None],
            n_mask[None, :],
            other=0.0,
        )
        v = tl.load(
            V_Ext + rows[:, None] * stride_vt_ext + kvh * stride_vh_ext + d[None, :],
            n_mask[:, None],
            other=0.0,
        )
        dist = offs_m[:, None] - offs_n[None, :]
        mask = m_mask[:, None] & n_mask[None, :] & (dist >= 0)
        if WINDOW >= 0:
            mask &= dist <= WINDOW
        b_keep = mask & (dist >= 0) & (dist < EXTENT)
        bias = tl.load(
            Bias + q_rows[:, None] * stride_bt + h * stride_bh + dist,
            b_keep,
            other=0.0,
        ).to(tl.float32)
        qk = tl.dot(q, k) * scale_log2 + bias * LOG2E_C
        acc, m_i, l_i = _tile_update_sm70(
            tl.where(mask, qk, float("-inf")), v, q.dtype, acc, m_i, l_i
        )

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    out = acc / l_safe[:, None]
    tl.store(
        O + q_rows[:, None] * stride_ot + h * stride_oh + d[None, :],
        out.to(O.dtype.element_ty),
        m_mask[:, None],
    )
    lse = tl.where(l_i == 0.0, float("-inf"), (m_i + tl.log2(l_safe)) / LOG2E_C)
    tl.store(LSE + q_rows * stride_lt + h, lse, m_mask)


@triton.jit
def _rel_split_kv_fwd_sm70(
    Q,
    K_Ext,
    V_Ext,
    K_Buf,
    V_Buf,
    Bias,
    Mid_O,
    Mid_L,
    qo_indptr,
    kv_indptr,
    kv_indices,
    scale_log2,
    k_descale,
    v_descale,
    stride_qt,
    stride_qh,
    stride_kt_ext,
    stride_kh_ext,
    stride_vt_ext,
    stride_vh_ext,
    stride_ks,
    stride_kh,
    stride_vs,
    stride_vh,
    stride_bt,
    stride_bh,
    GROUP: tl.constexpr,
    LP: tl.constexpr,
    D: tl.constexpr,
    EXTENT: tl.constexpr,
    WINDOW: tl.constexpr,
    SPLITS: tl.constexpr,
    MIN_CHUNK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    IS_DECODE: tl.constexpr,
    IS_FP8_KV: tl.constexpr,
):
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    split = tl.program_id(2)

    if IS_DECODE:
        q_start = b
        ext_len = 1
    else:
        q_start = tl.load(qo_indptr + b).to(tl.int32)
        ext_len = tl.load(qo_indptr + b + 1).to(tl.int32) - q_start

    kv_start = tl.load(kv_indptr + b).to(tl.int32)
    kv_len = tl.load(kv_indptr + b + 1).to(tl.int32) - kv_start

    chunk = tl.maximum(tl.cdiv(tl.cdiv(kv_len, SPLITS), MIN_CHUNK) * MIN_CHUNK, MIN_CHUNK)
    s0 = split * chunk
    s1 = tl.minimum(s0 + chunk, kv_len)

    r = tl.arange(0, BM)
    g = r // LP
    i = r % LP
    m_mask = (g < GROUP) & (i < ext_len)
    h = kvh * GROUP + g
    q_rows = (q_start + i).to(tl.int64)
    d = tl.arange(0, D)
    q = tl.load(
        Q + q_rows[:, None] * stride_qt + h[:, None] * stride_qh + d[None, :],
        m_mask[:, None],
        other=0.0,
    )
    # In DECODE, kv_indices includes the newly appended token at index kv_len - 1!
    q_pos = (kv_len - 1) if IS_DECODE else (kv_len + i)

    acc = tl.zeros((BM, D), tl.float32)
    m_i = tl.full((BM,), float("-inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)

    far_end = 0
    if WINDOW < 0:
        base_pos = (kv_len - 1) if IS_DECODE else kv_len
        far_end = tl.maximum(base_pos - EXTENT + 1, 0) // BN * BN
        far_end = tl.minimum(far_end, kv_len // BN * BN)
    for start_n in range(s0, tl.minimum(s1, far_end), BN):
        qk, v = _load_kv_tile_sm70(
            q, K_Buf, V_Buf, kv_indices, kv_start, start_n, kvh, d,
            stride_ks, stride_kh, stride_vs, stride_vh, k_descale, v_descale,
            tl.full((BN,), True, tl.int1), BN, IS_FP8_KV,
        )
        acc, m_i, l_i = _tile_update_sm70(qk * scale_log2, v, q.dtype, acc, m_i, l_i)

    near_start = tl.maximum(s0, far_end)
    if WINDOW >= 0:
        base_pos = (kv_len - 1) if IS_DECODE else kv_len
        near_start = tl.maximum(near_start, tl.maximum(base_pos - WINDOW, 0) // BN * BN)
    for start_n in range(near_start, s1, BN):
        offs_n = start_n + tl.arange(0, BN)
        n_mask = offs_n < s1
        qk, v = _load_kv_tile_sm70(
            q, K_Buf, V_Buf, kv_indices, kv_start, start_n, kvh, d,
            stride_ks, stride_kh, stride_vs, stride_vh, k_descale, v_descale,
            n_mask, BN, IS_FP8_KV,
        )
        dist = q_pos[:, None] - offs_n[None, :]
        mask = m_mask[:, None] & n_mask[None, :] & (dist >= 0)
        if WINDOW >= 0:
            mask &= dist <= WINDOW
        bias = tl.load(
            Bias + q_rows[:, None] * stride_bt + h[:, None] * stride_bh + dist,
            mask & (dist < EXTENT),
            other=0.0,
        ).to(tl.float32)
        qk = qk * scale_log2 + bias * LOG2E_C
        acc, m_i, l_i = _tile_update_sm70(
            tl.where(mask, qk, float("-inf")), v, q.dtype, acc, m_i, l_i
        )

    if (not IS_DECODE) and (split == 0):
        for start_e in range(0, ext_len, BN):
            offs_n = start_e + tl.arange(0, BN)
            n_mask = offs_n < ext_len
            rows = (q_start + offs_n).to(tl.int64)
            k = tl.load(
                K_Ext + rows[None, :] * stride_kt_ext + kvh * stride_kh_ext + d[:, None],
                n_mask[None, :],
                other=0.0,
            )
            v = tl.load(
                V_Ext + rows[:, None] * stride_vt_ext + kvh * stride_vh_ext + d[None, :],
                n_mask[:, None],
                other=0.0,
            )
            dist = i[:, None] - offs_n[None, :]
            mask = m_mask[:, None] & n_mask[None, :] & (dist >= 0)
            if WINDOW >= 0:
                mask &= dist <= WINDOW
            bias = tl.load(
                Bias + q_rows[:, None] * stride_bt + h[:, None] * stride_bh + dist,
                mask & (dist < EXTENT),
                other=0.0,
            ).to(tl.float32)
            qk = tl.dot(q, k) * scale_log2 + bias * LOG2E_C
            acc, m_i, l_i = _tile_update_sm70(
                tl.where(mask, qk, float("-inf")), v, q.dtype, acc, m_i, l_i
            )

    base = ((b * tl.num_programs(1) + kvh) * SPLITS + split).to(tl.int64) * BM
    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    tl.store(Mid_O + (base + r)[:, None] * D + d[None, :], acc / l_safe[:, None])
    tl.store(Mid_L + base + r, tl.where(l_i == 0.0, float("-inf"), m_i + tl.log2(l_safe)))


@triton.jit
def _rel_split_kv_combine_sm70(
    Mid_O,
    Mid_L,
    qo_indptr,
    Gate,
    Sink,
    Y,
    stride_gt,
    stride_st,
    stride_yt,
    GROUP: tl.constexpr,
    LP: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    BM: tl.constexpr,
    IS_DECODE: tl.constexpr,
):
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    r = tl.program_id(2)
    g = r // LP
    i = r % LP
    if IS_DECODE:
        q_start = b
        ext_len = 1
    else:
        q_start = tl.load(qo_indptr + b).to(tl.int32)
        ext_len = tl.load(qo_indptr + b + 1).to(tl.int32) - q_start
    if (g >= GROUP) | (i >= ext_len):
        return

    s = tl.arange(0, SPLITS)
    d = tl.arange(0, D)
    base = ((b * tl.num_programs(1) + kvh) * SPLITS + s).to(tl.int64) * BM + r
    lse = tl.load(Mid_L + base)
    m = tl.max(lse, 0)
    m_safe = tl.where(m == float("-inf"), 0.0, m)
    w = tl.where(lse == float("-inf"), 0.0, tl.exp2(lse - m_safe))
    sum_w = tl.sum(w, 0)
    sum_safe = tl.where(sum_w == 0.0, 1.0, sum_w)
    o = tl.sum(tl.load(Mid_O + base[:, None] * D + d[None, :]) * w[:, None], 0) / sum_safe

    row = (q_start + i).to(tl.int64)
    h = kvh * GROUP + g
    lse_out = tl.where(sum_w == 0.0, float("-inf"), (m_safe + tl.log2(sum_safe)) / LOG2E_C)

    x = o.to(Y.dtype.element_ty).to(tl.float32)
    gate = tl.load(Gate + row * stride_gt + h * D + d).to(tl.float32)
    sink = tl.load(Sink + row * stride_st + h).to(tl.float32)
    res = x * _sigmoid_f32(gate) * _sigmoid_f32(lse_out - sink)
    tl.store(Y + row * stride_yt + h * D + d, res.to(Y.dtype.element_ty))


_SPLIT_KV_WS: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_split_kv_ws(tokens: int, heads: int, splits: int, d: int, device: torch.device):
    key = (device.index or 0, heads, splits)
    ws = _SPLIT_KV_WS.get(key)
    if ws is None or ws[0].shape[0] < tokens:
        cap = max(tokens, 256)
        with torch.inference_mode(False):
            mid_o = torch.empty((cap, heads, splits, d), dtype=torch.float32, device=device)
            mid_ml = torch.empty((cap, heads, splits, 2), dtype=torch.float32, device=device)
        ws = (mid_o, mid_ml)
        _SPLIT_KV_WS[key] = ws
    return ws[0][:tokens], ws[1][:tokens]


def rel_extend_attention_gate_sink(
    q: torch.Tensor,
    k_ext: torch.Tensor,
    v_ext: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    r_in: torch.Tensor,
    rel_proj_t: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    max_extend_len: int,
    sm_scale: float,
    *,
    window: int = -1,
    k_descale: float = 1.0,
    v_descale: float = 1.0,
) -> torch.Tensor:
    tokens, heads, d = q.shape
    if tokens == 0:
        return q.new_empty((0, heads * d))
    kv_heads = k_ext.shape[1]
    kb = k_buf.view(-1, kv_heads, d)
    vb = v_buf.view(-1, kv_heads, d)
    ext = _load_ext()
    if ext is not None and d == 128 and kb.dtype in (torch.float16, torch.float8_e5m2, torch.uint8):
        if not q.is_contiguous():
            q = q.contiguous()
        if not k_ext.is_contiguous():
            k_ext = k_ext.contiguous()
        if not v_ext.is_contiguous():
            v_ext = v_ext.contiguous()
        if not r_in.is_contiguous():
            r_in = r_in.contiguous()
        if not rel_proj_t.is_contiguous():
            rel_proj_t = rel_proj_t.contiguous()
        if gate.stride(-1) != 1:
            gate = gate.contiguous()
        if sinks.stride(-1) != 1:
            sinks = sinks.contiguous()
        y = torch.empty((tokens, heads * d), dtype=q.dtype, device=q.device)
        ext.rel_extend_attn(
            q,
            k_ext,
            v_ext,
            kb,
            vb,
            r_in,
            rel_proj_t,
            gate,
            sinks,
            qo_indptr,
            kv_indptr,
            kv_indices,
            y,
            int(max_extend_len),
            float(sm_scale),
            int(window),
            float(k_descale),
            float(v_descale),
        )
        return y
    rel_bias = torch.mm(r_in.reshape(tokens * heads, -1), rel_proj_t.t()).view(tokens, heads, -1)

    is_fp8 = kb.dtype in (torch.float8_e5m2, torch.float8_e4m3fn)
    o = torch.empty_like(q)
    lse = torch.empty((tokens, heads), dtype=torch.float32, device=q.device)
    batch = qo_indptr.shape[0] - 1
    bm, bn = 64, 64
    grid = (heads, triton.cdiv(max_extend_len, bm), batch)
    _rel_extend_fwd_sm70[grid](
        q, k_ext, v_ext, kb, vb, rel_bias, o, lse,
        qo_indptr, kv_indptr, kv_indices,
        sm_scale * LOG2E, k_descale, v_descale,
        q.stride(0), q.stride(1),
        k_ext.stride(0), k_ext.stride(1),
        v_ext.stride(0), v_ext.stride(1),
        kb.stride(0), kb.stride(1),
        vb.stride(0), vb.stride(1),
        rel_bias.stride(0), rel_bias.stride(1),
        o.stride(0), o.stride(1), lse.stride(0),
        heads // kv_heads, d, rel_bias.shape[-1], window,
        bm, bn, is_fp8,
        num_warps=4,
        num_stages=2,
    )
    return apply_gate_sink(o, gate, lse, sinks)


def rel_split_kv_attention_gate_sink(
    q: torch.Tensor,
    k_ext: Optional[torch.Tensor],
    v_ext: Optional[torch.Tensor],
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    r_in: torch.Tensor,
    rel_proj_t: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    qo_indptr: Optional[torch.Tensor],
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    max_extend_len: int,
    sm_scale: float,
    *,
    is_decode: bool,
    window: int = -1,
    k_descale: float = 1.0,
    v_descale: float = 1.0,
    mid_o: Optional[torch.Tensor] = None,
    mid_l: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    tokens, heads, d = q.shape
    y = torch.empty((tokens, heads * d), dtype=q.dtype, device=q.device)
    if tokens == 0:
        return y
    kv_heads = k_buf.shape[1] if k_buf.ndim == 3 else k_ext.shape[1]
    group = heads // kv_heads
    kb = k_buf.view(-1, kv_heads, d)
    vb = v_buf.view(-1, kv_heads, d)
    ext = _load_ext()
    if ext is not None and d == 128 and group <= 4 and kb.dtype in (torch.float16, torch.float8_e5m2, torch.uint8):
        if not q.is_contiguous():
            q = q.contiguous()
        if k_ext is not None and not k_ext.is_contiguous():
            k_ext = k_ext.contiguous()
        if v_ext is not None and not v_ext.is_contiguous():
            v_ext = v_ext.contiguous()
        if not r_in.is_contiguous():
            r_in = r_in.contiguous()
        if not rel_proj_t.is_contiguous():
            rel_proj_t = rel_proj_t.contiguous()
        if gate.stride(-1) != 1:
            gate = gate.contiguous()
        if sinks.stride(-1) != 1:
            sinks = sinks.contiguous()
        batch_sz = tokens if is_decode else (qo_indptr.shape[0] - 1)
        bk = batch_sz * kv_heads
        is_swa = (window >= 0 and window <= 1024)
        if is_decode:
            if is_swa:
                splits = 16 if bk <= 32 else 8
            else:
                splits = 32 if bk <= 4 else (16 if bk <= 16 else (8 if bk <= 32 else 4))
        else:
            if is_swa:
                splits = 16 if bk <= 4 else (8 if bk <= 16 else (4 if bk <= 32 else 2))
            else:
                splits = 32 if bk <= 4 else (16 if bk <= 16 else (8 if bk <= 32 else 4))
        ws_o, ws_ml = _get_split_kv_ws(tokens, heads, splits, d, q.device)
        ext.rel_split_kv_attn(
            q,
            k_ext,
            v_ext,
            kb,
            vb,
            r_in,
            rel_proj_t,
            gate,
            sinks,
            qo_indptr,
            kv_indptr,
            kv_indices,
            ws_o,
            ws_ml,
            y,
            int(max_extend_len),
            float(sm_scale),
            bool(is_decode),
            int(window),
            float(k_descale),
            float(v_descale),
        )
        return y
    rel_bias = torch.mm(r_in.reshape(tokens * heads, -1), rel_proj_t.t()).view(tokens, heads, -1)

    lp = 1 if is_decode else triton.next_power_of_2(max_extend_len)
    bm = max(16, triton.next_power_of_2(group * lp))
    batch = tokens if is_decode else (qo_indptr.shape[0] - 1)
    if window >= 0:
        splits = 16
        bn = 64
    else:
        splits = 64 if (batch * kv_heads <= 8) else 32
        bn = 64
    is_fp8 = kb.dtype in (torch.float8_e5m2, torch.float8_e4m3fn)
    if mid_o is None or mid_o.shape != (batch, kv_heads, splits, bm, d):
        mid_o = torch.empty((batch, kv_heads, splits, bm, d), dtype=torch.float32, device=q.device)
        mid_l = torch.empty((batch, kv_heads, splits, bm), dtype=torch.float32, device=q.device)
    qo_ptr = kv_indptr if is_decode else qo_indptr
    _rel_split_kv_fwd_sm70[(batch, kv_heads, splits)](
        q, k_ext, v_ext, kb, vb, rel_bias, mid_o, mid_l,
        qo_ptr, kv_indptr, kv_indices,
        sm_scale * LOG2E, k_descale, v_descale,
        q.stride(0), q.stride(1),
        k_ext.stride(0), k_ext.stride(1),
        v_ext.stride(0), v_ext.stride(1),
        kb.stride(0), kb.stride(1),
        vb.stride(0), vb.stride(1),
        rel_bias.stride(0), rel_bias.stride(1),
        group, lp, d, rel_bias.shape[-1], window,
        splits, 64, bm, bn, is_decode, is_fp8,
        num_warps=4,
        num_stages=2,
    )
    _rel_split_kv_combine_sm70[(batch, kv_heads, group * lp)](
        mid_o, mid_l, qo_ptr, gate, sinks, y,
        gate.stride(0), sinks.stride(0), y.stride(0),
        group, lp, d, splits, bm, is_decode,
        num_warps=4,
    )
    return y


# ============================================================================
# 4. Inkling2 MTP Draft Helpers (SM70 FP16-safe, zero tl.bfloat16)
# ============================================================================
@triton.jit
def _mix_rmsnorm_sm70(
    X,
    ALPHA,
    WEIGHT,
    OUT,
    ROW_STRIDE,
    TAP_STRIDE,
    HIDDEN_STRIDE,
    TAPS: tl.constexpr,
    HIDDEN: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, BLOCK)
    mask = h < HIDDEN
    mixed = tl.zeros((BLOCK,), tl.float32)
    for tap in tl.static_range(TAPS):
        x = tl.load(X + row * ROW_STRIDE + tap * TAP_STRIDE + h * HIDDEN_STRIDE, mask, other=0.0).to(tl.float32)
        a = tl.load(ALPHA + tap).to(tl.float32)
        mixed += x * a
    inv_rms = tl.math.rsqrt(tl.sum(mixed * mixed, 0) / HIDDEN + EPS)
    w = tl.load(WEIGHT + h, mask, other=0.0).to(tl.float32)
    tl.store(OUT + row * HIDDEN + h, (mixed * inv_rms * w).to(OUT.dtype.element_ty), mask)


def mix_rmsnorm(targets: torch.Tensor, alpha: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    rows, taps, hidden = targets.shape
    out = targets.new_empty((rows, hidden))
    if rows:
        _mix_rmsnorm_sm70[(rows,)](
            targets,
            alpha,
            weight,
            out,
            targets.stride(0),
            targets.stride(1),
            targets.stride(2),
            taps,
            hidden,
            eps,
            triton.next_power_of_2(hidden),
            num_warps=8,
        )
    return out


@triton.jit
def _rnn_inputs_sm70(
    State,
    Tokens,
    Embedding,
    Hidden,
    FRnn,
    Out,
    token_stride,
    hidden_stride,
    RANK: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    width: tl.constexpr = 2 * RANK + 2 * HIDDEN
    r = tl.arange(0, BLOCK_R)
    h = tl.arange(0, BLOCK_H)
    token = tl.load(Tokens + row * token_stride).to(tl.int64)
    out = Out + row * width
    tl.store(out + r, tl.load(State + row * RANK + r, r < RANK, other=0.0).to(Out.dtype.element_ty), r < RANK)
    emb = tl.load(Embedding + token * RANK + r, r < RANK, other=0.0).to(Out.dtype.element_ty)
    tl.store(out + RANK + r, emb, r < RANK)
    hid = tl.load(Hidden + row * hidden_stride + h, h < HIDDEN, other=0.0).to(Out.dtype.element_ty)
    tl.store(out + 2 * RANK + h, hid, h < HIDDEN)
    fr = tl.load(FRnn + row * HIDDEN + h, h < HIDDEN, other=0.0).to(Out.dtype.element_ty)
    tl.store(out + 2 * RANK + HIDDEN + h, fr, h < HIDDEN)


@triton.jit
def _rnn_gates_sm70(
    Proj,
    State,
    NewState,
    Latent,
    SP,
    SS,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < R
    gate_raw = tl.load(Proj + row * SP + cols, mask, other=0.0).to(tl.float32)
    cand_raw = tl.load(Proj + row * SP + R + cols, mask, other=0.0).to(tl.float32)
    out_raw = tl.load(Proj + row * SP + 2 * R + cols, mask, other=0.0).to(tl.float32)
    st = tl.load(State + row * SS + cols, mask, other=0.0).to(tl.float32)
    gate = tl.sigmoid(gate_raw)
    cand = libdevice.tanh(cand_raw)
    new_st = gate * st + (1.0 - gate) * cand
    lat = libdevice.tanh(out_raw)
    tl.store(NewState + row * R + cols, new_st.to(NewState.dtype.element_ty), mask)
    tl.store(Latent + row * R + cols, lat.to(Latent.dtype.element_ty), mask)


def rnn_step_sm70(
    state: torch.Tensor,
    prev_tokens: torch.Tensor,
    markov_w1_weight: torch.Tensor,
    hidden: torch.Tensor,
    f_rnn: torch.Tensor,
    rnn_proj: torch.nn.Linear,
    inp_buf: Optional[torch.Tensor] = None,
):
    rows, rank = state.shape
    hid_dim = hidden.shape[-1]
    width = 2 * rank + 2 * hid_dim
    if inp_buf is None or inp_buf.shape != (rows, width):
        inp = state.new_empty((rows, width))
    else:
        inp = inp_buf
    new_state = state.new_empty((rows, rank))
    latent = state.new_empty((rows, rank))
    if rows:
        _rnn_inputs_sm70[(rows,)](
            state,
            prev_tokens,
            markov_w1_weight,
            hidden,
            f_rnn,
            inp,
            prev_tokens.stride(0),
            hidden.stride(0),
            rank,
            hid_dim,
            triton.next_power_of_2(rank),
            triton.next_power_of_2(hid_dim),
            num_warps=4,
        )
        proj = rnn_proj(inp)
        _rnn_gates_sm70[(rows,)](
            proj,
            state,
            new_state,
            latent,
            proj.stride(0),
            state.stride(0),
            rank,
            triton.next_power_of_2(rank),
            num_warps=2,
        )
    return new_state, latent


def dspark_draft_attention_sm70(
    q: torch.Tensor,
    k_ext: torch.Tensor,
    v_ext: torch.Tensor,
    o_out: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    sm_scale: float,
    *,
    window: int = -1,
    is_causal: bool = False,
) -> bool:
    ext = _load_ext()
    if ext is None:
        return False
    tokens, heads, d = q.shape
    if tokens == 0:
        return True
    kv_heads = k_buf.shape[1]
    group = heads // kv_heads
    if d != 128 or group > 4 or q.dtype != torch.float16 or k_buf.dtype != torch.float16:
        return False
    batch_sz = qo_indptr.shape[0] - 1
    bk = batch_sz * kv_heads
    is_swa = (window > 0 and window <= 1024)
    if is_swa:
        splits = 16 if bk <= 4 else (8 if bk <= 16 else (4 if bk <= 32 else 2))
    else:
        splits = 32 if bk <= 4 else (16 if bk <= 16 else (8 if bk <= 32 else 4))
    ws_o, ws_ml = _get_split_kv_ws(tokens, heads, splits, d, q.device)
    ext.dspark_draft_attn(
        q, k_ext, v_ext, k_buf, v_buf,
        qo_indptr, kv_indptr, kv_indices,
        ws_o, ws_ml, o_out,
        float(sm_scale), int(window), bool(is_causal),
    )
    return True
