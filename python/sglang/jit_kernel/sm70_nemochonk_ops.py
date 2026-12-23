"""Native Volta (SM70) fused ops for Mistral 5 / NemoChonk (GDP, WideResidual, Indexer)."""

from __future__ import annotations

import fcntl
import importlib.util
import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch.utils.cpp_extension import load

logger = logging.getLogger(__name__)

_EXT = None
_EXT_FAILED = False


def load_nemochonk_ops_ext():
    global _EXT, _EXT_FAILED
    if _EXT is not None:
        return _EXT
    if _EXT_FAILED:
        return None
    if os.environ.get("SGLANG_SM70_PREBUILD") != "1":
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
            return None
    src = Path(__file__).resolve().parent / "csrc" / "sm70_nemochonk_ops.cu"
    default_dir = os.path.expanduser("~/.cache/sglang-v100/sm70_nemochonk_ops")
    build_dir = Path(os.environ.get("SGLANG_SM70_NEMOCHONK_OPS_BUILD_DIR", default_dir))
    so_path = build_dir / "sm70_nemochonk_ops_ext.so"
    if so_path.is_file() and so_path.stat().st_mtime >= src.stat().st_mtime:
        spec = importlib.util.spec_from_file_location("sm70_nemochonk_ops_ext", str(so_path))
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
                name="sm70_nemochonk_ops_ext",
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
        logger.warning("Failed to build sm70_nemochonk_ops_ext: %s", exc)
        _EXT_FAILED = True
        return None
    return _EXT


def wide_residual_write_read_rmsnorm(
    streams: torch.Tensor,
    read_logit1: torch.Tensor,
    norm_w1: torch.Tensor,
    eps1: float,
    *,
    update: Optional[torch.Tensor] = None,
    extra_update: Optional[torch.Tensor] = None,
    write_logit: Optional[torch.Tensor] = None,
    retention_logit: Optional[torch.Tensor] = None,
    max_forget: float = 0.1,
    read_logit2: Optional[torch.Tensor] = None,
    norm_w2: Optional[torch.Tensor] = None,
    eps2: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    ext = load_nemochonk_ops_ext()
    assert ext is not None
    return ext.wide_residual_write_read_rmsnorm(
        streams,
        update,
        extra_update,
        write_logit,
        retention_logit,
        float(max_forget),
        read_logit1,
        norm_w1,
        float(eps1),
        read_logit2,
        norm_w2,
        float(eps2),
    )


def clamped_relu2_f16(x: torch.Tensor, clamp_scale: float = 16.0) -> torch.Tensor:
    ext = load_nemochonk_ops_ext()
    assert ext is not None
    return ext.clamped_relu2_f16(x, float(clamp_scale))


def rmsnorm_gated_mamba2_f16(
    x: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float = 1e-5
) -> torch.Tensor:
    ext = load_nemochonk_ops_ext()
    assert ext is not None
    return ext.rmsnorm_gated_mamba2_f16(x, z, w, float(eps))


def gdp_decode_3hh(
    mixed_qkv: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    scale: float = 0.08838834764831845,
    lower_bound: Optional[float] = None,
) -> torch.Tensor:
    ext = load_nemochonk_ops_ext()
    assert ext is not None
    return ext.gdp_decode_3hh(
        mixed_qkv, decay, beta, A_log, dt_bias, ssm_states, cache_indices, float(scale), lower_bound
    )


def gdp_verify_3hh(
    mixed_qkv: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    inter_ssm: Optional[torch.Tensor],
    cache_indices: torch.Tensor,
    inter_indices: Optional[torch.Tensor] = None,
    k_steps: int = 4,
    scale: float = 0.08838834764831845,
    lower_bound: Optional[float] = None,
    disable_state_update: bool = False,
) -> torch.Tensor:
    ext = load_nemochonk_ops_ext()
    assert ext is not None
    return ext.gdp_verify_3hh(
        mixed_qkv,
        decay,
        beta,
        A_log,
        dt_bias,
        ssm_states,
        inter_ssm,
        cache_indices,
        inter_indices.to(cache_indices.dtype) if inter_indices is not None else None,
        int(k_steps),
        float(scale),
        lower_bound,
        bool(disable_state_update),
    )


def indexer_k_norm_write_f16(
    k_raw: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    out_loc: torch.Tensor,
    k_cache: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    ext = load_nemochonk_ops_ext()
    assert ext is not None
    ext.indexer_k_norm_write_f16(k_raw, ln_w, ln_b, out_loc, k_cache, float(eps))


def indexer_paged_logits_4h128(
    q: torch.Tensor,
    w: torch.Tensor,
    k_cache: torch.Tensor,
    req_to_tok: torch.Tensor,
    row_req: torch.Tensor,
    seq_lens: torch.Tensor,
    max_len: int,
    weights_scale: float = 0.08838834764831845,
) -> torch.Tensor:
    ext = load_nemochonk_ops_ext()
    assert ext is not None
    return ext.indexer_paged_logits_4h128(
        q, w, k_cache, req_to_tok, row_req, seq_lens, int(max_len), float(weights_scale)
    )


def indexer_short_topk(seq_lens: torch.Tensor, topk: int = 2048) -> torch.Tensor:
    ext = load_nemochonk_ops_ext()
    assert ext is not None
    return ext.indexer_short_topk(seq_lens, int(topk))


def indexer_paged_logits_4h128_graph(
    q: torch.Tensor,
    w: torch.Tensor,
    k_cache: torch.Tensor,
    req_to_tok: torch.Tensor,
    row_req_idx: torch.Tensor,
    seq_lens: torch.Tensor,
    logits_buf: torch.Tensor,
    topk: int,
    weights_scale: float,
) -> None:
    ext = load_nemochonk_ops_ext()
    assert ext is not None
    ext.indexer_paged_logits_4h128_graph(
        q, w, k_cache, req_to_tok, row_req_idx, seq_lens, logits_buf, int(topk), float(weights_scale)
    )


def small_n_linear_f16(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    ext = load_nemochonk_ops_ext()
    assert ext is not None
    return ext.small_n_linear_f16(x, w)


def indexer_relu_weighted_sum_4h(dots: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    ext = load_nemochonk_ops_ext()
    assert ext is not None, "sm70_nemochonk_ops_ext unavailable"
    return ext.indexer_relu_weighted_sum_4h(dots, w)


def sm70_chunk_kkt_solve_k128(
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
) -> torch.Tensor:
    ext = load_nemochonk_ops_ext()
    assert ext is not None
    return ext.sm70_chunk_kkt_solve_k128(k, g, beta, cu_seqlens, chunk_indices)


def sm70_chunk_delta_h_k128_v64(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_offsets: torch.Tensor,
    nt_total: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    ext = load_nemochonk_ops_ext()
    assert ext is not None
    return ext.sm70_chunk_delta_h_k128_v64(
        k, w, u, g, initial_state, initial_state_indices, cu_seqlens, chunk_offsets, int(nt_total)
    )


def sm70_chunk_fwd_o_hh3_k128_v64(
    q_tok: torch.Tensor,
    k_exp: torch.Tensor,
    v_exp: torch.Tensor,
    h: torch.Tensor,
    g_exp: torch.Tensor,
    cu_seqlens_exp: torch.Tensor,
    chunk_indices: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    ext = load_nemochonk_ops_ext()
    assert ext is not None
    return ext.sm70_chunk_fwd_o_hh3_k128_v64(
        q_tok, k_exp, v_exp, h, g_exp, cu_seqlens_exp, chunk_indices, float(scale)
    )


def indexer_logits_4h128_hmma(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    row_ends: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    ext = load_nemochonk_ops_ext()
    assert ext is not None
    return ext.indexer_logits_4h128_hmma(q, k, w, row_ends)


def sm70_gdp_prep_3hh_k128_v64(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu_exp: torch.Tensor,
    chunk_indices: torch.Tensor,
    H: int,
    lower_bound: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ext = load_nemochonk_ops_ext()
    assert ext is not None
    return ext.sm70_gdp_prep_3hh_k128_v64(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        cu_exp,
        chunk_indices,
        int(H),
        lower_bound is not None,
        float(lower_bound) if lower_bound is not None else 0.0,
    )


def sm70_recompute_w_u_k128_v64(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g_cs: torch.Tensor,
    A: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    ext = load_nemochonk_ops_ext()
    assert ext is not None
    return ext.sm70_recompute_w_u_k128_v64(k, v, beta, g_cs, A, cu_seqlens, chunk_indices)


def indexer_topk2048_4h128_hmma_bmax16(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    row_ends: torch.Tensor,
) -> torch.Tensor:
    ext = load_nemochonk_ops_ext()
    assert ext is not None
    return ext.indexer_topk2048_4h128_hmma_bmax16(q, k, w, row_ends)


def sm70_qsa_prefill_grouped4(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    softmax_scale: float,
    output: torch.Tensor,
) -> torch.Tensor:
    ext = load_nemochonk_ops_ext()
    assert ext is not None
    ext.sm70_qsa_prefill_grouped4(
        q, k_cache, v_cache, req_to_token, req_indices, indices, seq_lens, float(softmax_scale), output
    )
    return output
