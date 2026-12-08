"""Native Volta (SM70) CUDA GDN Packed Decode & MTP Target-Verify Kernels."""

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
_ENABLED_CACHE: Optional[bool] = None
_ENV_GDN_CUDA_CONV1D: Optional[bool] = None
_ENV_GDN_VERIFY_NORM_G1: Optional[bool] = None
_ENV_GDN_VERIFY_CONV_NORM_G1: Optional[bool] = None
_ENV_GDN_VERIFY_CONV_MW: Optional[bool] = None
_ENV_GDN_REPLAY_SSM: Optional[bool] = None
_ENV_GDN_WMMA_PREFILL: Optional[bool] = None


def enabled() -> bool:
    global _ENABLED_CACHE
    if _ENABLED_CACHE is not None:
        return _ENABLED_CACHE
    if os.environ.get("SGLANG_SM70_CUDA_GDN_DECODE", "1") != "1":
        _ENABLED_CACHE = False
        return False
    if not torch.cuda.is_available():
        return False
    _ENABLED_CACHE = torch.cuda.get_device_capability(torch.cuda.current_device()) == (7, 0)
    return _ENABLED_CACHE


def _default_build_dir() -> Path:
    env_dir = os.environ.get("SGLANG_SM70_GDN_BUILD_DIR")
    if env_dir:
        return Path(env_dir)
    prebuilt = Path("/opt/sglang-v100-prebuilt/gdn")
    if prebuilt.is_dir():
        return prebuilt
    home_cache = Path(os.path.expanduser("~/.cache/sglang-v100/sm70_gdn_decode"))
    try:
        home_cache.mkdir(parents=True, exist_ok=True)
        if os.access(home_cache, os.W_OK):
            return home_cache
    except OSError:
        pass
    import tempfile
    return Path(tempfile.gettempdir()) / "sglang-v100-cache" / "sm70_gdn_decode"


def _load_ext():
    global _EXT, _EXT_FAILED
    if _EXT is not None:
        return _EXT
    if _EXT_FAILED:
        return None
    src = Path(__file__).resolve().parent / "csrc" / "sm70_gdn_decode.cu"
    build_dir = _default_build_dir()
    so_path = build_dir / "sm70_gdn_decode_ops.so"
    if so_path.is_file() and (not src.is_file() or so_path.stat().st_mtime >= src.stat().st_mtime):
        import importlib.util
        spec = importlib.util.spec_from_file_location("sm70_gdn_decode_ops", str(so_path))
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
            stale_baton = build_dir / "lock"
            if stale_baton.exists():
                stale_baton.unlink(missing_ok=True)
            _EXT = load(
                name="sm70_gdn_decode_ops",
                sources=[str(src)],
                build_directory=str(build_dir),
                extra_cuda_cflags=[
                    "-O3",
                    "-gencode=arch=compute_70,code=sm_70",
                    "-std=c++17",
                ],
                verbose=False,
            )
    except Exception as exc:
        logger.warning("Failed to build SM70 GDN decode extension: %s", exc)
        _EXT_FAILED = True
        return None
    return _EXT


def replay_ssm_enabled() -> bool:
    global _ENV_GDN_REPLAY_SSM
    if _ENV_GDN_REPLAY_SSM is None:
        _ENV_GDN_REPLAY_SSM = os.environ.get("SGLANG_SM70_GDN_REPLAY_SSM", "1") != "0"
    if not _ENV_GDN_REPLAY_SSM or not enabled():
        return False
    ext = _load_ext()
    return ext is not None and hasattr(ext, "mamba_state_replay_commit_all")


def use_replay_ssm_for_verify(
    ssm_states: Optional[torch.Tensor],
    inter_ssm: Optional[torch.Tensor],
    disable_state_update: bool = True,
    T_step: Optional[int] = None,
) -> bool:
    if not disable_state_update or not replay_ssm_enabled():
        return False
    if (
        ssm_states is None
        or ssm_states.dtype != torch.float16
        or ssm_states.ndim != 4
        or ssm_states.shape[-2:] != (128, 128)
        or inter_ssm is None
        or inter_ssm.dtype != torch.float16
        or inter_ssm.ndim != 5
        or not (1 <= inter_ssm.shape[1] <= 4)
        or inter_ssm.shape[-2:] != (128, 128)
    ):
        return False
    if T_step is not None and not (1 <= T_step <= 4):
        return False
    return True


def can_packed_decode(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: torch.Tensor,
    out: torch.Tensor,
    ssm_state_indices: torch.Tensor,
) -> bool:
    if not enabled():
        return False
    if (
        not (1 <= mixed_qkv.shape[0] <= 8)
        or mixed_qkv.dtype != torch.float16
        or a.dtype != torch.float16
        or b.dtype != torch.float16
        or initial_state.dtype != torch.float16
        or out.dtype != torch.float16
        or A_log.dtype not in (torch.float32, torch.float16)
        or dt_bias.dtype not in (torch.float32, torch.float16)
        or ssm_state_indices.dtype not in (torch.int32, torch.int64)
        or initial_state.ndim != 4
        or initial_state.shape[2] != 128
        or initial_state.shape[3] != 128
        or initial_state.stride(-1) != 1
        or initial_state.stride(-2) != 128
        or initial_state.stride(-3) != 128 * 128
        or not out.is_contiguous()
        or mixed_qkv.stride(-1) != 1
    ):
        return False
    HV = initial_state.shape[1]
    qkv_dim = mixed_qkv.shape[1]
    if qkv_dim <= HV * 128 or (qkv_dim - HV * 128) % 256 != 0:
        return False
    H = (qkv_dim - HV * 128) // 256
    if H <= 0 or HV % H != 0:
        return False
    return _load_ext() is not None


def packed_decode(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    out: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    HV = initial_state.shape[1]
    H = (mixed_qkv.shape[1] - HV * 128) // 256
    _EXT.packed_decode(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        initial_state,
        out,
        ssm_state_indices,
        float(scale),
        int(H),
        int(HV),
        bool(use_qk_l2norm_in_kernel),
    )
    return out, initial_state


def can_verify(
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor,
    intermediate_states_buffer: Optional[torch.Tensor],
    intermediate_state_indices: Optional[torch.Tensor],
    is_kda: bool,
    retrieve_parent_token: Optional[torch.Tensor],
) -> bool:
    if not enabled() or is_kda or retrieve_parent_token is not None or initial_state_source is None or initial_state_indices is None:
        return False
    if (
        q.ndim != 4
        or k.ndim != 4
        or v.ndim != 4
        or q.shape[0] != 1
        or q.shape[-1] != 128
        or k.shape[-1] != 128
        or v.shape[-1] != 128
        or q.dtype != torch.float16
        or k.dtype != torch.float16
        or v.dtype != torch.float16
        or a.dtype != torch.float16
        or b.dtype != torch.float16
        or initial_state_source.dtype != torch.float16
        or A_log.dtype not in (torch.float32, torch.float16)
        or dt_bias.dtype not in (torch.float32, torch.float16)
        or initial_state_indices.dtype not in (torch.int32, torch.int64)
        or q.stride(-1) != 1
        or k.stride(-1) != 1
        or v.stride(-1) != 1
        or initial_state_source.stride(-1) != 1
        or initial_state_source.stride(-2) != 128
    ):
        return False
    H = q.shape[2]
    HV = v.shape[2]
    if H <= 0 or HV % H != 0:
        return False
    if intermediate_states_buffer is not None:
        if (
            intermediate_states_buffer.dtype != torch.float16
            or intermediate_states_buffer.stride(-1) != 1
            or intermediate_states_buffer.stride(-2) != 128
            or intermediate_state_indices is None
            or intermediate_state_indices.dtype != initial_state_indices.dtype
        ):
            return False
    return _load_ext() is not None


def verify(
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    softplus_beta: float,
    softplus_threshold: float,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor,
    scale: Optional[float] = None,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
    disable_state_update: bool = False,
    intermediate_states_buffer: Optional[torch.Tensor] = None,
    intermediate_state_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    B, T, H, K = k.shape
    HV = v.shape[2]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    if scale is None:
        scale = K**-0.5
    out = q.new_empty(v.shape)
    quantize_each_step = (
        intermediate_states_buffer is not None
        and initial_state_source.dtype in (torch.float16, torch.bfloat16)
    )
    _EXT.verify(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        initial_state_source,
        initial_state_indices,
        cu_seqlens,
        intermediate_states_buffer,
        intermediate_state_indices,
        out,
        float(scale),
        float(softplus_beta),
        float(softplus_threshold),
        int(N),
        int(T),
        int(H),
        int(HV),
        bool(use_qk_l2norm_in_kernel),
        bool(disable_state_update),
        bool(quantize_each_step),
        use_replay_ssm_for_verify(
            initial_state_source,
            intermediate_states_buffer,
            disable_state_update=disable_state_update,
        ),
    )
    return out


def wmma_prefill_enabled() -> bool:
    global _ENV_GDN_WMMA_PREFILL
    if _ENV_GDN_WMMA_PREFILL is None:
        _ENV_GDN_WMMA_PREFILL = os.environ.get("SGLANG_SM70_GDN_WMMA_PREFILL", "1") != "0"
    if not _ENV_GDN_WMMA_PREFILL:
        return False
    return enabled()


def can_wmma_prefill(
    q_heads: int,
    value_heads: int,
    state_dtype: torch.dtype,
) -> bool:
    if not wmma_prefill_enabled():
        return False
    if q_heads <= 0 or value_heads <= 0 or (value_heads % q_heads) != 0:
        return False
    if state_dtype not in (torch.float16, torch.float32):
        return False
    ext = _load_ext()
    return ext is not None and hasattr(ext, "wmma_prefill") and hasattr(ext, "prepare_packed")


def prepare_packed(
    mixed_qkv: torch.Tensor,
    gate_a: torch.Tensor,
    gate_b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    q_heads: int,
    value_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = mixed_qkv.shape[0]
    device = mixed_qkv.device
    q = torch.empty((1, tokens, q_heads, 128), dtype=torch.float16, device=device)
    k = torch.empty((1, tokens, q_heads, 128), dtype=torch.float16, device=device)
    g_cumsum = torch.empty((1, tokens, value_heads), dtype=torch.float32, device=device)
    beta = torch.empty((1, tokens, value_heads), dtype=torch.float32, device=device)
    _EXT.prepare_packed(
        mixed_qkv,
        gate_a,
        gate_b,
        a_log,
        dt_bias,
        cu_seqlens,
        chunk_indices,
        q,
        k,
        g_cumsum,
        beta,
        int(q_heads),
        int(value_heads),
    )
    return q, k, g_cumsum, beta


def wmma_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_cumsum: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    chunk_offsets: torch.Tensor,
    output: torch.Tensor,
    checkpoints: torch.Tensor,
    scale: float,
    packed_v: bool,
    store_checkpoints: bool,
) -> None:
    tokens = q.shape[1]
    value_heads = state.shape[1]
    num_chunks = int(chunk_indices.shape[0])
    device = q.device
    w_buf = torch.empty((1, tokens, value_heads, 128), dtype=torch.float16, device=device)
    u_buf = torch.empty((1, tokens, value_heads, 128), dtype=torch.float16, device=device)
    vnew_buf = torch.empty((1, tokens, value_heads, 128), dtype=torch.float16, device=device)
    use_hmma = (
        os.environ.get("SGLANG_SM70_GDN_HMMA_PREFILL", "1") != "0"
        and hasattr(_EXT, "hmma_prefill")
    )
    if use_hmma:
        # Unified [num_chunks, Hv, V=128, K=128] layout: reuse checkpoints directly
        # when store_checkpoints=True (eliminating 33.6 MB/layer duplicate h_buf!).
        h_vk_buf = (
            checkpoints
            if store_checkpoints
            else torch.empty((num_chunks, value_heads, 128, 128), dtype=torch.float16, device=device)
        )
        _EXT.hmma_prefill(
            q,
            k,
            v,
            g_cumsum,
            beta,
            state,
            state_indices,
            cu_seqlens,
            chunk_indices,
            chunk_offsets,
            w_buf,
            u_buf,
            h_vk_buf,
            vnew_buf,
            output,
            float(scale),
            bool(packed_v),
        )
        return
    h_buf = torch.empty((num_chunks, value_heads, 128, 128), dtype=torch.float16, device=device)
    _EXT.wmma_prefill(
        q,
        k,
        v,
        g_cumsum,
        beta,
        state,
        state_indices,
        cu_seqlens,
        chunk_indices,
        chunk_offsets,
        w_buf,
        u_buf,
        h_buf,
        vnew_buf,
        output,
        checkpoints,
        float(scale),
        bool(packed_v),
        bool(store_checkpoints),
    )


def can_rmsnorm_gated_strided(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
) -> bool:
    if not enabled():
        return False
    if (
        x.dtype != torch.float16
        or z.dtype != torch.float16
        or weight.dtype not in (torch.float16, torch.float32)
        or x.ndim != 3
        or z.ndim != 3
        or x.shape != z.shape
        or x.shape[-1] != 128
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or weight.shape != (128,)
        or z.stride(-1) != 1
        or z.stride(1) != 128
        or (z.stride(0) % 4) != 0
    ):
        return False
    ext = _load_ext()
    return ext is not None and hasattr(ext, "rmsnorm_gated_strided")


def rmsnorm_gated_strided(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    use_sigmoid: bool = False,
) -> torch.Tensor:
    y = torch.empty_like(x)
    _EXT.rmsnorm_gated_strided(
        x, z, weight, y, int(x.shape[1]), float(eps), bool(use_sigmoid)
    )
    return y


def can_qsa_qkv_strided_gemma_rmsnorm(
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> bool:
    if not enabled():
        return False
    if (
        head_dim != 256
        or qkv.dtype != torch.float16
        or qkv.ndim != 2
        or not qkv.is_cuda
        or not qkv.is_contiguous()
        or (qkv.stride(0) % 8) != 0
        or qkv.shape[1] < (2 * num_heads + num_kv_heads) * 256
        or qw.dtype not in (torch.float16, torch.float32)
        or kw.dtype != qw.dtype
        or not qw.is_contiguous()
        or not kw.is_contiguous()
        or qw.shape != (256,)
        or kw.shape != (256,)
    ):
        return False
    ext = _load_ext()
    return ext is not None and hasattr(ext, "qsa_qkv_strided_gemma_rmsnorm")


def qsa_qkv_strided_gemma_rmsnorm(
    qkv: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = qkv.shape[0]
    q_out = torch.empty((rows, num_heads * 256), dtype=qkv.dtype, device=qkv.device)
    k_out = torch.empty((rows, num_kv_heads * 256), dtype=qkv.dtype, device=qkv.device)
    _EXT.qsa_qkv_strided_gemma_rmsnorm(
        qkv, qw, kw, q_out, k_out, int(num_heads), int(num_kv_heads), float(eps)
    )
    return q_out, k_out


def mamba_state_scatter_with_mask(
    dst: torch.Tensor,
    src: torch.Tensor,
    dst_indices_raw: torch.Tensor,
    step_indices_raw: torch.Tensor,
) -> bool:
    if (
        not dst.is_cuda
        or not src.is_cuda
        or not dst.is_contiguous()
        or not src.is_contiguous()
        or dst.data_ptr() % 16 != 0
        or src.data_ptr() % 16 != 0
    ):
        return False
    num_layers, dst_req = dst.shape[0], dst.shape[1]
    if num_layers == 0 or dst_req == 0:
        return True
    row_bytes = (dst.numel() // (num_layers * dst_req)) * dst.element_size()
    if row_bytes % 16 != 0:
        return False
    ext = _load_ext()
    if ext is None or not hasattr(ext, "mamba_state_scatter_with_mask"):
        return False
    ext.mamba_state_scatter_with_mask(dst, src, dst_indices_raw, step_indices_raw)
    return True


def can_causal_conv1d_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor | None,
    activation: str | bool | None,
    seq_lens_cpu: list[int] | None,
) -> bool:
    if not enabled():
        return False
    if os.environ.get("SGLANG_SM70_GDN_CUDA_CONV1D", "1") == "0":
        return False
    if (
        seq_lens_cpu is None
        or len(seq_lens_cpu) == 0
        or not x.is_cuda
        or x.dtype != torch.float16
        or x.ndim != 2
        or x.stride(1) != 1
        or (x.shape[1] % 8) != 0
        or (x.stride(0) % 8) != 0
        or (x.data_ptr() % 16) != 0
        or not weight.is_cuda
        or weight.dtype != torch.float16
        or not weight.is_contiguous()
        or weight.shape != (x.shape[1], 4)
        or (weight.data_ptr() % 16) != 0
    ):
        return False
    if bias is not None and (
        not bias.is_cuda
        or bias.dtype != torch.float16
        or not bias.is_contiguous()
        or bias.shape != (x.shape[1],)
        or (bias.data_ptr() % 16) != 0
    ):
        return False
    if conv_states is not None and (
        not conv_states.is_cuda
        or conv_states.dtype != torch.float16
        or conv_states.ndim != 3
        or conv_states.shape[1] != x.shape[1]
        or conv_states.shape[2] < 3
    ):
        return False
    if activation not in (None, False, True, "silu", "swish"):
        return False
    ext = _load_ext()
    return ext is not None and hasattr(ext, "causal_conv1d_fwd")


def causal_conv1d_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor | None,
    query_start_loc: torch.Tensor,
    seq_lens_cpu: list[int],
    cache_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    activation: str | bool | None = "silu",
    pad_slot_id: int = -1,
) -> torch.Tensor:
    out = torch.empty((x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)
    num_seqs = len(seq_lens_cpu)
    max_seqlen = max(seq_lens_cpu) if num_seqs > 0 else 0
    if num_seqs == 0 or max_seqlen <= 0 or x.shape[0] == 0:
        return out
    silu = bool(activation is True or activation in ("silu", "swish"))
    single_seq_exact = bool(num_seqs == 1 and int(seq_lens_cpu[0]) == int(x.shape[0]))
    _EXT.causal_conv1d_fwd(
        x,
        weight,
        bias,
        conv_states,
        query_start_loc,
        cache_indices,
        has_initial_state,
        out,
        int(num_seqs),
        int(max_seqlen),
        single_seq_exact,
        silu,
        int(pad_slot_id),
    )
    return out


# ---------------------------------------------------------------------------
# Wave 3a: 1-CTA-per-head Fused SM70 GDN Verify + RMSNormGated (for N >= 5)
# ---------------------------------------------------------------------------
import threading as _threading

_PENDING_GDN_NORM = _threading.local()


def set_pending_verify_norm(
    z: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    use_sigmoid: bool,
) -> None:
    _PENDING_GDN_NORM.req = (z, norm_w, float(eps), bool(use_sigmoid))
    _PENDING_GDN_NORM.done = False


def get_pending_verify_norm():
    return getattr(_PENDING_GDN_NORM, "req", None)


def mark_pending_verify_norm_done() -> None:
    _PENDING_GDN_NORM.done = True


def consume_pending_verify_norm_done() -> bool:
    done = bool(getattr(_PENDING_GDN_NORM, "done", False))
    _PENDING_GDN_NORM.req = None
    _PENDING_GDN_NORM.done = False
    return done


def can_verify_norm_g1(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    inter_ssm: Optional[torch.Tensor],
    inter_indices: Optional[torch.Tensor],
    z: torch.Tensor,
    norm_w: torch.Tensor,
    H: int,
    HV: int,
    N: int,
    T_step: int,
) -> bool:
    if not enabled() or os.environ.get("SGLANG_SM70_GDN_VERIFY_NORM_G1", "1") == "0":
        return False
    # Benchmark-verified crossover on Volta 80 SMs:
    # N <= 4 -> multi-CTA BV=2/4 + separate rmsnorm_gated is faster (higher SM fill)
    # N >= 5 (N*HV >= 40) -> 1-CTA-per-head fused verify_norm_g1 beats unfused by 3-4 us/layer + kills 30 launches!
    if (
        not ((5 <= N <= 10) or N >= 16)
        or not (1 <= T_step <= 4)
        or H <= 0
        or HV <= 0
        or (HV % H) != 0
        or mixed_qkv.ndim != 2
        or mixed_qkv.shape[0] != N * T_step
        or mixed_qkv.shape[1] != (2 * H + HV) * 128
        or mixed_qkv.dtype != torch.float16
        or mixed_qkv.stride(-1) != 1
        or (mixed_qkv.stride(0) % 4) != 0
        or a.dtype != torch.float16
        or b.dtype != torch.float16
        or A_log.dtype not in (torch.float32, torch.float16)
        or dt_bias.dtype not in (torch.float32, torch.float16)
        or ssm_states.dtype != torch.float16
        or ssm_states.ndim != 4
        or ssm_states.shape[1] != HV
        or ssm_states.shape[2] != 128
        or ssm_states.shape[3] != 128
        or ssm_states.stride(-1) != 1
        or ssm_states.stride(-2) != 128
        or ssm_states.stride(-3) != 16384
        or inter_ssm is None
        or inter_ssm.dtype != torch.float16
        or inter_ssm.ndim != 5
        or inter_ssm.shape[1] < T_step
        or inter_ssm.shape[2] != HV
        or inter_ssm.shape[3] != 128
        or inter_ssm.shape[4] != 128
        or inter_ssm.stride(-1) != 1
        or inter_ssm.stride(-2) != 128
        or inter_ssm.stride(-3) != 16384
        or cache_indices.dtype not in (torch.int32, torch.int64)
        or inter_indices is None
        or inter_indices.dtype != cache_indices.dtype
        or z.dtype != torch.float16
        or z.ndim != 3
        or z.shape != (N * T_step, HV, 128)
        or z.stride(2) != 1
        or z.stride(1) != 128
        or (z.stride(0) % 4) != 0
        or norm_w.dtype not in (torch.float32, torch.float16)
        or not norm_w.is_contiguous()
        or norm_w.shape != (128,)
    ):
        return False
    ext = _load_ext()
    return ext is not None and hasattr(ext, "verify_norm_g1")


def verify_norm_g1(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    inter_ssm: torch.Tensor,
    inter_indices: torch.Tensor,
    z: torch.Tensor,
    norm_w: torch.Tensor,
    scale: float,
    softplus_beta: float,
    softplus_threshold: float,
    norm_eps: float,
    H: int,
    HV: int,
    N: int,
    T_step: int,
    use_sigmoid: bool = False,
) -> torch.Tensor:
    y_out = torch.empty((N * T_step, HV, 128), dtype=torch.float16, device=mixed_qkv.device)
    _EXT.verify_norm_g1(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        inter_ssm,
        inter_indices,
        z,
        norm_w,
        y_out,
        float(scale),
        float(softplus_beta),
        float(softplus_threshold),
        float(norm_eps),
        int(N),
        int(T_step),
        int(H),
        int(HV),
        bool(use_sigmoid),
        True,
        use_replay_ssm_for_verify(ssm_states, inter_ssm, True, T_step),
    )
    return y_out


def can_verify_conv_norm_g1(
    raw_qkv: torch.Tensor,
    conv_states: Optional[torch.Tensor],
    conv_w: Optional[torch.Tensor],
    conv_bias: Optional[torch.Tensor],
    inter_conv_window: Optional[torch.Tensor],
    activation: object,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    inter_ssm: Optional[torch.Tensor],
    inter_indices: Optional[torch.Tensor],
    z: torch.Tensor,
    norm_w: torch.Tensor,
    H: int,
    HV: int,
    N: int,
    T_step: int,
) -> bool:
    global _ENV_GDN_VERIFY_CONV_NORM_G1
    if _ENV_GDN_VERIFY_CONV_NORM_G1 is None:
        _ENV_GDN_VERIFY_CONV_NORM_G1 = (
            os.environ.get("SGLANG_SM70_GDN_VERIFY_CONV_NORM_G1", "1") != "0"
        )
    if not enabled() or not _ENV_GDN_VERIFY_CONV_NORM_G1:
        return False
    dim = (2 * H + HV) * 128
    if (
        N < 5
        or not (1 <= T_step <= 4)
        or H <= 0
        or HV <= 0
        or (HV % H) != 0
        or activation not in (None, False, True, "silu", "swish")
        or raw_qkv.ndim != 2
        or raw_qkv.shape[0] != N * T_step
        or raw_qkv.shape[1] != dim
        or raw_qkv.dtype != torch.float16
        or raw_qkv.stride(-1) != 1
        or conv_states is None
        or conv_states.dtype != torch.float16
        or conv_states.ndim != 3
        or conv_states.shape[1] != dim
        or conv_states.shape[2] != 3
        or conv_w is None
        or conv_w.dtype != torch.float16
        or not conv_w.is_contiguous()
        or conv_w.shape != (dim, 4)
        or (conv_w.data_ptr() & 7) != 0
        or (conv_bias is not None and (conv_bias.dtype != torch.float16 or not conv_bias.is_contiguous() or conv_bias.shape != (dim,)))
        or inter_conv_window is None
        or inter_conv_window.dtype != torch.float16
        or inter_conv_window.ndim != 4
        or inter_conv_window.shape[1] < T_step
        or inter_conv_window.shape[2] != dim
        or inter_conv_window.shape[3] != 3
        or a.dtype != torch.float16
        or b.dtype != torch.float16
        or A_log.dtype not in (torch.float32, torch.float16)
        or dt_bias.dtype not in (torch.float32, torch.float16)
        or ssm_states.dtype != torch.float16
        or ssm_states.ndim != 4
        or ssm_states.shape[1] != HV
        or ssm_states.shape[2] != 128
        or ssm_states.shape[3] != 128
        or ssm_states.stride(-1) != 1
        or ssm_states.stride(-2) != 128
        or ssm_states.stride(-3) != 16384
        or inter_ssm is None
        or inter_ssm.dtype != torch.float16
        or inter_ssm.ndim != 5
        or inter_ssm.shape[1] < T_step
        or inter_ssm.shape[2] != HV
        or inter_ssm.shape[3] != 128
        or inter_ssm.shape[4] != 128
        or inter_ssm.stride(-1) != 1
        or inter_ssm.stride(-2) != 128
        or inter_ssm.stride(-3) != 16384
        or cache_indices.dtype not in (torch.int32, torch.int64)
        or inter_indices is None
        or inter_indices.dtype != cache_indices.dtype
        or z.dtype != torch.float16
        or z.ndim != 3
        or z.shape != (N * T_step, HV, 128)
        or z.stride(2) != 1
        or z.stride(1) != 128
        or (z.stride(0) % 4) != 0
        or norm_w.dtype not in (torch.float32, torch.float16)
        or not norm_w.is_contiguous()
        or norm_w.shape != (128,)
    ):
        return False
    ext = _load_ext()
    return ext is not None and hasattr(ext, "verify_conv_norm_g1")


def verify_conv_norm_g1(
    raw_qkv: torch.Tensor,
    conv_states: torch.Tensor,
    conv_w: torch.Tensor,
    conv_bias: Optional[torch.Tensor],
    inter_conv_window: torch.Tensor,
    activation: object,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    inter_ssm: torch.Tensor,
    inter_indices: torch.Tensor,
    z: torch.Tensor,
    norm_w: torch.Tensor,
    scale: float,
    softplus_beta: float,
    softplus_threshold: float,
    norm_eps: float,
    H: int,
    HV: int,
    N: int,
    T_step: int,
    use_sigmoid: bool = False,
) -> torch.Tensor:
    y_out = torch.empty((N * T_step, HV, 128), dtype=torch.float16, device=raw_qkv.device)
    use_silu = bool(activation is True or activation in ("silu", "swish"))
    _EXT.verify_conv_norm_g1(
        raw_qkv,
        conv_states,
        conv_w,
        conv_bias,
        inter_conv_window,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        inter_ssm,
        inter_indices,
        z,
        norm_w,
        y_out,
        float(scale),
        float(softplus_beta),
        float(softplus_threshold),
        float(norm_eps),
        int(N),
        int(T_step),
        int(H),
        int(HV),
        use_silu,
        bool(use_sigmoid),
        use_replay_ssm_for_verify(ssm_states, inter_ssm, True, T_step),
    )
    return y_out


def can_verify_conv_mw(
    raw_qkv: torch.Tensor,
    conv_states: Optional[torch.Tensor],
    conv_w: Optional[torch.Tensor],
    conv_bias: Optional[torch.Tensor],
    inter_conv_window: Optional[torch.Tensor],
    activation: object,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    inter_ssm: Optional[torch.Tensor],
    inter_indices: Optional[torch.Tensor],
    H: int,
    HV: int,
    N: int,
    T_step: int,
) -> bool:
    global _ENV_GDN_VERIFY_CONV_MW
    if _ENV_GDN_VERIFY_CONV_MW is None:
        _ENV_GDN_VERIFY_CONV_MW = (
            os.environ.get("SGLANG_SM70_GDN_VERIFY_CONV_MW", "1") != "0"
        )
    if not enabled() or not _ENV_GDN_VERIFY_CONV_MW:
        return False
    dim = (2 * H + HV) * 128
    if (
        not (1 <= N <= 4)
        or not (1 <= T_step <= 4)
        or H <= 0
        or HV <= 0
        or (HV % H) != 0
        or activation not in (None, False, True, "silu", "swish")
        or raw_qkv.ndim != 2
        or raw_qkv.shape[0] != N * T_step
        or raw_qkv.shape[1] != dim
        or raw_qkv.dtype != torch.float16
        or raw_qkv.stride(-1) != 1
        or conv_states is None
        or conv_states.dtype != torch.float16
        or conv_states.ndim != 3
        or conv_states.shape[1] != dim
        or conv_states.shape[2] != 3
        or conv_w is None
        or conv_w.dtype != torch.float16
        or not conv_w.is_contiguous()
        or conv_w.shape != (dim, 4)
        or (conv_w.data_ptr() & 7) != 0
        or (conv_bias is not None and (conv_bias.dtype != torch.float16 or not conv_bias.is_contiguous() or conv_bias.shape != (dim,)))
        or inter_conv_window is None
        or inter_conv_window.dtype != torch.float16
        or inter_conv_window.ndim != 4
        or inter_conv_window.shape[1] < T_step
        or inter_conv_window.shape[2] != dim
        or inter_conv_window.shape[3] != 3
        or a.dtype != torch.float16
        or b.dtype != torch.float16
        or A_log.dtype not in (torch.float32, torch.float16)
        or dt_bias.dtype not in (torch.float32, torch.float16)
        or ssm_states.dtype != torch.float16
        or ssm_states.ndim != 4
        or ssm_states.shape[1] != HV
        or ssm_states.shape[2] != 128
        or ssm_states.shape[3] != 128
        or ssm_states.stride(-1) != 1
        or ssm_states.stride(-2) != 128
        or ssm_states.stride(-3) != 16384
        or inter_ssm is None
        or inter_ssm.dtype != torch.float16
        or inter_ssm.ndim != 5
        or inter_ssm.shape[1] < T_step
        or inter_ssm.shape[2] != HV
        or inter_ssm.shape[3] != 128
        or inter_ssm.shape[4] != 128
        or inter_ssm.stride(-1) != 1
        or inter_ssm.stride(-2) != 128
        or inter_ssm.stride(-3) != 16384
        or cache_indices.dtype not in (torch.int32, torch.int64)
        or inter_indices is None
        or inter_indices.dtype != cache_indices.dtype
    ):
        return False
    ext = _load_ext()
    return ext is not None and hasattr(ext, "verify_conv_mw")


def verify_conv_mw(
    raw_qkv: torch.Tensor,
    conv_states: torch.Tensor,
    conv_w: torch.Tensor,
    conv_bias: Optional[torch.Tensor],
    inter_conv_window: torch.Tensor,
    activation: object,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    inter_ssm: torch.Tensor,
    inter_indices: torch.Tensor,
    scale: float,
    softplus_beta: float,
    softplus_threshold: float,
    H: int,
    HV: int,
    N: int,
    T_step: int,
) -> torch.Tensor:
    out = torch.empty((N * T_step, HV, 128), dtype=torch.float16, device=raw_qkv.device)
    use_silu = bool(activation is True or activation in ("silu", "swish"))
    _EXT.verify_conv_mw(
        raw_qkv,
        conv_states,
        conv_w,
        conv_bias,
        inter_conv_window,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        inter_ssm,
        inter_indices,
        out,
        float(scale),
        float(softplus_beta),
        float(softplus_threshold),
        int(N),
        int(T_step),
        int(H),
        int(HV),
        use_silu,
        use_replay_ssm_for_verify(ssm_states, inter_ssm, True, T_step),
    )
    return out


def mamba_state_scatter_all(
    ssm_dst: torch.Tensor,
    ssm_src: torch.Tensor,
    conv_dst: torch.Tensor,
    conv_src: torch.Tensor,
    state_indices: torch.Tensor,
    step_or_commit: torch.Tensor,
    track_indices: Optional[torch.Tensor] = None,
    track_step_or_pre: Optional[torch.Tensor] = None,
    mamba_track_interval: int = 0,
    from_commit_lens: bool = False,
) -> bool:
    if (
        not enabled()
        or not ssm_dst.is_cuda
        or not ssm_src.is_cuda
        or not conv_dst.is_cuda
        or not conv_src.is_cuda
        or not ssm_dst.is_contiguous()
        or not ssm_src.is_contiguous()
        or not conv_dst.is_contiguous()
        or not conv_src.is_contiguous()
        or (ssm_dst.data_ptr() % 16) != 0
        or (ssm_src.data_ptr() % 16) != 0
        or (conv_dst.data_ptr() % 16) != 0
        or (conv_src.data_ptr() % 16) != 0
        or state_indices.dtype not in (torch.int32, torch.int64)
        or step_or_commit.dtype not in (torch.int32, torch.int64)
    ):
        return False
    num_layers, dst_req = ssm_dst.shape[0], ssm_dst.shape[1]
    if num_layers == 0 or dst_req == 0 or step_or_commit.numel() == 0:
        return True
    if conv_dst.shape[0] != num_layers or conv_dst.shape[1] != dst_req:
        return False
    ssm_row_bytes = (ssm_dst.numel() // (num_layers * dst_req)) * ssm_dst.element_size()
    conv_row_bytes = (conv_dst.numel() // (num_layers * dst_req)) * conv_dst.element_size()
    if (ssm_row_bytes % 16) != 0 or (conv_row_bytes % 16) != 0:
        return False
    if track_indices is not None and track_step_or_pre is not None:
        if track_indices.dtype not in (torch.int32, torch.int64) or track_step_or_pre.dtype not in (torch.int32, torch.int64):
            return False
    ext = _load_ext()
    if ext is None or not hasattr(ext, "mamba_state_scatter_all"):
        return False
    ext.mamba_state_scatter_all(
        ssm_dst,
        ssm_src,
        conv_dst,
        conv_src,
        state_indices,
        step_or_commit,
        track_indices,
        track_step_or_pre,
        int(mamba_track_interval),
        bool(from_commit_lens),
    )
    return True


def mamba_state_replay_commit_all(
    ssm_dst: torch.Tensor,
    ssm_src: torch.Tensor,
    conv_dst: torch.Tensor,
    conv_src: torch.Tensor,
    state_indices: torch.Tensor,
    step_or_commit: torch.Tensor,
    track_indices: Optional[torch.Tensor] = None,
    track_step_or_pre: Optional[torch.Tensor] = None,
    mamba_track_interval: int = 0,
    from_commit_lens: bool = False,
) -> bool:
    if (
        not replay_ssm_enabled()
        or not ssm_dst.is_cuda
        or not ssm_src.is_cuda
        or not conv_dst.is_cuda
        or not conv_src.is_cuda
        or not ssm_dst.is_contiguous()
        or not ssm_src.is_contiguous()
        or not conv_dst.is_contiguous()
        or not conv_src.is_contiguous()
        or ssm_dst.dtype != torch.float16
        or ssm_src.dtype != torch.float16
        or ssm_dst.ndim != 5
        or ssm_src.ndim != 6
        or not (1 <= ssm_src.shape[2] <= 4)
        or ssm_dst.shape[-2:] != (128, 128)
        or ssm_src.shape[-2:] != (128, 128)
        or ssm_dst.shape[2] != ssm_src.shape[3]
        or (ssm_dst.data_ptr() % 16) != 0
        or (ssm_src.data_ptr() % 16) != 0
        or (conv_dst.data_ptr() % 16) != 0
        or (conv_src.data_ptr() % 16) != 0
        or state_indices.dtype not in (torch.int32, torch.int64)
        or step_or_commit.dtype not in (torch.int32, torch.int64)
    ):
        return False
    num_layers, dst_req = ssm_dst.shape[0], ssm_dst.shape[1]
    if num_layers == 0 or dst_req == 0 or step_or_commit.numel() == 0:
        return True
    if conv_dst.shape[0] != num_layers or conv_dst.shape[1] != dst_req:
        return False
    conv_row_bytes = (conv_dst.numel() // (num_layers * dst_req)) * conv_dst.element_size()
    if (conv_row_bytes % 16) != 0:
        return False
    if track_indices is not None and track_step_or_pre is not None:
        if track_indices.dtype not in (torch.int32, torch.int64) or track_step_or_pre.dtype not in (torch.int32, torch.int64):
            return False
    ext = _load_ext()
    if ext is None or not hasattr(ext, "mamba_state_replay_commit_all"):
        return False
    ext.mamba_state_replay_commit_all(
        ssm_dst,
        ssm_src,
        conv_dst,
        conv_src,
        state_indices,
        step_or_commit,
        track_indices,
        track_step_or_pre,
        int(mamba_track_interval),
        bool(from_commit_lens),
    )
    return True


def mamba_replay_metadata(
    seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_mamba_map: torch.Tensor,
    state_indices_out: torch.Tensor,
    qsl_out: torch.Tensor,
    fill_val: int,
    bs: int,
    stride: int,
    pad_slot_id: int = -1,
) -> bool:
    if (
        not enabled()
        or bs <= 0
        or bs > 1024
        or not seq_lens.is_cuda
        or not req_pool_indices.is_cuda
        or not req_to_mamba_map.is_cuda
        or not state_indices_out.is_cuda
        or not qsl_out.is_cuda
        or not seq_lens.is_contiguous()
        or not req_pool_indices.is_contiguous()
        or not req_to_mamba_map.is_contiguous()
        or not state_indices_out.is_contiguous()
        or not qsl_out.is_contiguous()
        or seq_lens.dtype not in (torch.int32, torch.int64)
        or req_pool_indices.dtype not in (torch.int32, torch.int64)
        or req_to_mamba_map.dtype not in (torch.int32, torch.int64)
        or state_indices_out.dtype != torch.int32
        or qsl_out.dtype != torch.int32
        or seq_lens.numel() < bs
        or req_pool_indices.numel() < bs
        or state_indices_out.numel() < bs
        or qsl_out.numel() < bs + 1
    ):
        return False
    ext = _load_ext()
    if ext is None or not hasattr(ext, "mamba_replay_metadata"):
        return False
    ext.mamba_replay_metadata(
        seq_lens,
        req_pool_indices,
        req_to_mamba_map,
        state_indices_out,
        qsl_out,
        int(fill_val),
        int(bs),
        int(stride),
        int(pad_slot_id),
    )
    return True
