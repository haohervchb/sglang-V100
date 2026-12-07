"""Optional Flash-V100 grouped Page4 prefill for Qwen's structured QSA indices.

Uses the grouped planner/attention API from 1Cat-vLLM's Flash-V100 fork.
The caller must supply the allocator page size and compressed Page4 selections;
arbitrary token permutations or duplicate selections are not this API's input.
"""

from __future__ import annotations

import importlib.util
import logging
import os
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)
_WORKSPACES = {}
# Largest prefill chunk the grouped route serves; rows are padded to a multiple
# of the eight-query group.
_MAX_GROUPED_ROWS = 8192
_GROUP_ROWS = 8


@lru_cache(maxsize=1)
def load_grouped_qsa_ops():
    default = (
        Path(__file__).resolve().parents[4] / "jit_kernel" / "_sm70_grouped_qsa_v100.so"
    )
    path = Path(os.environ.get("SGLANG_SM70_GROUPED_QSA_LIBRARY", str(default)))
    if not path.is_file():
        logger.warning(
            "Grouped QSA library is missing: %s; retaining native QSA.", path
        )
        return None
    try:
        spec = importlib.util.spec_from_file_location(
            "_sglang_grouped_qsa.flash_attn_v100_cuda", path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if not all(
            hasattr(module, name)
            for name in ["grouped_sparse_page4_plan_fwd", "grouped_sparse_page4_fwd"]
        ):
            raise RuntimeError("Flash-V100 library lacks grouped Page4 bindings")
        if not getattr(module, "sglang_masked_sparse_kv", False):
            logger.warning(
                "Grouped QSA library lacks masked KV-load protection; "
                "rebuild with scripts/setup_v100_grouped_qsa.py. "
                "Retaining native QSA."
            )
            return None
        return module
    except Exception:
        logger.exception(
            "Grouped QSA library could not be loaded; retaining native QSA."
        )
        return None


def can_use_grouped_qsa(q, k, v, indices, page_size):
    return (
        os.environ.get("SGLANG_SM70_QSA_GROUPED_PREFILL", "0") == "1"
        and page_size == 16
        and q.is_cuda
        and q.dtype == torch.float16
        and q.ndim == 3
        and tuple(q.shape[1:]) in ((6, 256), (4, 256))
        and 0 < q.shape[0] <= _MAX_GROUPED_ROWS
        and (
            tuple(indices.shape) == (q.shape[0], 2051)
            or (
                tuple(indices.shape) == (q.shape[0], 512)
                and q.shape[1] == 4
                and os.environ.get("SGLANG_SM70_QSA_HMMA", "1") != "0"
                and os.environ.get("SGLANG_SM70_QSA_G12", "1") != "0"
            )
        )
        and q.is_contiguous()
        and indices.is_contiguous()
        and indices.dtype == torch.int32
        and k.dtype == v.dtype
        and k.dtype in (torch.float16, torch.float8_e5m2)
        and indices.device == q.device
        and k.device == v.device
        and (k.device == q.device or k.is_pinned())
        and k.is_contiguous()
        and v.is_contiguous()
        and k.shape == v.shape
        and tuple(k.shape[1:]) == (1, 256)
        and k.shape[0] % page_size == 0
        and torch.cuda.get_device_capability(q.device) == (7, 0)
    )


@triton.jit
def _prepare_metadata(
    table,
    req,
    lens,
    blocks,
    positions,
    token_to_req,
    STRIDE: tl.constexpr,
    PAGES: tl.constexpr,
    ROWS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    request = tl.load(req).to(tl.int64)
    slot = tl.load(
        table + request * STRIDE + offset * PAGE_SIZE, offset < PAGES, other=0
    )
    tl.store(blocks + offset, slot // PAGE_SIZE, offset < PAGES)
    position = tl.load(lens).to(tl.int64) - ROWS + offset
    tl.store(positions + offset, position, offset < ROWS)
    tl.store(token_to_req + offset, 0, offset < ROWS)


@triton.jit
def _mask_future(
    indices, lens, out, ROWS: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = offset // WIDTH
    column = offset % WIDTH
    visible = tl.load(lens) - ROWS + row + 1
    token = tl.load(indices + offset, offset < ROWS * WIDTH, other=-1)
    valid = (
        (column < tl.minimum(WIDTH, tl.maximum(visible, 0)))
        & (token >= 0)
        & (token < visible)
    )
    tl.store(out + offset, tl.where(valid, token, -1), offset < ROWS * WIDTH)


_WORKSPACES_G12 = {}


def _grouped_qsa_prefill_g12(
    q, k, v, table, req, indices, lens, scale, page_size, hmma_ext, host_kv_cache=None
):
    rows = q.shape[0]
    groups = (rows + 11) // 12
    pages = triton.cdiv(table.shape[1], page_size)
    key = (q.device.index, torch.cuda.current_stream(q.device).cuda_stream, pages)
    cap = _WORKSPACES_G12.get(key)
    if cap is None or cap["rows"] < rows:
        cap_rows = rows if cap is None else max(rows, cap["rows"])
        cap_groups = (cap_rows + 11) // 12
        cap = dict(
            rows=cap_rows,
            blocks=torch.empty((1, pages), dtype=torch.int32, device=q.device),
            positions=torch.empty(cap_rows, dtype=torch.int64, device=q.device),
            token_to_req=torch.empty(cap_rows, dtype=torch.int32, device=q.device),
            pages12=torch.empty((cap_groups, 6160), dtype=torch.int32, device=q.device),
            masks12=torch.empty((cap_groups, 6160), dtype=torch.int64, device=q.device),
            lens12=torch.empty(cap_groups, dtype=torch.int32, device=q.device),
            lse=torch.empty((cap_rows, 4), dtype=torch.float32, device=q.device),
        )
        _WORKSPACES_G12[key] = cap
    _prepare_metadata[(triton.cdiv(max(rows, pages), 256),)](
        table,
        req,
        lens,
        cap["blocks"],
        cap["positions"][:rows],
        cap["token_to_req"][:rows],
        table.stride(0),
        pages,
        rows,
        page_size,
        256,
    )
    seq_len_i32 = lens.to(dtype=torch.int32).contiguous()
    output = torch.empty_like(q)
    k_raw = k.view(torch.uint8) if k.dtype == torch.float8_e5m2 else k
    v_raw = v.view(torch.uint8) if v.dtype == torch.float8_e5m2 else v
    if not k.is_cuda and host_kv_cache is not None and hasattr(hmma_ext, "plan_g12"):
        hmma_ext.plan_g12(
            indices,
            cap["blocks"],
            seq_len_i32,
            cap["pages12"][:groups],
            cap["masks12"][:groups],
            cap["lens12"][:groups],
            rows,
            page_size,
            pages,
        )
        k4_host = k_raw.view(-1, 4, 1, 256)
        v4_host = v_raw.view(-1, 4, 1, 256)
        env_stage = os.environ.get("SGLANG_SM70_QSA_HOST_KV_STAGE_PAGES", "").strip()
        if env_stage:
            max_stage = int(env_stage)
        else:
            # Dynamically size transient staging cap based on TRUE free VRAM
            # (driver free + PyTorch reserved-but-unallocated cache blocks!).
            free_b, total_b = torch.cuda.mem_get_info(q.device)
            cached_free = max(
                0,
                torch.cuda.memory_reserved(q.device)
                - torch.cuda.memory_allocated(q.device),
            )
            cap_str = os.environ.get("SGLANG_V100_VRAM_CAP_GIB", "").strip()
            if cap_str:
                cap_b = int(float(cap_str) * (1 << 30))
                live_used = max(0, (total_b - free_b) - cached_free)
                avail_b = max(0, cap_b - live_used)
            else:
                avail_b = free_b + cached_free
            # Cap transient staging at 65,536 pages (128 MiB) on 16 GB cards so
            # physical nvidia-smi stays strictly below 16,128 MiB even at 1M context!
            eff_total = cap_b if cap_str else total_b
            if eff_total > (20 << 30) and avail_b >= (640 << 20):
                max_stage = 131072
            elif avail_b >= (240 << 20):
                max_stage = 65536
            else:
                max_stage = 32768

        def _run_staged_slice(g0, g1, depth=0):
            p_sl = cap["pages12"][g0:g1]
            m_sl = cap["masks12"][g0:g1]
            l_sl = cap["lens12"][g0:g1]
            try:
                u, sk, sv = host_kv_cache.stage_g12(
                    k_raw, v_raw, p_sl, l_sl, max_staged_pages=max_stage
                )
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                sk, sv, u = None, None, max_stage + 1
            if sk is not None:
                hmma_ext.attn_g12(
                    q[g0 * 12 : g1 * 12],
                    sk,
                    sv,
                    p_sl,
                    m_sl,
                    l_sl,
                    output[g0 * 12 : g1 * 12],
                    cap["lse"][g0 * 12 : g1 * 12],
                    float(scale),
                )
                del sk, sv
            elif depth < 3 and (g1 - g0) > 1:
                mid = (g0 + g1) // 2
                _run_staged_slice(g0, mid, depth + 1)
                _run_staged_slice(mid, g1, depth + 1)
            else:
                # Direct UVA fallback: avoids multi-level PCIe re-fetch thrash on
                # extreme 520K-1M zero-locality chunks (pages12 is untouched when u > max_stage!)
                hmma_ext.attn_g12(
                    q[g0 * 12 : g1 * 12],
                    k4_host,
                    v4_host,
                    p_sl,
                    m_sl,
                    l_sl,
                    output[g0 * 12 : g1 * 12],
                    cap["lse"][g0 * 12 : g1 * 12],
                    float(scale),
                )

        _run_staged_slice(0, groups, 0)
    else:
        k4 = k_raw.view(-1, 4, 1, 256)
        v4 = v_raw.view(-1, 4, 1, 256)
        hmma_ext.fwd_g12(
            q,
            k4,
            v4,
            indices,
            cap["blocks"],
            seq_len_i32,
            cap["pages12"][:groups],
            cap["masks12"][:groups],
            cap["lens12"][:groups],
            output,
            cap["lse"][:rows],
            page_size,
            pages,
            float(scale),
        )
    logger.info_once(
        "SM70 QSA grouped-12 Page4 prefill active (2 CTAs/SM, fused GPU hash planner)."
    )
    return output


def grouped_qsa_prefill(
    q, k, v, table, req, indices, lens, scale, page_size=16,
    host_kv_cache=None, layer_offset: int = 0,
):
    """Read a paged FP16/E5M2 cache using up to 512 full Page4 groups plus their tail."""
    if (
        q.shape[1] == 4
        and os.environ.get("SGLANG_SM70_QSA_HMMA", "1") != "0"
        and os.environ.get("SGLANG_SM70_QSA_G12", "1") != "0"
    ):
        from sglang.jit_kernel import sm70_grouped_qsa_hmma as _hmma_qsa

        hmma_ext = _hmma_qsa.load_ext()
        if hmma_ext is not None and hasattr(hmma_ext, "fwd_g12"):
            return _grouped_qsa_prefill_g12(
                q, k, v, table, req, indices, lens, scale, page_size, hmma_ext,
                host_kv_cache=host_kv_cache,
            )
    if indices.shape[1] != 2051:
        return None
    ops = load_grouped_qsa_ops()
    if ops is None:
        return None
    pad = (-q.shape[0]) % _GROUP_ROWS
    if pad:
        # Rows are the last `rows` positions of the request, so lead with copies
        # of the first row (its position stays valid after masking) and drop
        # their outputs.
        q = torch.cat([q[:1].expand(pad, -1, -1), q]).contiguous()
        indices = torch.cat([indices[:1].expand(pad, -1), indices]).contiguous()
        output = grouped_qsa_prefill(
            q, k, v, table, req, indices, lens, scale, page_size
        )
        return None if output is None else output[pad:]
    rows = q.shape[0]
    assert rows > 0 and rows % 8 == 0 and indices.shape == (rows, 2051)
    assert page_size == 16 and k.shape[0] % page_size == 0
    assert q.is_contiguous() and indices.is_contiguous()
    assert req.numel() == lens.numel() == 1
    assert all(t.device == q.device for t in (k, v, table, req, indices, lens))
    heads = q.shape[1]
    groups = rows // 8
    pages = triton.cdiv(table.shape[1], page_size)
    # One workspace per (device, stream, pages, heads), sized for the largest row
    # count seen so far; ragged chunks use leading slices instead of keeping a
    # separate allocation per distinct row count.
    key = (q.device.index, torch.cuda.current_stream(q.device).cuda_stream, pages, heads)
    capacity = _WORKSPACES.get(key)
    if capacity is None or capacity["rows"] < rows:
        cap = rows if capacity is None else max(rows, capacity["rows"])
        cap_groups = cap // 8
        capacity = dict(
            rows=cap,
            blocks=torch.empty((1, pages), dtype=torch.int32, device=q.device),
            positions=torch.empty(cap, dtype=torch.int64, device=q.device),
            token_to_req=torch.empty(cap, dtype=torch.int32, device=q.device),
            selected=torch.empty((cap, 2051), dtype=torch.int32, device=q.device),
            grouped_pages=torch.empty(
                (cap_groups, 4160), dtype=torch.int32, device=q.device
            ),
            masks=torch.empty(
                (cap_groups, 4160), dtype=torch.uint32, device=q.device
            ),
            lengths=torch.empty(cap_groups, dtype=torch.int32, device=q.device),
            lse=torch.empty((cap, heads), dtype=torch.float32, device=q.device),
        )
        _WORKSPACES[key] = capacity
    workspace = dict(
        blocks=capacity["blocks"],
        positions=capacity["positions"][:rows],
        token_to_req=capacity["token_to_req"][:rows],
        selected=capacity["selected"][:rows],
        grouped_pages=capacity["grouped_pages"][:groups],
        masks=capacity["masks"][:groups],
        lengths=capacity["lengths"][:groups],
        lse=capacity["lse"][:rows],
    )
    _prepare_metadata[(triton.cdiv(max(rows, pages), 256),)](
        table,
        req,
        lens,
        workspace["blocks"],
        workspace["positions"],
        workspace["token_to_req"],
        table.stride(0),
        pages,
        rows,
        page_size,
        256,
    )
    _mask_future[(triton.cdiv(rows * 2051, 256),)](
        indices, lens, workspace["selected"], rows, 2051, 256
    )
    sequence_lengths = lens.to(dtype=torch.int32).contiguous()
    ops.grouped_sparse_page4_plan_fwd(
        workspace["selected"],
        workspace["blocks"],
        workspace["token_to_req"],
        workspace["positions"],
        sequence_lengths,
        workspace["grouped_pages"],
        workspace["masks"],
        workspace["lengths"],
        page_size,
        page_size // 4,
        k.shape[0] // page_size,
    )
    output = torch.empty_like(q)
    k_raw = k.view(torch.uint8) if k.dtype == torch.float8_e5m2 else k
    v_raw = v.view(torch.uint8) if v.dtype == torch.float8_e5m2 else v
    k4 = k_raw.view(-1, 4, 1, 256)
    v4 = v_raw.view(-1, 4, 1, 256)
    used_standalone_hmma = False
    if os.environ.get("SGLANG_SM70_QSA_HMMA", "1") != "0":
        from sglang.jit_kernel import sm70_grouped_qsa_hmma as _hmma_qsa

        hmma_ext = _hmma_qsa.load_ext()
        if hmma_ext is not None and hmma_ext.supported(
            q,
            k4,
            v4,
            output,
            workspace["grouped_pages"],
            workspace["masks"],
            workspace["lengths"],
            workspace["lse"],
        ):
            hmma_ext.fwd(
                q,
                k4,
                v4,
                output,
                workspace["grouped_pages"],
                workspace["masks"],
                workspace["lengths"],
                workspace["lse"],
                float(scale),
            )
            used_standalone_hmma = True
    if not used_standalone_hmma:
        if k.dtype == torch.float8_e5m2:
            return None
        if heads != 6:
            return None
        ops.grouped_sparse_page4_fwd(
            q,
            k4,
            v4,
            output,
            workspace["grouped_pages"],
            workspace["masks"],
            workspace["lengths"],
            workspace["lse"],
            float(scale),
        )
    logger.info_once(
        "SM70 QSA grouped Page4 prefill active: eight queries share selected KV pages."
    )
    return output
