"""SM70 (Tesla V100) Active QSA Host-RAM KV Pool + 4-Way GPU Block Cache.

Allows 4x16 GB (and 2x32 GB) Tesla V100 setups to serve a SINGLE active
1,048,576-token prompt (with DFlash2 + Vision + Tools) by keeping the tiny
QSA compressed indexer (~640 MiB/GPU for 1M tokens) and a 4-way set-associative
GPU hot page cache (~160 MiB/GPU) in VRAM while storing the full FP8 E5M2 KV
pool in pinned Host RAM (zero-copy CUDA UVA).
"""

from __future__ import annotations

import fcntl
import importlib.util
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

_SRC_PATH = Path(__file__).resolve().parent / "csrc" / "sm70_qsa_host_kv.cu"
_EXT = None
_LOAD_ATTEMPTED = False


def sm70_qsa_host_kv_enabled() -> bool:
    return os.environ.get("SGLANG_SM70_QSA_HOST_KV", "0") == "1"


def _dlopen_prebuilt_so(so_path: Path):
    spec = importlib.util.spec_from_file_location(
        "sglang_sm70_qsa_host_kv_v100", str(so_path)
    )
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_host_kv_ext():
    global _EXT, _LOAD_ATTEMPTED
    if _EXT is not None:
        return _EXT
    if _LOAD_ATTEMPTED:
        return None
    _LOAD_ATTEMPTED = True
    if not _SRC_PATH.is_file():
        logger.warning("SM70 QSA host-KV CUDA source not found: %s", _SRC_PATH)
        return None

    build_dir = Path(
        os.environ.get(
            "SGLANG_SM70_QSA_HOST_KV_BUILD_DIR",
            "/tmp/sglang_sm70_qsa_host_kv",
        )
    )
    so_path = build_dir / "sglang_sm70_qsa_host_kv_v100.so"
    src_mtime = _SRC_PATH.stat().st_mtime
    if so_path.is_file() and so_path.stat().st_mtime >= src_mtime:
        try:
            mod = _dlopen_prebuilt_so(so_path)
            if mod is not None:
                _EXT = mod
                return _EXT
        except Exception:
            logger.exception("Prebuilt sm70_qsa_host_kv load failed; rebuilding")

    from torch.utils.cpp_extension import load_inline

    build_dir.mkdir(parents=True, exist_ok=True)
    lock_path = build_dir / ".build.lock"
    try:
        with open(lock_path, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            if so_path.is_file() and so_path.stat().st_mtime >= src_mtime:
                mod = _dlopen_prebuilt_so(so_path)
                if mod is not None:
                    _EXT = mod
                    return _EXT
            stale = build_dir / "lock"
            if stale.exists():
                stale.unlink(missing_ok=True)
            _EXT = load_inline(
                name="sglang_sm70_qsa_host_kv_v100",
                cpp_sources="",
                cuda_sources=_SRC_PATH.read_text(),
                functions=None,
                is_python_module=True,
                verbose=False,
                build_directory=str(build_dir),
                extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"],
            )
    except Exception:
        logger.exception("Failed to build SM70 QSA host-KV CUDA extension")
        return None
    return _EXT


class SM70HostKVDeviceCache:
    """Per-pool 4-way set-associative GPU page cache backing pinned Host-RAM KV."""

    @torch.inference_mode(False)
    def __init__(
        self,
        *,
        num_layers: int,
        head_num: int,
        head_dim: int,
        store_dtype: torch.dtype,
        device: torch.device,
        cache_tokens: int = 32768,
        max_overflow_pages: int = 0,
        max_batch_rows: int = 64,
        max_topk: int = 2064,
    ):
        if head_num != 1:
            raise ValueError(f"SM70HostKVDeviceCache expects head_num=1, got {head_num}")
        # Round cache pages (4 tokens each) down to a power-of-two number of 8-way sets
        raw_pages = max(256, int(cache_tokens) // 4)
        num_sets = 1 << max(5, (raw_pages // 8).bit_length() - 1)
        self.num_sets = num_sets
        self.num_cache_pages = num_sets * 8
        self.max_overflow_pages = int(max_overflow_pages)
        self.total_gpu_pages = self.num_cache_pages + self.max_overflow_pages
        self.total_gpu_tokens = self.total_gpu_pages * 4
        self.num_layers = int(num_layers)
        self.head_num = int(head_num)
        self.head_dim = int(head_dim)
        self.store_dtype = store_dtype
        self.device = torch.device(device)

        # Per-layer GPU hot page cache buffers [total_gpu_tokens, 1, head_dim]
        self.gpu_k_cache: List[torch.Tensor] = [
            torch.zeros(
                (self.total_gpu_tokens, head_num, head_dim),
                dtype=store_dtype,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]
        self.gpu_v_cache: List[torch.Tensor] = [
            torch.zeros(
                (self.total_gpu_tokens, head_num, head_dim),
                dtype=store_dtype,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]
        self.cache_tags: List[torch.Tensor] = [
            torch.full((self.num_cache_pages,), -1, dtype=torch.int32, device=self.device)
            for _ in range(self.num_layers)
        ]
        self.cache_stamps: List[torch.Tensor] = [
            torch.zeros((self.num_cache_pages,), dtype=torch.int32, device=self.device)
            for _ in range(self.num_layers)
        ]
        self.step_counters: List[torch.Tensor] = [
            torch.zeros((1,), dtype=torch.int32, device=self.device)
            for _ in range(self.num_layers)
        ]
        # [calls, unique_fetched_pages, overflow_allocs]
        self.stats_accum: List[torch.Tensor] = [
            torch.zeros((3,), dtype=torch.int32, device=self.device)
            for _ in range(self.num_layers)
        ]

        # Lightweight miss-tracking workspace for fused direct-UVA-on-miss kernels (~64 KB total!)
        self.max_batch_rows = int(max_batch_rows)
        self.max_topk = int(max_topk)
        self.miss_pages = torch.empty((4096,), dtype=torch.int32, device=self.device)
        self.miss_k_buf = torch.empty(
            (4096, head_num, head_dim), dtype=store_dtype, device=self.device
        )
        self.miss_v_buf = torch.empty(
            (4096, head_num, head_dim), dtype=store_dtype, device=self.device
        )
        self.fetch_page_ids = torch.empty((4096,), dtype=torch.int32, device=self.device)
        self.fetch_dst_pages = torch.empty((4096,), dtype=torch.int32, device=self.device)
        self.counters = torch.zeros((4,), dtype=torch.int32, device=self.device)
        # Legacy resolve workspace allocated lazily only if resolve_qsa/resolve_window called
        self._legacy_ws: Optional[Dict[str, torch.Tensor]] = None

        # Lazy g12 prefill staging workspace
        self._g12_ws: Optional[Dict[str, torch.Tensor]] = None
        # Per-layer monotonic slot version counter for incremental GPU prefill staging
        self.slot_ver: List[Optional[torch.Tensor]] = [None] * self.num_layers

        vram_mb = (
            self.num_layers
            * 2
            * self.total_gpu_tokens
            * head_dim
            * store_dtype.itemsize
            / (1024 * 1024)
        )
        logger.info(
            "SM70 Host-KV GPU cache initialized: %d layers x %d cached tokens (%d sets x 8 ways + %d overflow pages), %.1f MiB VRAM (D=%d, dtype=%s).",
            self.num_layers,
            self.num_cache_pages * 4,
            self.num_sets,
            self.max_overflow_pages,
            vram_mb,
            self.head_dim,
            self.store_dtype,
        )

    def clear_cache(self) -> None:
        for li in range(self.num_layers):
            self.cache_tags[li].fill_(-1)
            self.cache_stamps[li].zero_()
            if self.slot_ver[li] is not None:
                self.slot_ver[li].add_(1)

    def get_slot_ver(self, layer_offset: int, host_cap: int) -> torch.Tensor:
        sv = self.slot_ver[layer_offset]
        if sv is None or sv.shape[0] < host_cap:
            sv = torch.ones((host_cap,), dtype=torch.int32, device=self.device)
            self.slot_ver[layer_offset] = sv
        return sv

    def get_stats(self) -> Tuple[int, int, int]:
        calls = sum(int(x[0].item()) for x in self.stats_accum)
        fetches = sum(int(x[1].item()) for x in self.stats_accum)
        overflows = sum(int(x[2].item()) for x in self.stats_accum)
        return calls, fetches, overflows

    def write(
        self,
        layer_offset: int,
        key: torch.Tensor,
        value: torch.Tensor,
        host_k: torch.Tensor,
        host_v: torch.Tensor,
        locations: torch.Tensor,
        k_scale: Optional[torch.Tensor] = None,
        v_scale: Optional[torch.Tensor] = None,
        commit_lens: Optional[torch.Tensor] = None,
        block_size: int = 1,
    ) -> None:
        ext = load_host_kv_ext()
        assert ext is not None, "sm70_qsa_host_kv extension unavailable"
        sv = self.get_slot_ver(layer_offset, int(host_k.shape[0]))
        ext.write(
            key.contiguous(),
            value.contiguous(),
            host_k,
            host_v,
            self.gpu_k_cache[layer_offset],
            self.gpu_v_cache[layer_offset],
            self.cache_tags[layer_offset],
            locations.to(dtype=torch.int64).contiguous(),
            k_scale,
            v_scale,
            commit_lens.to(dtype=torch.int32).contiguous() if commit_lens is not None else None,
            int(block_size),
            sv,
        )

    def resolve_qsa(
        self,
        layer_offset: int,
        host_k: torch.Tensor,
        host_v: torch.Tensor,
        req_to_token: torch.Tensor,
        req_indices: torch.Tensor,
        indices: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ext = load_host_kv_ext()
        assert ext is not None, "sm70_qsa_host_kv extension unavailable"
        bs, topk = int(indices.shape[0]), int(indices.shape[1])
        assert bs <= self.max_batch_rows and topk <= self.max_topk, (
            f"resolve_qsa exceeded workspace: ({bs}, {topk}) > ({self.max_batch_rows}, {self.max_topk})"
        )
        # Slice a contiguous [bs, topk] view inside preallocated workspace (CUDA-graph safe!)
        resolved = self.resolved_slots.view(-1)[: bs * topk].view(bs, topk)
        ext.resolve_qsa(
            host_k,
            host_v,
            self.gpu_k_cache[layer_offset],
            self.gpu_v_cache[layer_offset],
            self.cache_tags[layer_offset],
            self.cache_stamps[layer_offset],
            self.step_counters[layer_offset],
            req_to_token.to(dtype=torch.int32),
            req_indices.to(dtype=torch.int32),
            indices.to(dtype=torch.int32),
            seq_lens.to(dtype=torch.int32),
            resolved,
            self.raw_miss_pages,
            self.fetch_page_ids,
            self.fetch_dst_pages,
            self.overflow_keys,
            self.overflow_slots,
            self.counters,
            self.stats_accum[layer_offset],
        )
        return self.gpu_k_cache[layer_offset], self.gpu_v_cache[layer_offset], resolved

    def resolve_window(
        self,
        layer_offset: int,
        host_k: torch.Tensor,
        host_v: torch.Tensor,
        req_to_token: torch.Tensor,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        draft_tokens: int,
        sliding_window_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ext = load_host_kv_ext()
        assert ext is not None, "sm70_qsa_host_kv extension unavailable"
        bs = int(prefix_lens.numel())
        win_stride = int(sliding_window_size) + int(draft_tokens)
        assert bs <= self.max_batch_rows and win_stride <= self.max_topk, (
            f"resolve_window exceeded workspace: ({bs}, {win_stride}) > ({self.max_batch_rows}, {self.max_topk})"
        )
        resolved = self.resolved_slots.view(-1)[: bs * win_stride].view(bs, win_stride)
        ext.resolve_window(
            host_k,
            host_v,
            self.gpu_k_cache[layer_offset],
            self.gpu_v_cache[layer_offset],
            self.cache_tags[layer_offset],
            self.cache_stamps[layer_offset],
            self.step_counters[layer_offset],
            req_to_token.to(dtype=torch.int32),
            req_pool_indices.to(dtype=torch.int32),
            prefix_lens.to(dtype=torch.int32),
            int(draft_tokens),
            int(sliding_window_size),
            resolved,
            self.raw_miss_pages,
            self.fetch_page_ids,
            self.fetch_dst_pages,
            self.overflow_keys,
            self.overflow_slots,
            self.counters,
            self.stats_accum[layer_offset],
        )
        return self.gpu_k_cache[layer_offset], self.gpu_v_cache[layer_offset], resolved

    def stage_g12(
        self,
        host_k: torch.Tensor,
        host_v: torch.Tensor,
        pages12: torch.Tensor,
        lens12: torch.Tensor,
        max_staged_pages: int = 65536,
    ) -> Tuple[int, Optional[torch.Tensor], Optional[torch.Tensor]]:
        ext = load_host_kv_ext()
        assert ext is not None, "sm70_qsa_host_kv extension unavailable"
        if self._g12_ws is None or self._g12_ws["unique_pages"].shape[0] < max_staged_pages:
            # 4x load-factor open-addressing HT: 262,144 entries = 2 MiB total persistent!
            ht_size = 1 << max(16, (max_staged_pages * 4 - 1).bit_length())
            with torch.inference_mode(False):
                self._g12_ws = {
                    "ht_keys": torch.empty((ht_size,), dtype=torch.int32, device=self.device),
                    "ht_vals": torch.empty((ht_size,), dtype=torch.int32, device=self.device),
                    "unique_pages": torch.empty((max_staged_pages,), dtype=torch.int32, device=self.device),
                    "unique_count": torch.zeros((1,), dtype=torch.int32, device=self.device),
                }
        ws = self._g12_ws
        u = int(
            ext.stage_g12_plan(
                pages12,
                lens12,
                ws["ht_keys"],
                ws["ht_vals"],
                ws["unique_pages"],
                ws["unique_count"],
                int(max_staged_pages),
            )
        )
        if u > max_staged_pages:
            return u, None, None
        # Round to power-of-2 buckets (4K..max_staged_pages) so PyTorch reuses
        # the exact same slab cleanly with zero segment fragmentation!
        if u <= 4096:
            alloc_u = 4096
        elif u <= 16384:
            alloc_u = 16384
        elif u <= 32768:
            alloc_u = 32768
        elif u <= 65536:
            alloc_u = 65536
        else:
            alloc_u = min(max_staged_pages, 1 << (u - 1).bit_length())
        sk = torch.empty(
            (alloc_u, 4, self.head_num, self.head_dim),
            dtype=self.store_dtype,
            device=self.device,
        )
        sv = torch.empty(
            (alloc_u, 4, self.head_num, self.head_dim),
            dtype=self.store_dtype,
            device=self.device,
        )
        if u > 0:
            ext.stage_g12_fetch(host_k, host_v, ws["unique_pages"], sk, sv, u)
        return u, sk, sv
