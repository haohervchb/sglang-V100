"""Instant Pre-Packed Binary Rank Weight Loader (`.v100w`) for SM70 (4x V100).

Inspired by Gaudi2 `ep4w_loader.cpp` / `pack_weights.py`:
  - First boot (cold): after normal `load_weights` + Marlin NVFP4 repack + Branch-HC
    sharding + W8A16 quantization, snapshots each rank's exact post-processed GPU/CPU
    tensors into a 4096-byte aligned binary pack (`<model_cls>_<sig10>_r<rank>.v100w`).
    Writes are serialized per rank by default (`SGLANG_SM70_V100W_SERIAL_SAVE=1`) and
    coalesced into 64 MiB chunks to avoid multi-writer thrashing on single-SSD hosts.
  - Subsequent boots (instant): skips safetensors deserialization, skips Marlin repack,
    streams the entire ~18.6 GiB/GPU contiguous slab directly into V100 HBM via a C++
    4-thread `pread()` + double-buffered 64 MiB pinned H2D pipeline, AND concurrently
    streams pinned CPU tables (e.g. 11.92 GiB PLE FP8 table) directly into their
    existing CUDA-pinned host buffers (~3-5s total from page cache vs 115s!).
"""

from __future__ import annotations

import concurrent.futures
import fcntl
import gc
import hashlib
import json
import logging
import os
import shutil
import struct
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load

logger = logging.getLogger(__name__)

_MAGIC = b"V100W002"
_VERSION = 2
_HEADER_FMT = "<8sIIQQQQQQ"  # magic, ver, flags, man_off, man_len, gpu_off, gpu_bytes, cpu_off, cpu_bytes
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)  # 64 bytes
assert _HEADER_SIZE == 64

_EXT = None
_EXT_FAILED = False

_DTYPE_TO_STR: dict[torch.dtype, str] = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.float64: "float64",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.int16: "int16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.bool: "bool",
}
if hasattr(torch, "float8_e4m3fn"):
    _DTYPE_TO_STR[torch.float8_e4m3fn] = "float8_e4m3fn"
if hasattr(torch, "float8_e5m2"):
    _DTYPE_TO_STR[torch.float8_e5m2] = "float8_e5m2"
_STR_TO_DTYPE: dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_STR.items()}


def enabled() -> bool:
    if os.environ.get("SGLANG_SM70_FAST_PACK", "0") != "1":
        return False
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(torch.cuda.current_device()) == (7, 0)


def pack_dir() -> Path:
    explicit = os.environ.get("SGLANG_SM70_FAST_PACK_DIR")
    if explicit:
        return Path(explicit)
    legacy = Path(os.path.expanduser("~/.cache/sglang-v100/qwen38-v56-packs"))
    if legacy.is_dir() and any(legacy.glob("*.v100w")):
        return legacy
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    return Path(hf_home) / "v100w-packs"


def _load_ext():
    global _EXT, _EXT_FAILED
    if _EXT is not None:
        return _EXT
    if _EXT_FAILED:
        return None
    src = Path(__file__).resolve().parent / "csrc" / "sm70_v100w_loader.cpp"
    env_dir = os.environ.get("SGLANG_SM70_V100W_BUILD_DIR")
    if env_dir:
        build_dir = Path(env_dir)
    elif Path("/opt/sglang-v100-prebuilt/v100w").is_dir():
        build_dir = Path("/opt/sglang-v100-prebuilt/v100w")
    else:
        import tempfile
        home_cache = Path(os.path.expanduser("~/.cache/sglang-v100/sm70_v100w_loader"))
        try:
            home_cache.mkdir(parents=True, exist_ok=True)
            build_dir = home_cache if os.access(home_cache, os.W_OK) else Path(tempfile.gettempdir()) / "sglang-v100-cache" / "sm70_v100w_loader"
        except OSError:
            build_dir = Path(tempfile.gettempdir()) / "sglang-v100-cache" / "sm70_v100w_loader"
    so_path = build_dir / "sm70_v100w_loader_ops.so"
    if so_path.is_file() and (not src.is_file() or so_path.stat().st_mtime >= src.stat().st_mtime):
        import importlib.util
        spec = importlib.util.spec_from_file_location("sm70_v100w_loader_ops", str(so_path))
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
                name="sm70_v100w_loader_ops",
                sources=[str(src)],
                with_cuda=True,
                build_directory=str(build_dir),
                extra_cflags=["-O3", "-std=c++17", "-pthread"],
                extra_ldflags=["-pthread"],
                verbose=False,
            )
    except Exception as exc:
        logger.warning("Failed to build SM70 v100w loader extension: %s", exc)
        _EXT_FAILED = True
        return None
    return _EXT


def _is_computed_rope_buffer(name: str) -> bool:
    # RotaryEmbedding instances are cached globally in _ROPE_DICT across target
    # and MTP draft models; their persistent=False cos_sin_cache buffers are
    # deterministically initialized on GPU in <2 ms and captured by target CUDA
    # graphs before the draft model loads. Never overwrite or free them.
    return name.endswith((
        ".cos_sin_cache",
        ".short_cos_sin_cache",
        ".long_cos_sin_cache",
        ".long_short_cos_sin_cache",
    ))


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def _build_signature(model: nn.Module, model_config: Any) -> dict[str, Any]:
    from sglang.srt.distributed.parallel_state import get_tp_group

    tp_group = get_tp_group()
    tp_rank = int(tp_group.rank_in_group)
    tp_size = int(tp_group.world_size)
    ep_size = int(getattr(model_config, "ep_size", 1) or 1)
    try:
        from sglang.srt.layers.dp_attention import get_attention_tp_rank, get_attention_tp_size
        attn_tp_rank = int(get_attention_tp_rank())
        attn_tp_size = int(get_attention_tp_size())
    except Exception:
        attn_tp_rank, attn_tp_size = tp_rank, tp_size
    try:
        from sglang.srt.distributed.parallel_state import (
            get_moe_expert_parallel_rank,
            get_moe_expert_parallel_world_size,
        )
        ep_rank = int(get_moe_expert_parallel_rank())
        ep_size = int(get_moe_expert_parallel_world_size())
    except Exception:
        ep_rank = 0

    raw_mp = str(getattr(model_config, "model_path", "") or "")
    raw_rev = str(getattr(model_config, "revision", "") or "")
    if "/hub/models--" in raw_mp:
        tail = raw_mp.split("/hub/models--", 1)[1]
        if "/snapshots/" in tail:
            org_repo, snap_rest = tail.split("/snapshots/", 1)
            raw_mp = org_repo.replace("--", "/", 1)
            raw_rev = raw_rev or snap_rest.split("/", 1)[0]
        else:
            raw_mp = "hf_hub/" + tail
    return {
        "v": _VERSION,
        "model_class": model.__class__.__name__,
        "model_path": raw_mp,
        "revision": raw_rev,
        "dtype": str(getattr(model_config, "dtype", "")),
        "quant": str(getattr(model_config, "quantization", "") or ""),
        "tp_rank": tp_rank,
        "tp_size": tp_size,
        "attn_tp_rank": attn_tp_rank,
        "attn_tp_size": attn_tp_size,
        "ep_rank": ep_rank,
        "ep_size": ep_size,
        "branch_hc": os.environ.get("SGLANG_SM70_BRANCH_HC", "1"),
        "w8a16": os.environ.get("SGLANG_SM70_W8A16_DENSE", "0"),
        "w8a16_mode": os.environ.get("SGLANG_SM70_W8A16_MODE", "all"),
        "nv2_p2p": os.environ.get("SGLANG_SM70_NV2_P2P", "1"),
        "nv2_arena": os.environ.get("SGLANG_SM70_NV2_WEIGHT_ARENA", "1"),
        **(
            {"fp16_moe_native": os.environ.get("SGLANG_SM70_FP16_MOE_NATIVE", "1")}
            if not (getattr(model_config, "quantization", None) or "")
            else {}
        ),
        **(
            {"fp8_moe_sm70": os.environ.get("SGLANG_SM70_FP8_MOE", "1")}
            if (getattr(model_config, "quantization", None) or "") == "fp8"
            else {}
        ),
        **({"inkling2_opt": f"v3_w8_{os.environ.get('SGLANG_SM70_INKLING2_W8A16', '1')}"} if model.__class__.__name__.startswith("Inkling2") else {}),
        **(
            {
                "muse_fast": os.environ.get("SGLANG_MUSE_SM70_FAST", "1"),
                "w8a16_lm_head": os.environ.get("SGLANG_SM70_W8A16_LM_HEAD", "1"),
            }
            if model.__class__.__name__.startswith("MuseGlimmer")
            else {}
        ),
        **(
            {"dflash_w8": os.environ.get("SGLANG_SM70_DFLASH_W8", "1")}
            if model.__class__.__name__ == "DFlash2DraftModel"
            else {}
        ),
    }


def _pack_path_for(sig: dict[str, Any]) -> Path:
    key_no_rank = {k: v for k, v in sig.items() if k not in ("tp_rank", "attn_tp_rank", "ep_rank")}
    h = hashlib.sha256(json.dumps(key_no_rank, sort_keys=True).encode()).hexdigest()[:10]
    cls = sig["model_class"]
    rank = sig["tp_rank"]
    return pack_dir() / f"{cls}_{h}_r{rank}.v100w"


def _get_nested_tensor(model: nn.Module, full_name: str, kind: str) -> Optional[torch.Tensor]:
    parts = full_name.split(".")
    mod = model
    for p in parts[:-1]:
        mod = getattr(mod, p, None)
        if mod is None:
            return None
    leaf = parts[-1]
    if kind == "param":
        return mod._parameters.get(leaf, None)
    return mod._buffers.get(leaf, None)


def _set_nested_tensor(model: nn.Module, full_name: str, tensor: torch.Tensor, kind: str) -> None:
    parts = full_name.split(".")
    mod = model
    for p in parts[:-1]:
        mod = getattr(mod, p)
    leaf = parts[-1]
    if kind == "param":
        existing = mod._parameters.get(leaf, None)
        if existing is not None:
            if existing.requires_grad and not (tensor.is_floating_point() or tensor.is_complex()):
                existing.requires_grad_(False)
            existing.data = tensor
        else:
            mod.register_parameter(leaf, nn.Parameter(tensor, requires_grad=False))
    else:
        if leaf in mod._buffers:
            mod._buffers[leaf] = tensor
        else:
            mod.register_buffer(leaf, tensor)


def _tp_cpu_barrier() -> None:
    try:
        from sglang.srt.distributed.parallel_state import get_tp_group
        tp_group = get_tp_group()
        if tp_group.world_size > 1 and torch.distributed.is_initialized():
            torch.distributed.barrier(group=tp_group.cpu_group)
    except Exception:
        pass


def save_v100w_pack(model: nn.Module, model_config: Any) -> bool:
    """Snapshot all post-processed rank weights/buffers into an aligned `.v100w` file."""
    if not enabled():
        return False
    ext = _load_ext()
    if ext is None:
        return False

    t_all = time.perf_counter()
    sig = _build_signature(model, model_config)
    dst_path = _pack_path_for(sig)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(f".v100w.tmp.{os.getpid()}")

    # Identify special post-load modules
    branch_hc_modules: list[str] = []
    nvfp4_moe_modules: list[str] = []
    nvfp4_linear_modules: list[dict[str, Any]] = []
    sm70_fp16_moe_modules: list[dict[str, Any]] = []
    sm70_fp8_moe_modules: list[str] = []
    w8a16_modules: list[str] = []
    skip_param_names: set[str] = set()
    if "MTP" in model.__class__.__name__ or "NextN" in model.__class__.__name__:
        skip_param_names.add("model.embed_tokens.weight")
        skip_param_names.add("embed_tokens.weight")
        skip_param_names.add("lm_head.weight")

    for mname, mod in model.named_modules():
        if getattr(mod, "_sm70_branch_sharded", False) and not getattr(mod, "_sm70_branch_hc_keep_full", False):
            branch_hc_modules.append(mname)
            # Skip empty placeholder weights on branch-sharded GatedResidual
            skip_param_names.add(f"{mname}.input_mix_weight_down.weight" if mname else "input_mix_weight_down.weight")
            skip_param_names.add(f"{mname}.input_mix_weight_up.weight" if mname else "input_mix_weight_up.weight")
        qm = getattr(mod, "quant_method", None)
        qm_cls = qm.__class__.__name__ if qm is not None else ""
        if qm_cls == "ModelOptNvFp4FusedMoEMethod":
            nvfp4_moe_modules.append(mname)
            # Blockscale swizzled aliases weight_scale on SM70
            skip_param_names.add(f"{mname}.w13_blockscale_swizzled" if mname else "w13_blockscale_swizzled")
            skip_param_names.add(f"{mname}.w2_blockscale_swizzled" if mname else "w2_blockscale_swizzled")
        elif qm_cls == "ModelOptFp4LinearMethod":
            nvfp4_linear_modules.append({
                "name": mname,
                "output_size_per_partition": int(getattr(mod, "output_size_per_partition", mod.weight.shape[0])),
                "weights_padding_cols": int(getattr(mod, "weights_padding_cols", 0)),
            })
        elif qm_cls == "Fp8MoEMethod" and getattr(mod, "use_sm70_fp8_moe", False):
            sm70_fp8_moe_modules.append(mname)
        elif qm_cls == "SM70FP16MoEMethod":
            sm70_fp16_moe_modules.append({
                "name": mname,
                "native": bool(getattr(mod, "sm70_native_fp16_moe", False)),
                "num_experts": int(mod.sm70_num_experts),
                "hidden_size": int(mod.sm70_hidden_size),
                "intermediate_size": int(mod.sm70_intermediate_size),
                "top_k": int(mod.sm70_top_k),
                "w13_k_ld": int(getattr(mod, "sm70_w13_k_ld", mod.sm70_hidden_size)),
                "w2_k_ld": int(getattr(mod, "sm70_w2_k_ld", mod.sm70_intermediate_size)),
            })
            # Pointers depend on runtime GPU address -> rebuilt in <0.1ms on load!
            skip_param_names.add(f"{mname}.w13_weight_ptrs" if mname else "w13_weight_ptrs")
            skip_param_names.add(f"{mname}.w2_weight_ptrs" if mname else "w2_weight_ptrs")
        if getattr(mod, "_sm70_w8a16_quantized", False):
            w8a16_modules.append(mname)

    gpu_entries: list[dict[str, Any]] = []
    cpu_entries: list[dict[str, Any]] = []
    gpu_tensors: list[torch.Tensor] = []
    gpu_rel_offs: list[int] = []
    cpu_tensors: list[torch.Tensor] = []
    cpu_rel_offs: list[int] = []
    seen_ptrs: dict[tuple[int, int, str, tuple[int, ...]], str] = {}
    gpu_cur = 0
    cpu_cur = 0

    def _add_tensor(full_name: str, t: torch.Tensor, kind: str) -> None:
        nonlocal gpu_cur, cpu_cur
        if t is None or t.numel() == 0 or full_name in skip_param_names:
            return
        if kind == "buffer" and _is_computed_rope_buffer(full_name):
            return
        dt_str = _DTYPE_TO_STR.get(t.dtype)
        if dt_str is None:
            raise ValueError(f"Unsupported dtype {t.dtype} for {full_name}")
        shape = list(t.shape)
        key = (int(t.data_ptr()), int(t.nbytes), dt_str, tuple(shape))
        if key in seen_ptrs:
            entry = {
                "name": full_name,
                "kind": kind,
                "dtype": dt_str,
                "shape": shape,
                "alias_of": seen_ptrs[key],
            }
            if t.is_cuda:
                gpu_entries.append(entry)
            else:
                cpu_entries.append(entry)
            return
        seen_ptrs[key] = full_name
        tc = t.detach().contiguous()
        nb = int(tc.nbytes)
        if tc.is_cuda:
            off = _align_up(gpu_cur, 256)
            gpu_entries.append({
                "name": full_name,
                "kind": kind,
                "dtype": dt_str,
                "shape": shape,
                "offset": off,
                "nbytes": nb,
            })
            gpu_tensors.append(tc)
            gpu_rel_offs.append(off)
            gpu_cur = off + nb
        else:
            off = _align_up(cpu_cur, 4096)
            cpu_entries.append({
                "name": full_name,
                "kind": kind,
                "dtype": dt_str,
                "shape": shape,
                "offset": off,
                "nbytes": nb,
                "pinned": bool(t.is_pinned()),
            })
            cpu_tensors.append(tc)
            cpu_rel_offs.append(off)
            cpu_cur = off + nb

    for name, param in model.named_parameters(remove_duplicate=False):
        _add_tensor(name, param, "param")
    for name, buf in model.named_buffers(remove_duplicate=False):
        _add_tensor(name, buf, "buffer")

    gpu_data_nbytes = _align_up(gpu_cur, 4096)
    cpu_data_nbytes = _align_up(cpu_cur, 4096)

    manifest = {
        "signature": sig,
        "gpu_entries": gpu_entries,
        "cpu_entries": cpu_entries,
        "branch_hc_modules": branch_hc_modules,
        "nvfp4_moe_modules": nvfp4_moe_modules,
        "nvfp4_linear_modules": nvfp4_linear_modules,
        "sm70_fp16_moe_modules": sm70_fp16_moe_modules,
        "sm70_fp8_moe_modules": sm70_fp8_moe_modules,
        "w8a16_modules": w8a16_modules,
    }
    manifest_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    manifest_offset = 4096
    gpu_data_offset = _align_up(manifest_offset + len(manifest_bytes), 4096)
    cpu_data_offset = _align_up(gpu_data_offset + gpu_data_nbytes, 4096)
    total_size = cpu_data_offset + cpu_data_nbytes

    header = struct.pack(
        _HEADER_FMT,
        _MAGIC,
        _VERSION,
        0,
        manifest_offset,
        len(manifest_bytes),
        gpu_data_offset,
        gpu_data_nbytes,
        cpu_data_offset,
        cpu_data_nbytes,
    )

    # Check available disk space before writing (~30.5 GiB/rank for target, ~1.3 GiB/rank for MTP).
    # Require space for all missing rank packs + 6 GiB headroom so low-disk Docker/host setups
    # skip cleanly instead of hitting ENOSPC mid-write.
    missing_ranks = sum(
        1
        for r in range(int(sig["tp_size"]))
        if not _pack_path_for(dict(sig, tp_rank=r)).exists()
    )
    min_free_all = total_size * max(1, missing_ranks) + (6 << 30)
    try:
        free_now = shutil.disk_usage(dst_path.parent).free
    except OSError:
        free_now = 0
    if free_now < min_free_all:
        if int(sig["tp_rank"]) == 0:
            logger.info(
                "SM70 v100w: skipping fast-pack cache build in %s (%.1f GiB free, need %.1f GiB across %d rank(s)); continuing normally.",
                dst_path.parent,
                free_now / (1024**3),
                min_free_all / (1024**3),
                max(1, missing_ranks),
            )
        return False

    def _write_my_file() -> bool:
        try:
            if shutil.disk_usage(dst_path.parent).free < total_size + (4 << 30):
                logger.warning("SM70 v100w: insufficient disk space in %s for %s; skipping.", dst_path.parent, dst_path.name)
                return False
        except OSError:
            return False
        t0 = time.perf_counter()
        try:
            with open(tmp_path, "wb") as f:
                f.truncate(total_size)
                f.seek(0)
                f.write(header)
                f.seek(manifest_offset)
                f.write(manifest_bytes)
            if gpu_tensors:
                ext.stream_write_tensors(str(tmp_path), gpu_data_offset, gpu_tensors, gpu_rel_offs)
            if cpu_tensors:
                ext.stream_write_tensors(str(tmp_path), cpu_data_offset, cpu_tensors, cpu_rel_offs)
            os.replace(tmp_path, dst_path)
        except Exception as exc:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            logger.warning("Failed to save .v100w pack %s: %s", dst_path, exc)
            return False
        dt = time.perf_counter() - t0
        gb = (gpu_data_nbytes + cpu_data_nbytes) / (1024**3)
        logger.info(
            "SM70 v100w pack saved [r%d/%d]: %s (%.2f GiB GPU + %.2f GiB CPU, %d tensors) in %.2f s (%.0f MiB/s)",
            sig["tp_rank"],
            sig["tp_size"],
            dst_path.name,
            gpu_data_nbytes / (1024**3),
            cpu_data_nbytes / (1024**3),
            len(gpu_entries) + len(cpu_entries),
            dt,
            (gb * 1024.0) / max(dt, 1e-6),
        )
        return True

    serial_save = os.environ.get("SGLANG_SM70_V100W_SERIAL_SAVE", "1") == "1"
    tp_size = int(sig["tp_size"])
    tp_rank = int(sig["tp_rank"])
    if serial_save and tp_size > 1:
        # Serialize writes across ranks via flock (deadlock-free even on partial-pack recovery).
        lock_file = dst_path.parent / ".v100w_write.lock"
        with open(lock_file, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            ok = _write_my_file()
    else:
        ok = _write_my_file()

    if tp_rank == 0 and ok and os.environ.get("SGLANG_SM70_V100W_EVICT_SF_CACHE", "1") == "1":
        try:
            import glob
            mp = str(getattr(model_config, "model_path", ""))
            if mp and os.path.isdir(mp):
                for sf in glob.glob(os.path.join(mp, "*.safetensors")):
                    fd = os.open(sf, os.O_RDONLY)
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    finally:
                        os.close(fd)
        except Exception:
            pass
    if tp_rank == 0 and ok:
        logger.info(
            "SM70 v100w ALL %d rank packs complete for %s in %.2f s total",
            tp_size,
            sig["model_class"],
            time.perf_counter() - t_all,
        )
    return ok


def try_load_v100w_pack(
    model: nn.Module,
    model_config: Any,
    target_device: torch.device,
) -> bool:
    """Try instant streaming load from a matching `.v100w` binary pack.

    Returns True on exact signature match and complete restore; False to fall
    back to normal safetensors loading.
    """
    if not enabled():
        return False
    ext = _load_ext()
    if ext is None:
        return False

    sig = _build_signature(model, model_config)
    src_path = _pack_path_for(sig)
    if not src_path.is_file():
        return False

    t0 = time.perf_counter()
    try:
        with open(src_path, "rb") as f:
            hdr_bytes = f.read(_HEADER_SIZE)
            if len(hdr_bytes) != _HEADER_SIZE:
                return False
            magic, ver, _flags, man_off, man_len, gpu_off, gpu_bytes, cpu_off, cpu_bytes = (
                struct.unpack(_HEADER_FMT, hdr_bytes)
            )
            if magic != _MAGIC or ver != _VERSION:
                return False
            f.seek(man_off)
            manifest = json.loads(f.read(man_len).decode("utf-8"))
        if manifest.get("signature") != sig:
            return False
    except Exception as exc:
        logger.warning("Ignoring invalid .v100w pack %s: %s", src_path, exc)
        return False

    # Free all initial placeholder CUDA tensors on the skeleton before allocating the contiguous slab.
    # NOTE: Leave pinned CPU parameters (e.g. Qwen4ExpPinnedHostEmbedding.weight) intact so we can
    # stream directly into their pre-allocated CUDA-pinned host buffers in-place!
    for _n, p in model.named_parameters():
        if p.is_cuda:
            p.data = torch.empty(0, device="cpu", dtype=p.dtype)
    gpu_buf_names = {
        e["name"]
        for e in manifest["gpu_entries"]
        if e.get("kind") == "buffer" and not _is_computed_rope_buffer(e["name"])
    }
    for bname, buf in list(model.named_buffers()):
        if buf is not None and buf.is_cuda and bname in gpu_buf_names:
            _set_nested_tensor(model, bname, torch.empty(0, device="cpu", dtype=buf.dtype), "buffer")
    for _mname, mod in model.named_modules():
        if hasattr(mod, "w13_blockscale_swizzled") and isinstance(mod.w13_blockscale_swizzled, torch.Tensor):
            mod.w13_blockscale_swizzled = None
        if hasattr(mod, "w2_blockscale_swizzled") and isinstance(mod.w2_blockscale_swizzled, torch.Tensor):
            mod.w2_blockscale_swizzled = None
    gc.collect()
    torch.cuda.empty_cache()

    num_threads = int(os.environ.get("SGLANG_SM70_V100W_THREADS", "4"))

    # Prepare GPU contiguous slab
    gpu_slab = (
        torch.empty((gpu_bytes,), dtype=torch.uint8, device=target_device)
        if gpu_bytes > 0
        else torch.empty((0,), dtype=torch.uint8, device=target_device)
    )

    # Prepare CPU targets:
    # - Pinned CPU tensors (e.g. 11.92 GiB PLE FP8 table accessed by GPU Triton kernel!) MUST stay
    #   CUDA-pinned; reuse the model's already-pinned buffer in-place when shapes/dtypes match.
    # - Non-pinned CPU tensors (if any) load into a single contiguous CPU slab.
    pinned_jobs: list[tuple[dict[str, Any], torch.Tensor]] = []
    regular_cpu_entries: list[dict[str, Any]] = []
    for e in manifest["cpu_entries"]:
        if "alias_of" in e:
            continue
        if e.get("pinned", False):
            dt = _STR_TO_DTYPE[e["dtype"]]
            shape = tuple(e["shape"])
            nb = int(e["nbytes"])
            existing = _get_nested_tensor(model, e["name"], e["kind"])
            if (
                existing is not None
                and existing.device.type == "cpu"
                and existing.is_pinned()
                and existing.is_contiguous()
                and existing.dtype == dt
                and tuple(existing.shape) == shape
                and int(existing.nbytes) == nb
            ):
                dst_t = existing.data
            else:
                dst_t = torch.empty(shape, dtype=dt, device="cpu", pin_memory=True)
            pinned_jobs.append((e, dst_t))
        else:
            regular_cpu_entries.append(e)

    cpu_slab = (
        torch.empty((cpu_bytes,), dtype=torch.uint8, device="cpu")
        if (cpu_bytes > 0 and regular_cpu_entries)
        else torch.empty((0,), dtype=torch.uint8, device="cpu")
    )

    # 1 & 2. Stream GPU HBM slab + CPU pinned/regular tensors CONCURRENTLY (both release GIL!)
    def _load_cpu_all() -> None:
        for e, dst_t in pinned_jobs:
            ext.stream_load_to_cpu(
                str(src_path),
                int(cpu_off) + int(e["offset"]),
                dst_t,
                int(e["nbytes"]),
                num_threads,
            )
        if regular_cpu_entries:
            for e in regular_cpu_entries:
                off = int(e["offset"])
                nb = int(e["nbytes"])
                ext.stream_load_to_cpu(
                    str(src_path),
                    int(cpu_off) + off,
                    cpu_slab[off : off + nb],
                    nb,
                    num_threads,
                )

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        cpu_fut = pool.submit(_load_cpu_all) if (pinned_jobs or regular_cpu_entries) else None
        if gpu_bytes > 0:
            ext.stream_load_to_gpu(str(src_path), int(gpu_off), gpu_slab, int(gpu_bytes), num_threads)
        if cpu_fut is not None:
            cpu_fut.result()

    # Keep slabs alive on model
    model._v100w_gpu_slab = gpu_slab
    model._v100w_cpu_slab = cpu_slab

    # 3. Zero-copy slice-bind every GPU & CPU parameter/buffer
    bound: dict[str, torch.Tensor] = {}

    for e in manifest["gpu_entries"]:
        if "alias_of" in e:
            continue
        if e.get("kind") == "buffer" and _is_computed_rope_buffer(e["name"]):
            continue
        dt = _STR_TO_DTYPE[e["dtype"]]
        off = int(e["offset"])
        nb = int(e["nbytes"])
        shape = tuple(e["shape"])
        view = gpu_slab[off : off + nb].view(dt).view(shape)
        _set_nested_tensor(model, e["name"], view, e["kind"])
        bound[e["name"]] = view
    for e in manifest["gpu_entries"]:
        if "alias_of" not in e:
            continue
        if e.get("kind") == "buffer" and _is_computed_rope_buffer(e["name"]):
            continue
        target_t = bound[e["alias_of"]]
        _set_nested_tensor(model, e["name"], target_t, e["kind"])
        bound[e["name"]] = target_t

    for e, dst_t in pinned_jobs:
        _set_nested_tensor(model, e["name"], dst_t, e["kind"])
        bound[e["name"]] = dst_t
    for e in regular_cpu_entries:
        dt = _STR_TO_DTYPE[e["dtype"]]
        off = int(e["offset"])
        nb = int(e["nbytes"])
        shape = tuple(e["shape"])
        view = cpu_slab[off : off + nb].view(dt).view(shape)
        _set_nested_tensor(model, e["name"], view, e["kind"])
        bound[e["name"]] = view
    for e in manifest["cpu_entries"]:
        if "alias_of" not in e:
            continue
        target_t = bound[e["alias_of"]]
        _set_nested_tensor(model, e["name"], target_t, e["kind"])
        bound[e["name"]] = target_t

    # 4. Restore lightweight post-load module metadata & GPU address tables (< 100 ms total!)
    mod_map = dict(model.named_modules())

    nvfp4_moe_names = manifest.get("nvfp4_moe_modules", [])
    if not nvfp4_moe_names:
        nvfp4_moe_names = [
            mn for mn, m in mod_map.items()
            if getattr(m, "quant_method", None).__class__.__name__ == "ModelOptNvFp4FusedMoEMethod"
        ]
    for mname in nvfp4_moe_names:
        mod = mod_map[mname]
        mod.w13_blockscale_swizzled = mod.w13_weight_scale
        mod.w2_blockscale_swizzled = mod.w2_weight_scale
        if hasattr(mod, "dispatcher") and mod.dispatcher is not None:
            mod.dispatcher.set_quant_config({"input_global_scale": None})

    for item in manifest.get("nvfp4_linear_modules", []):
        if isinstance(item, dict):
            mod = mod_map[item["name"]]
            mod.output_size_per_partition = int(item["output_size_per_partition"])
            mod.weights_padding_cols = int(item.get("weights_padding_cols", 0))
        else:
            mod = mod_map[item]
            mod.output_size_per_partition = mod.weight.shape[0]
            mod.weights_padding_cols = 0

    fp16_moe_infos = manifest.get("sm70_fp16_moe_modules", [])
    if not fp16_moe_infos:
        for mn, m in mod_map.items():
            qm = getattr(m, "quant_method", None)
            if qm.__class__.__name__ == "SM70FP16MoEMethod":
                if hasattr(m, "w13_tm_weight") and m.w13_tm_weight is not None:
                    num_experts, w13_n, hidden_size = m.w13_tm_weight.shape
                    fp16_moe_infos.append({
                        "name": mn,
                        "native": False,
                        "num_experts": int(num_experts),
                        "hidden_size": int(hidden_size),
                        "intermediate_size": int(w13_n // 2),
                        "top_k": int(qm.moe_runner_config.top_k),
                        "w13_k_ld": int(hidden_size),
                        "w2_k_ld": int(w13_n // 2),
                    })
                elif hasattr(m, "w13_weight") and m.w13_weight is not None:
                    num_experts, w13_n, hidden_size = m.w13_weight.shape
                    fp16_moe_infos.append({
                        "name": mn,
                        "native": True,
                        "num_experts": int(num_experts),
                        "hidden_size": int(hidden_size),
                        "intermediate_size": int(w13_n // 2),
                        "top_k": int(qm.moe_runner_config.top_k),
                    })
    for info in fp16_moe_infos:
        mod = mod_map[info["name"]]
        num_experts = int(info["num_experts"])
        hidden_size = int(info["hidden_size"])
        intermediate_size = int(info["intermediate_size"])
        mod.sm70_num_experts = num_experts
        mod.sm70_hidden_size = hidden_size
        mod.sm70_intermediate_size = intermediate_size
        mod.sm70_top_k = int(info["top_k"])
        if info.get("native", False):
            mod.sm70_native_fp16_moe = True
            if hasattr(mod, "quant_method") and mod.quant_method is not None:
                mod.quant_method.preserves_input = True
            if hasattr(mod, "quant_method") and hasattr(mod.quant_method, "_allocate_native_buffers"):
                mod.quant_method._allocate_native_buffers(mod, 64)
        else:
            mod.sm70_native_fp16_moe = False
            ops = torch.ops.sglang_sm70_turbomind
            mod.w13_weight = None
            mod.w2_weight = None
            w13_k_ld = int(info.get("w13_k_ld", hidden_size))
            w2_k_ld = int(info.get("w2_k_ld", intermediate_size))
            mod.w13_weight_ptrs = nn.Parameter(
                ops.f16_moe_build_ptrs(mod.w13_tm_weight, w13_k_ld, num_experts)[0],
                requires_grad=False,
            )
            mod.w2_weight_ptrs = nn.Parameter(
                ops.f16_moe_build_ptrs(mod.w2_tm_weight, w2_k_ld, num_experts)[0],
                requires_grad=False,
            )
            mod.sm70_w13_k_ld = w13_k_ld
            mod.sm70_w2_k_ld = w2_k_ld
            if hasattr(mod, "quant_method") and hasattr(mod.quant_method, "_allocate_buffers"):
                mod.quant_method._allocate_buffers(mod, 32)

    for mname in manifest.get("sm70_fp8_moe_modules", []):
        mod = mod_map[mname]
        mod.use_sm70_fp8_moe = True
        if hasattr(mod, "quant_method") and mod.quant_method is not None:
            mod.quant_method.preserves_input = True

    branch_blocks = []
    for mname in manifest.get("branch_hc_modules", []):
        mod = mod_map[mname]
        hc_d = int(mod._branch_w_up_r.shape[1]) if hasattr(mod, "_branch_w_up_r") else 320
        mod._parameters.pop("_branch_w_down_r", None)
        mod._branch_w_down_r = mod._branch_w_down_gate_r[:hc_d]
        if hasattr(mod, "input_mix_weight_down") and mod.input_mix_weight_down is not None:
            mod.input_mix_weight_down.weight.data = torch.empty(0, device="cpu", dtype=torch.float16)
        if hasattr(mod, "input_mix_weight_up") and mod.input_mix_weight_up is not None:
            mod.input_mix_weight_up.weight.data = torch.empty(0, device="cpu", dtype=torch.float16)
        mod._sm70_branch_sharded = True
        branch_blocks.append(mod)

    if branch_blocks:
        from sglang.jit_kernel import sm70_nv2_p2p as _nv2
        from sglang.srt.distributed.parallel_state import get_tp_group
        _nv2.register_branch_weight_arena(branch_blocks, get_tp_group())

    # Slice branch-HC views for keep-full eligible modules (e.g. MTP) even when
    # loaded from an existing .v100w cache that stored full HC weights.
    for _, mod in model.named_modules():
        if (
            getattr(mod, "_sm70_branch_hc_eligible", False)
            and getattr(mod, "_sm70_branch_hc_keep_full", False)
            and not getattr(mod, "_sm70_branch_sharded", False)
        ):
            post_fn = getattr(mod, "_sm70_branch_hc_post_load", None)
            if post_fn is not None:
                post_fn()

    for mname in manifest.get("w8a16_modules", []):
        mod = mod_map[mname]
        mod._sm70_w8a16_quantized = True

    # Rebind non-Parameter plain tensor views derived from loaded parameters:
    # 1. Qwen3_5GatedDeltaNet: attn.conv_weights is a view of conv1d.weight [D, 1, K] -> [D, K].
    for _mname, mod in mod_map.items():
        if hasattr(mod, "attn") and hasattr(mod, "conv1d") and hasattr(mod.attn, "conv_weights"):
            w = mod.conv1d.weight
            mod.attn.conv_weights = w.view(w.size(0), w.size(2))

    post_v100w = getattr(model, "_sm70_post_v100w_load", None)
    if callable(post_v100w):
        post_v100w(target_device)

    torch.cuda.synchronize(target_device)
    dt = time.perf_counter() - t0
    gb = (gpu_bytes + cpu_bytes) / (1024**3)
    if sig["tp_rank"] == 0:
        logger.info(
            "SM70 v100w INSTANT LOAD: %s (%.2f GiB GPU + %.2f GiB CPU -> ready in %.2f s = %.2f GiB/s!)",
            src_path.name,
            gpu_bytes / (1024**3),
            cpu_bytes / (1024**3),
            dt,
            gb / max(dt, 1e-6),
        )
    return True
