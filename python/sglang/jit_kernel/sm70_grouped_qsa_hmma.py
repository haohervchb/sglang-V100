"""Standalone loader for Volta (SM70) hmma.884 grouped Page4 QSA prefill (HQ=4, HQ=6)."""

from __future__ import annotations

import fcntl
import logging
import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

logger = logging.getLogger(__name__)

_EXT = None
_EXT_FAILED = False


def load_ext():
    global _EXT, _EXT_FAILED
    if _EXT is not None:
        return _EXT
    if _EXT_FAILED:
        return None
    prebuild = os.environ.get("SGLANG_SM70_PREBUILD", "0") == "1"
    if not prebuild:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
            return None
    src = Path(__file__).resolve().parent / "csrc" / "sm70_grouped_qsa_hmma.cu"
    env_dir = os.environ.get("SGLANG_SM70_GROUPED_QSA_HMMA_BUILD_DIR")
    if env_dir:
        build_dir = Path(env_dir)
    elif Path("/opt/sglang-v100-prebuilt/grouped_qsa_hmma").is_dir():
        build_dir = Path("/opt/sglang-v100-prebuilt/grouped_qsa_hmma")
    else:
        import tempfile
        home_cache = Path(os.path.expanduser("~/.cache/sglang-v100/sm70_grouped_qsa_hmma"))
        try:
            home_cache.mkdir(parents=True, exist_ok=True)
            build_dir = home_cache if os.access(home_cache, os.W_OK) else Path(tempfile.gettempdir()) / "sglang-v100-cache" / "sm70_grouped_qsa_hmma"
        except OSError:
            build_dir = Path(tempfile.gettempdir()) / "sglang-v100-cache" / "sm70_grouped_qsa_hmma" 
    so_path = build_dir / "sm70_grouped_qsa_hmma_ext.so"
    if so_path.is_file() and (not src.is_file() or so_path.stat().st_mtime >= src.stat().st_mtime):
        import importlib.util

        spec = importlib.util.spec_from_file_location("sm70_grouped_qsa_hmma_ext", str(so_path))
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
                name="sm70_grouped_qsa_hmma_ext",
                sources=[str(src)],
                build_directory=str(build_dir),
                extra_cuda_cflags=[
                    "-O3",
                    "--use_fast_math",
                    "-gencode=arch=compute_70,code=sm_70",
                    "-std=c++17",
                    "-DSM70_GROUPED_QSA_HMMA_STANDALONE=1",
                ],
                verbose=False,
            )
    except Exception as exc:
        logger.warning("Failed to build sm70_grouped_qsa_hmma_ext: %s", exc)
        _EXT_FAILED = True
        return None
    return _EXT
