"""FP16 projections for measured two/four-token Qwen verification shapes."""

import os

import torch

from sglang.jit_kernel.utils import cache_once, load_jit

# (rows, output features, input features) -> (threads, lanes, rows_per_group, prefetch).
# Shapes where cuBLAS is faster deliberately stay on the existing path.
# Tuned directly on Tesla V100-SXM2-32GB in L2-cold CUDA graphs.
_CONFIGS = {
    (2, 24, 2560): (256, 256, 1, 0),
    (2, 640, 2560): (256, 128, 1, 0),
    (2, 1, 2560): (256, 256, 1, 0),
    (2, 2560, 2560): (128, 128, 1, 0),
    (4, 24, 2560): (256, 256, 1, 0),
    (4, 640, 2560): (256, 128, 1, 0),
    (4, 2560, 2560): (128, 128, 1, 0),
    (2, 4096, 2560): (256, 128, 1, 0),
    (4, 4096, 2560): (256, 128, 1, 0),
    (2, 3584, 2560): (128, 128, 1, 0),
    (4, 3584, 2560): (128, 128, 1, 0),
    (2, 2560, 1536): (128, 32, 2, 1),
    (4, 2560, 1536): (128, 32, 2, 1),
    (2, 320, 2560): (256, 256, 1, 0),
    (4, 320, 2560): (256, 256, 1, 0),
    (2, 2560, 160): (128, 8, 1, 0),
    (4, 2560, 160): (128, 8, 1, 0),
    (2, 512, 2560): (256, 128, 1, 0),
    (4, 512, 2560): (256, 128, 1, 0),
    (2, 62080, 2560): (256, 128, 2, 0),
    (4, 62080, 2560): (256, 128, 2, 0),
    (2, 16384, 2560): (256, 128, 2, 0),
    (4, 16384, 2560): (256, 128, 2, 0),
    # Qwen4-35B-A3B (H=2048) TP4 2/4-row MTP / DFlash2 verification shapes
    (2, 16, 2048): (256, 256, 1, 0),
    (4, 16, 2048): (256, 256, 1, 0),
    (2, 640, 2048): (256, 128, 1, 0),
    (4, 640, 2048): (256, 128, 1, 0),
    (2, 1, 2048): (256, 256, 1, 0),
    (4, 1, 2048): (256, 256, 1, 0),
    (2, 2048, 2048): (128, 128, 1, 0),
    (4, 2048, 2048): (128, 128, 1, 0),
    (2, 3072, 2048): (128, 128, 1, 0),
    (4, 3072, 2048): (128, 128, 1, 0),
    (2, 2560, 2048): (128, 128, 1, 0),
    (4, 2560, 2048): (128, 128, 1, 0),
    (2, 2048, 1024): (128, 32, 2, 1),
    (4, 2048, 1024): (128, 32, 2, 1),
    (2, 256, 2048): (256, 256, 1, 0),
    (4, 256, 2048): (256, 256, 1, 0),
    (2, 2048, 128): (128, 8, 1, 0),
    (4, 2048, 128): (128, 8, 1, 0),
    (2, 62080, 2048): (256, 128, 2, 0),
    (4, 62080, 2048): (256, 128, 2, 0),
    (2, 16384, 2048): (256, 128, 2, 0),
    (4, 16384, 2048): (256, 128, 2, 0),
    (2, 512, 2048): (256, 128, 1, 0),
    (4, 512, 2048): (256, 128, 1, 0),
    (2, 768, 2048): (256, 128, 1, 0),
    (4, 768, 2048): (256, 128, 1, 0),
    (2, 1280, 2048): (256, 128, 1, 0),
    (4, 1280, 2048): (256, 128, 1, 0),
    (2, 8192, 2048): (256, 128, 2, 0),
    (4, 8192, 2048): (256, 128, 2, 0),
    # DFlash2 draft RowParallel / project_target_hidden K-shard shapes (eliminates cuBLAS splitK!)
    (2, 2048, 1536): (128, 32, 2, 1),
    (4, 2048, 1536): (128, 32, 2, 1),
    (2, 2048, 512): (128, 32, 2, 1),
    (4, 2048, 512): (128, 32, 2, 1),
    (2, 2048, 2560): (128, 64, 2, 0),
    (4, 2048, 2560): (128, 64, 2, 0),
    (2, 2048, 10240): (128, 64, 2, 1),
    (4, 2048, 10240): (128, 64, 2, 1),
    (2, 520, 2048): (128, 64, 2, 1),
    (4, 520, 2048): (128, 64, 2, 1),
}


def shape_supported(x, weight):
    return (
        os.environ.get("SGLANG_SM70_MTP_SMALL_GEMM", "1") == "1"
        and (x.shape[0], *weight.shape) in _CONFIGS
    )


@cache_once
def _module(rows, threads, lanes, rows_per_group=1, prefetch=0):
    return load_jit(
        "sm70_small_gemm",
        rows,
        threads,
        lanes,
        rows_per_group,
        prefetch,
        cuda_files=["elementwise/sm70_small_gemm.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"sglang::sm70_small_gemm::run<{rows},{threads},{lanes},{rows_per_group},{prefetch}>",
            )
        ],
    )


def linear(x, weight):
    threads, lanes, rows_per_group, prefetch = _CONFIGS[(x.shape[0], *weight.shape)]
    out = torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
    _module(x.shape[0], threads, lanes, rows_per_group, prefetch).run(x, weight, out)
    return out
