"""Build the two grouped-QSA bindings against the active SGLang PyTorch ABI.

Pass the flash-attention-v100 directory bundled in 1Cat-vLLM. Sources are
copied to a separate build directory; the supplied checkout is not modified.
The BSD-3-Clause license and source hashes are retained with the build.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parents[1]

BINDINGS = r"""
#include <torch/extension.h>
#include <optional>
at::Tensor flash_attention_grouped_sparse_page4_plan(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, int, int, int);
at::Tensor flash_attention_grouped_sparse_page4(
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    std::optional<at::Tensor>&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, at::Tensor&, float);
bool sm70_grouped_sparse_page4_hmma_supported(
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const std::optional<at::Tensor>&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&);
at::Tensor sm70_grouped_sparse_page4_hmma_fwd(
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    std::optional<at::Tensor>&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, at::Tensor&, float);

at::Tensor grouped_sparse_page4_dispatch(
    const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
    std::optional<at::Tensor>& out, const at::Tensor& block_table,
    const at::Tensor& token_masks, const at::Tensor& seq_lens,
    at::Tensor& lse, float softmax_scale) {
  if (sm70_grouped_sparse_page4_hmma_supported(
          q, k_cache, v_cache, out, block_table, token_masks, seq_lens, lse)) {
    return sm70_grouped_sparse_page4_hmma_fwd(
        q, k_cache, v_cache, out, block_table, token_masks, seq_lens, lse,
        softmax_scale);
  }
  return flash_attention_grouped_sparse_page4(
      q, k_cache, v_cache, out, block_table, token_masks, seq_lens, lse,
      softmax_scale);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.attr("sglang_masked_sparse_kv") = true;
  m.attr("sglang_sm70_hmma_page4") = true;
  m.def("grouped_sparse_page4_plan_fwd", &flash_attention_grouped_sparse_page4_plan);
  m.def("grouped_sparse_page4_fwd", &grouped_sparse_page4_dispatch);
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--build-dir", type=Path, default=Path.home() / ".cache/sglang-v100/grouped-qsa"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "python/sglang/jit_kernel/_sm70_grouped_qsa_v100.so",
    )
    args = parser.parse_args()
    source = args.source.resolve()
    build = args.build_dir.resolve()
    snapshot = build / "source"
    cuda_file = source / "kernel/flash_decode_paged.cu"
    contents = cuda_file.read_text()
    if "flash_attention_grouped_sparse_page4_plan" not in contents:
        raise RuntimeError("The source checkout lacks grouped Page4 prefill")
    snapshot.mkdir(parents=True, exist_ok=True)
    patched_cuda = snapshot / "kernel/flash_decode_paged.cu"
    previous_cuda = patched_cuda.read_bytes() if patched_cuda.exists() else None
    previous_stat = patched_cuda.stat() if patched_cuda.exists() else None
    for directory in ["include", "kernel"]:
        for path in (source / directory).rglob("*"):
            if path.is_file() and (path.suffix in (".h", ".cuh") or path == cuda_file):
                target = snapshot / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
    shutil.copy2(source / "LICENSE", snapshot / "LICENSE")
    mask_patch = (
        ROOT / "python/sglang/jit_kernel/third_party/flash_v100/grouped_masked_kv.patch"
    )
    subprocess.run(
        ["patch", "--batch", "-p1", "-i", str(mask_patch)],
        cwd=snapshot,
        check=True,
    )
    if previous_stat is not None and patched_cuda.read_bytes() == previous_cuda:
        # Reapplying an unchanged patch need not rebuild the large CUDA unit.
        os.utime(
            patched_cuda,
            ns=(previous_stat.st_atime_ns, previous_stat.st_mtime_ns),
        )
    bindings = build / "bindings.cpp"
    if not bindings.exists() or bindings.read_text() != BINDINGS:
        bindings.write_text(BINDINGS)
    os.environ.setdefault("MAX_JOBS", "2")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "7.0"
    module = load(
        name="flash_attn_v100_cuda",
        sources=[
            str(bindings),
            str(snapshot / "kernel/flash_decode_paged.cu"),
            str(ROOT / "python/sglang/jit_kernel/csrc/sm70_grouped_qsa_hmma.cu"),
        ],
        extra_include_paths=[str(snapshot / "include"), str(snapshot / "kernel")],
        build_directory=str(build),
        verbose=True,
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++17",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "--use_fast_math",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
        ],
    )
    assert hasattr(module, "grouped_sparse_page4_plan_fwd") and hasattr(
        module, "grouped_sparse_page4_fwd"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Keep an already loaded library intact until an atomic replacement.
    fd, temporary = tempfile.mkstemp(dir=args.output.parent, suffix=".so.tmp")
    os.close(fd)
    try:
        shutil.copy2(module.__file__, temporary)
        os.replace(temporary, args.output)
    finally:
        Path(temporary).unlink(missing_ok=True)
    revision = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    metadata = dict(
        source=str(source),
        source_revision=revision.stdout.strip() if revision.returncode == 0 else None,
        source_patch=str(mask_patch.relative_to(ROOT)),
        source_patch_sha256=hashlib.sha256(mask_patch.read_bytes()).hexdigest(),
        hmma_kernel="python/sglang/jit_kernel/csrc/sm70_grouped_qsa_hmma.cu",
        hmma_kernel_sha256=hashlib.sha256((ROOT / "python/sglang/jit_kernel/csrc/sm70_grouped_qsa_hmma.cu").read_bytes()).hexdigest(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        output=str(args.output),
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        source_hashes={
            str(p.relative_to(snapshot)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in snapshot.rglob("*")
            if p.is_file()
        },
    )
    (build / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
