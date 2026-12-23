# Standalone Zero-Python C++20/CUDA Engine for NemoChonk-Nano-95B on 4× V100

Pure C++20 / SM70 CUDA inference engine for `mistralai/NemoChonk-Nano-95B-A7B-Preview`
(`95B` total / `7B` active hybrid GDP-SSM + DeepSeek Sparse Attention + 512-expert MXFP4 MoE + Pixtral-30L Vision + built-in MTP-3) running directly on **4× NVIDIA V100-SXM2-32GB (NVLink NV2, TP4)** with zero Python runtime overhead.

**License:** [`MITNC-1.0`](../../LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`).

## Highlights

- **Zero Python / Zero Framework Debt:** Single C++20/CUDA binary (`nemochonk_server`) with built-in OpenAI-compatible HTTP + SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/tokenize`, `/health`), Tekken v15 reasoning/tool parsers, constrained JSON Schema guided decoder, and optional NDJSON Unix socket transport (`--unix-socket`).
- **100% `STACK:0 LOCAL:0` SM70 Kernel Suite:** Every CUDA kernel in `kernels/` compiles with zero register spills and zero local-memory traffic on Volta `sm_70`:
  - `kernels/w8a16_dense.cu`: Packed W8A16 `hmma.884` GEMMs, double-buffered `BM=64 BN=32` auxiliary fusion (`SK=8` for `down_proj+gate`), single-launch `w8_kconcat_bm64_bn32_dp_kernel` (fuses `shared_w2 + up_proj + NV2 DirectPush`), 100% bit-exact FP16 LM-head (`0.78 ms` at `M=64`), and `beta=1.0f` SP4 prefill accumulation.
  - `kernels/mxfp4_moe.cu`: Native SM70 MXFP4 latent MoE decode (`BM=8` up to `M=64`) & prefill (`inv_clamp` + vectorized `uint4` routing sum).
  - `kernels/nemochonk_ops.cu`: 3-in-1 fused GDP-SSM decode with `S[0..3]` prefetch, 2D Conv1D prefill, deferred ping-pong GDP replay for MTP-3, and GPU Leviathan rejection sampling.
  - `kernels/dcp4_dsa.cu`: DCP4 + INT8 KV compression (`2.09M` hot HBM2 KV across 4 GPUs), RT2/RT4 DSA sparse decode, and 8-token HMMA Lightning Indexer.
  - `kernels/nv2_p2p.cu`: Full-mesh 300 GB/s NVLink NV2 DirectPush, 1-shot & 2-shot Sequence Parallelism (SP4), and fused ReduceScatter + WideResidual + RMSNorm + AllGather.
  - `kernels/qpn4_lm_head.cu`: QPN4 certified top-1 argmax LM-head + GPU top-64 sampling merge.
  - `kernels/pixtral_vit.cu`: TP4 FP16 Pixtral-30L multimodal vision encoder with volatile RAM LRU cache.
- **Full 1M Context & Multi-Tier Volatile RAM Memory:**
  - `2,097,152` global hot HBM2 KV tokens + `100 GiB` volatile host-RAM active KV swap pool (verified at **2.30M concurrent active KV tokens** with 187 live lockstep swap-out/swap-in cycles and 0 leaks) + `90 GiB` tenant-isolated volatile host-RAM hybrid prefix cache.
  - Complete **CUDA Graph coverage up to 1M context** (`{2K, 16K, 131K, 1M}` buckets across all decode & MTP-3 batch buckets) captured in `~2.6 s`.
  - **Adaptive MTP-3 up to `B=16`** (`<= 4K` context; steps down to `B <= 8` for long context).
- **Hardened Anti-ReDoS Tekken v15 Tokenizer (`src/tekken.cpp`):** Exact `O(N log N)` doubly-linked-list + min-heap BPE with 16 KiB UTF-8-aligned sliding PCRE2 windows (eliminates `O(N^2)` BPE & `PCRE2_ERROR_MATCHLIMIT` CPU DoS).

## Quick Build & Run

```bash
# Build & launch on http://0.0.0.0:8082/v1 (auto-discovers HF cache snapshot):
bash scripts/nemochonk_cpp.sh start

# Or build and run offline C++ unit tests directly:
bash scripts/nemochonk_cpp.sh test
```

See [docs/v100/models/nemochonk-nano-95b.md](../../docs/v100/models/nemochonk-nano-95b.md) for complete benchmarks and configuration flags.
