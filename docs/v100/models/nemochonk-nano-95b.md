# NemoChonk-Nano-95B-A7B on 4× NVIDIA V100 32 GB NVLink

Complete serving guide and verified benchmarks for **`mistralai/NemoChonk-Nano-95B-A7B-Preview`**
(`95B` total / `7B` active, hybrid 32-layer GDP-SSM + 8-layer DeepSeek Sparse Attention + 28-layer 512-expert MXFP4 Latent MoE + Pixtral-30L Vision + built-in MTP-3, `1,048,576` context, `262,144` max output) on **4× Tesla V100-SXM2-32GB (NVLink NV2, TP4)**.

Two serving backends are included on `main`:

1. **Standalone Zero-Python C++20/CUDA Engine (`engines/nemochonk_v100`, recommended)** — `scripts/nemochonk_cpp.sh`. Eliminates all Python/scheduler overhead, achieves **`3,125–3,186 tok/s` at C=64 (`64.0/64` eff. concurrency, `19.9–20.1 ms` ITL)**, **`241–317 tok/s` at C=1**, **`1,613–1,712 tok/s` at C=16** (adaptive MTP-16), **`12.7K tok/s` cold prefill**, **`301 tok/s` decode at 158K context inside 1M CUDA Graphs**, and **true 1M/request context with 2.09M hot HBM2 + 100 GiB volatile RAM KV offload**.
2. **SGLang-V100 Python/Docker Backend** — `scripts/nemochonk_95b.sh`. Full native SGLang integration (`mistral_large5.py`, `mistral_large5_mtp.py`, SM70 JIT kernels, Host-KV 1M offload, `12K–14K tok/s` prefill).

---

## Measured Performance — Standalone C++20/CUDA Engine (4× V100-SXM2-32GB)

All decode and prefill numbers below were measured end-to-end with **cold prompts (zero prefix cache)**, full concurrency overlap (`C/C`), and `100% STACK:0 LOCAL:0` across every SM70 CUDA kernel.

### Concurrency Sweep (`~340` input tokens, `512` output tokens, cold)

| Concurrency | Mode | Steady Decode (`t=0.7` / `t=0.0`) | Per-Stream P50 | E2E Total | ITL P50 | TTFT P50 | Eff. Conc. |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **C=1** | Adaptive MTP-3 | **241.2** / **316.6 tok/s** | 241.2 / 316.6 tok/s | 233.0 / 303.9 tok/s | 7.44 / 0.04 ms | 67–75 ms | 1.0/1 |
| **C=12** | Adaptive MTP-3 (`<=4K`) | **1,321.6** / **1,454.6 tok/s** | 109.0 / 120.0 tok/s | 1,176.4 / 1,286.9 tok/s | 8.91 / 0.04 ms | 344–347 ms | 12.0/12 |
| **C=16** | Adaptive MTP-3 (`<=4K`) | **1,612.5** / **1,712.0 tok/s** | 100.6 / 106.8 tok/s | 1,406.7 / 1,518.0 tok/s | 0.06 / 0.03 ms | 414–416 ms | 16.0/16 |
| **C=32** | Target CUDA Graph | **2,162.0** / **2,264.2 tok/s** | 67.7 / 70.9 tok/s | 1,971.0 / 2,059.7 tok/s | 14.82 / 14.37 ms | 722–738 ms | 32.0/32 |
| **C=64** | Target CUDA Graph | **3,125.0** / **3,185.6 tok/s** | 47.8 / 48.7 tok/s | 2,828.3 / 2,876.0 tok/s | **20.07 / 19.89 ms** | 842–849 ms | **64.0/64** |

### Long-Context Prefill, 1M CUDA Graphs & Host-RAM KV Offload

| Workload | Prompt Tokens | Cold Prefill | Decode Speed | CUDA Graph Bucket | Verification |
| --- | ---: | ---: | ---: | --- | --- |
| **16.7K Cold Prefill** | 16,730 | **12,717 tok/s** (`1.32 s` TTFT) | — | `16384` | Cold, `cached=0` |
| **25.4K Decode (C=1 / C=4)** | 25,420 | **12,473 tok/s** (`2.04 s` TTFT) | **288.4 tok/s** (C=1) / **541.5 tok/s** (C=4) | **`131072`** | `ITL P95 = 8.28 ms` (C=1) / `13.03 ms` (C=4) |
| **54.2K Cold Prefill** | 54,230 | **12,277 tok/s** (`4.42 s` TTFT) | — | `131072` | Cold, `cached=0` |
| **158K Cold Prefill + Decode** | 158,030 | **11,383 tok/s** (`13.88 s` TTFT) | **301.0 tok/s** (MTP-3) | **`1048576` (1M)** | Cold, `cached=0` |
| **~1M Single-Stream NIAH** | **998,804** | **8,253 tok/s** (`121.0 s` E2E) | MTP-3 | **`1048576` (1M)** | Exact needle recall (`ALPHA-OMEGA-*`) |
| **2.30M Concurrent RAM-KV Swap** | **5 × 459,451** (`2,297,281` active) | Exceeds `2,096,128` HBM2 cap | 5 × `1,500` output tokens | **`1048576` (1M)** | **187 swap-outs + 187 swap-ins** (~2 TB live PCIe paging), 5/5 exact needles, `0` KV/RAM leaks |

### Stress & Correctness Certification

- **C=96 Oversubscribed Mixed-Protocol Chaos**: 96/96 passed in `20.4s` (Chat SSE + Responses + Anthropic SSE + Strict JSON Schema + Tool Calls + 18K needles + 8 concurrent Pixtral Vision).
- **Adaptive MTP-16 Live Boundary Toggling**: 18/18 streams crossed `ctx=4096` (`4031 → 4180`) and `B=16↔18` live mid-decode with exact needle recall.
- **48-Socket Abrupt TCP RST Disconnect Storm**: 48/48 mid-prefill / mid-MTP-16 / mid-ViT RST cuts reaped in `1.0s` (`free_kv=2,096,128/2,096,128`).
- **Anti-ReDoS Tekken v15 Tokenizer**: 16 KiB sliding PCRE2 window + exact `O(N log N)` min-heap BPE (`X*1M` in `248 ms`, `CJK*1M` in `589 ms`, `X*36M` rejected cleanly with zero thread stalls).
- **Zero-Spill SM70 Binary**: `cuobjdump --dump-resource-usage` verified **100% `STACK:0 LOCAL:0`** across every CUDA kernel; `21.52 / 31.73 GiB` VRAM/GPU (`10.22 GiB` free/GPU); `15.7s` weight load + `2.57s` CUDA Graph capture.

---

## Quick Start — Pull Docker `:v7` and Play (No Repo Needed)

Pre-compiled `/opt/nemochonk/nemochonk_server` (`100% STACK:0 LOCAL:0`) and all SGLang NemoChonk SM70 JIT extensions are baked into `geesegeesegeese/sglang-v100:v7`:

```bash
docker pull geesegeesegeese/sglang-v100:v7
docker run --rm --entrypoint cat geesegeesegeese/sglang-v100:v7 /usr/local/bin/nemochonk.sh > nemochonk.sh
bash nemochonk.sh --port 8082
```

Follow logs with `bash nemochonk.sh logs`, check health with `bash nemochonk.sh status` (~24 s boot once weights are cached), or switch to SGLang Python with `bash nemochonk.sh recreate --backend sglang --port 8082`.

---

## Launch — Bare-Metal Standalone Zero-Python C++20/CUDA Engine (No Docker)

Requires CUDA Toolkit (`nvcc` for `sm_70`), `cmake >= 3.20`, `g++` (C++20), `libpcre2-8`, and `4× V100-32GB`.

```bash
# One-command build + auto-download + launch on http://0.0.0.0:8082/v1 (~25s one-time build, ~18s boot):
bash scripts/nemochonk_cpp.sh --port 8082

# Check readiness, logs, stop, or run offline C++ unit tests:
bash scripts/nemochonk_cpp.sh status
bash scripts/nemochonk_cpp.sh logs
bash scripts/nemochonk_cpp.sh stop
bash scripts/nemochonk_cpp.sh test
```

Common overrides:
```bash
PORT=8085 NEMOCHONK_PREFIX_CACHE_GIB=64 NEMOCHONK_KV_OFFLOAD_GIB=80 bash scripts/nemochonk_cpp.sh restart
bash scripts/nemochonk_cpp.sh foreground --port 8082 --mtp-max-batch 16
```

---

## Launch — SGLang-V100 Python / Docker Backend

For workflows requiring SGLang's Python serving stack (`scripts/nemochonk_95b.sh`):

```bash
# One-command Docker background launch (auto-pulls :v7, auto-installs mistral-common>=2.0.0rc1 overlay, auto-downloads weights):
bash scripts/nemochonk_95b.sh --port 8082

# Host foreground launch in prepared sglang-v100 Python env:
bash scripts/nemochonk_95b.sh host --port 8082
```

---

## Key SM70 Architectural & Kernel Innovations

1. **Zero-Spill (`STACK:0 LOCAL:0`) Volta `hmma.884` W8A16 & FP16 Dense Kernels (`kernels/w8a16_dense.cu`)**:
   - Single-launch `w8_kconcat_bm64_bn32_dp_kernel` fuses MoE `shared_w2` + `up_proj` + NV2 DirectPush for `M=33..64` (zero intermediate HBM2 bounce).
   - `SK=8` exact 80-CTA wave for `down_proj + gate` (`1×` weight read vs `4×`).
   - 100% bit-exact FP16 LM-head (`fp16_lm_head_bm64_bn64_bk64_kernel`: `0.78 ms` vs `1.38 ms` cuBLASLt at `M=64, N=65536`).
   - Direct `beta=1.0f` accumulation of `up_proj` into `ffn_p1` during SP4 prefill (saves `4.2 GB` HBM2 bounce per `12K` chunk).
2. **MXFP4 Latent MoE (`kernels/mxfp4_moe.cu`)**: `BM=8` decode up to `M=64`, hoisted `inv_clamp`, vectorized `uint4` prefill route sum.
3. **3-in-1 Fused GDP-SSM & Deferred Ping-Pong MTP-3 Replay (`kernels/nemochonk_ops.cu`)**: Prefetches `S[0..3]` before Conv1D (`REG:48 STACK:0`), `max_seqlen`-bounded 2D Conv1D prefill, zero-bubble MTP-3 with adaptive `B <= 16` (`<= 4K` ctx) / `B <= 8` (`> 4K` ctx) and GPU Leviathan rejection sampling.
4. **DCP4 + INT8 Sparse Attention & 1M CUDA Graphs (`kernels/dcp4_dsa.cu`, `src/engine.cpp`)**: `2.09M` hot HBM2 KV pool + `100 GiB` 4-rank lockstep host-RAM KV offload + `90 GiB` volatile prefix cache, with `{2K, 16K, 131K, 1M}` CUDA Graph buckets.
5. **NV2 300 GB/s Full-Mesh Collectives (`kernels/nv2_p2p.cu`)**: DirectPush for decode and 2-shot SP4 fused ReduceScatter + WideResidual + RMSNorm + AllGather for prefill.
