# Muse-Glimmer-1.5-30B on 4× NVIDIA Tesla V100 32 GB NVLink

Full SM70 Volta integration and optimization guide for [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (`30B` dense hybrid 7:1 SWA-2048 + Full-Attention, `52` layers, `6656` hidden size, `1M` native context, Vision encoder, `<|thought|>` reasoning, ATEM tool calling) and its official DFlash-2 drafter [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) (`5`-layer all-SWA block-16 draft model).

## Quick Start

### 1. Default — Unified W8A16 + Adaptive DFlash-2 (`C=1..64` Single Server, `1.07M` HBM2 KV)

Automatically runs DFlash-2 block-16 speculative decoding at `C=1..4` and bypasses to 1-token `DECODE` CUDA graphs at `C=8..64` (`SGLANG_DFLASH_MAX_BS=4`) on the same live server with instant `C=1` DFlash-2 recovery after bursts:

```bash
bash scripts/muse_glimmer.sh --port 8082
```

### 2. Target-Only Max-KV Mode (`--spec none`, `2.04M` Pure-HBM2 FP16 KV)

```bash
bash scripts/muse_glimmer.sh recreate --port 8082 --spec none
```

### 3. Exact FP16 Weights (Zero Weight Quantization)

```bash
bash scripts/muse_glimmer.sh recreate --port 8082 --mode fp16 --spec none
```

### 4. Host / Foreground Launch (Prepared Python Environment)

```bash
bash scripts/muse_glimmer.sh host --port 8082
# or directly:
MUSE_MODE=w8a16 MUSE_SPEC=dflash bash scripts/serve_muse_glimmer_v100.sh
```

> **Note on `reasoning_effort`:** `Muse-Glimmer-1.5-30B`'s chat template defaults to `reasoning_effort="xhigh"` (up to 512+ thinking tokens before visible content). For low-latency coding/JSON/assistant workloads, pass `"chat_template_kwargs": {"reasoning_effort": "low"}` in `/v1/chat/completions`.

---

## Verified 4× Tesla V100-SXM2-32GB (NVLink NV2) Benchmarks

All measurements taken live over HTTP (`/v1/chat/completions`) on `4× Tesla V100-SXM2-32GB` (`TP4`, pure-HBM2 FP16 KV cache, `1,048,576` native context, Vision + Reasoning + ATEM Tool parsers enabled).

### `.v100w` Instant Warm Startup

| Component | Per-GPU Weight Footprint | Warm `.v100w` Load Time | Load Bandwidth |
| --- | ---: | ---: | ---: |
| Target 30B (`W8A16` packed) | `7.78 GiB` | **`3.63 s`** | `2.14 GiB/s` |
| DFlash-2 5L Draft (`W8A16` packed, 30 matrices) | `1.35 GiB` | **`1.07 s`** | `1.26 GiB/s` |

### Unified Adaptive Server (`W8A16 + DFlash-2 W8`, `SGLANG_DFLASH_MAX_BS=4`, `1,073,210` Pure-HBM2 FP16 KV, `4.53 GB` Free Headroom)

#### Unified Concurrency Sweep (`C=1..64` on One Live Server, Zero Restart, `reasoning_effort="low"`)

| Concurrency | Mode (Automatic) | Aggregate Decode | Per-User Decode | E2E Throughput | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `C=1` (Copy / Repeat) | DFlash-2 (`block=16`) | **`806.4 tok/s`** | `806.4 tok/s` | `551.2–689.4 tok/s` | Post-burst recovery: **`805.6 tok/s`** |
| `C=1` (Code, Greedy) | DFlash-2 (`block=16`) | **`223.3–264.9 tok/s`** *(467 peak)* | `223–265 tok/s` | `211.6–224.8 tok/s` | `18.7 ms/step` (`~90–94%` of V100 ceiling) |
| `C=2` (Code, Greedy) | DFlash-2 (`block=16`) | **`338.5 tok/s`** *(388.5 peak)* | `169.2 tok/s` | `261.7 tok/s` | |
| `C=4` (Code, Greedy) | DFlash-2 (`block=16`) | **`390.2–568.6 tok/s`** | `97.6–142.2 tok/s` | `325.3 tok/s` | Post-burst recovery: **`393.8 tok/s`** |
| `C=8` (Code, Greedy) | Auto 1-tok `DECODE` graph | **`623.1 tok/s`** | `77.9 tok/s` | `596.5 tok/s` | **+49%** vs leaving DFlash-2 on at `C=8` |
| `C=16` (Code, Greedy) | Auto 1-tok `DECODE` graph | **`1,119.9 tok/s`** | `70.0 tok/s` | `1,058.5 tok/s` | **~2× faster** than unbypassed verify (`~99%` of `--spec none`) |
| `C=16` (`temp=0.7`) | Auto 1-tok `DECODE` graph | **`1,094.7 tok/s`** | `68.4 tok/s` | `1,021.8 tok/s` | Stochastic (`top_p=0.95, top_k=64`) |
| `C=32` (Code, Greedy) | Auto 1-tok `DECODE` graph | **`1,710.7 tok/s`** | `53.5 tok/s` | `1,598.3 tok/s` | |
| `C=64` (Code, Greedy) | Auto 1-tok `DECODE` graph | **`2,153.2 tok/s`** | `33.6 tok/s` | `2,017.9 tok/s` | Matches `--spec none` within `1.6%` |

#### Single-Stream (`C=1`, `reasoning_effort="low"`) Workload Breakdown

| Workload | Sampling | Output Tokens | Live Decode Throughput | Speedup vs Non-Spec (`89.9 t/s`) |
| --- | --- | ---: | ---: | ---: |
| **Copy / Verbatim Repeat** | Greedy (`temp=0`) | 320 | **`806.4 tok/s`** | **8.97×** |
| **JSON Array Generation** | Greedy (`temp=0`) | 1014 | **`304.6 tok/s`** | **3.39×** |
| **Python Code Generation** | Greedy (`temp=0`) | 1024 | **`223.3–264.9 tok/s`** *(467 peak)* | **2.48–2.95×** |
| **Step-by-Step Math** | Greedy (`temp=0`) | 512 | **`264.3 tok/s`** | **2.94×** |
| **Technical Prose** | Greedy (`temp=0`) | 512 | **`129.1 tok/s`** | **1.44×** |
| **JSON Array (Stochastic)** | `temp=0.7, top_p=0.95, top_k=64` | 1024 | **`302.9 tok/s`** | **3.37×** |
| **Python Code (Stochastic)** | `temp=0.7, top_p=0.95, top_k=64` | 1024 | **`145.7–152.9 tok/s`** | **1.62–1.70×** |

#### Long-Context `C=1` DFlash-2 Decode (Volta `hmma.884` Shared-KV Flash-Verify, Cold Prompts)

| Context Length | Prompt Tokens | Cold Prefill | Steady Step Latency | 1024-tok Code Decode | Peak Steady Decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1K` | 1,325 | `3,939 tok/s` | **`18.7 ms/step`** | **`223.3 tok/s`** | `345.7 tok/s` |
| `16K` | 17,845 | `4,215 tok/s` | **`19.5 ms/step`** | **`198.9 tok/s`** | `338.2 tok/s` |
| `31K` | 34,645 | `4,056 tok/s` | **`20.35 ms/step`** *(only +1.6 ms vs 1K!)* | **`220.2 tok/s`** | `364.6 tok/s` |

#### DFlash-2 Long-Context Prefill + NIAH (`CHUNKED_PREFILL_SIZE=4096`)

| Context Length | Prompt Tokens | TTFT | Prefill Throughput | NIAH Retrieval |
| --- | ---: | ---: | ---: | :---: |
| `4K` | 3,898 | `0.89 s` | **`4,370 tok/s`** | PASS (`AMBER-4917`) |
| `16K` | 15,014 | `3.17 s` | **`4,734 tok/s`** | PASS (`COBALT-8302`) |
| `64K` | 59,473 | `14.55 s` | **`4,087 tok/s`** | PASS (`JADE-5729`) |

### Target-Only High-Concurrency Sweep (`--spec none`)

| Concurrency | W8A16 (`2,037,935` FP16 KV) | Exact FP16 (`--mode fp16`) |
| --- | ---: | ---: |
| `C=1` | **`89.9 tok/s`** (`11.1 ms/step`) | **`54.5 tok/s`** |
| `C=4` | **`331.4 tok/s`** | **`208.7 tok/s`** |
| `C=8` | **`629.3 tok/s`** | **`338.6 tok/s`** *(+14.5% vs cuBLAS)* |
| `C=16` | **`1,136.4 tok/s`** | **`577.7 tok/s`** |
| `C=32` | **`1,737.0 tok/s`** | **`1,052.4 tok/s`** |
| `C=64` | **`2,189.2 tok/s`** | **`1,836.5 tok/s`** |

Non-spec W8A16 Prefill + NIAH: `4.8K: 4,411 tok/s`, `18.8K: 4,412 tok/s`, `37.4K: 4,163 tok/s`, `74.6K: 3,677 tok/s` (4/4 NIAH PASS).

### Functional Verification (Live with DFlash-2 Active)

- **Reasoning parser (`--reasoning-parser muse`):** PASS (`reasoning_content` + final answer `1700` on `34 * 50`).
- **ATEM Tool calling (`--tool-call-parser muse`):** PASS both non-streaming and streaming (`get_weather({"city": "Tokyo"})`).
- **Multimodal vision (`--enable-multimodal`):** PASS (synthetic RGB scene description).
- **64K NIAH (`is_all_swa_dflash_draft` without compact cache):** PASS (`JADE-5729`, `4,087 tok/s`).

---

## SM70 Architecture & Kernel Engineering Summary

Every CUDA kernel in `python/sglang/jit_kernel/csrc/sm70_muse_glimmer.cu` and `sm70_nv2_p2p.cu` is `ptxas -v` verified at **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**:

1. **Zero-Spill W8A16 HMMA (`M <= 192`) + DirectPush NV2 Epilogue:**
   - Custom `hmma.884` W8A16 linear kernels for `M <= 192` cover both single-token decode and DFlash-2 block-16 verification up to `B=12` (cutting `C=8` `M=128` 52-layer verify body from `74.5 ms -> 44.9 ms`).
   - DirectPush NV2 epilogue on `o_proj` and `down_proj` pushes directly over 300 GB/s NVLink NV2 P2P buffers.
   - Strip-mined `fuse_silu_mul` (`2048`-row strips for `M > 2048`) cuts peak prefill MLP activation memory by `117 MiB`.
2. **Exact FP16 Zero-SMEM & HMMA Decode Kernels:**
   - `gemv_dyn<8>` (`M=5..8`, closing the cuBLAS `19.3 -> 27.1 ms` cliff for `+14.5%` at `C=8`), coalesced `bm16_bn32_bk64` (`M=9..16`), and `BM64×BN64` DirectPush (`C=64: 1,836.5 tok/s`).
3. **Volta `hmma.884` Shared-KV Flash-Verify & DFlash-2 Draft Attention:**
   - `muse_paged_verify_shared_kv_kernel` (`hmma.884` `Q@K^T` + 3-shuffle register online softmax + `.row.row` `P@V`, `0` spills): packs 8 Q heads × 8 queries = 64 rows/CTA so the 6 full-attention layers read each KV page once instead of 16× (`1.33 ms` @ 1K, `2.06 ms` @ 16K, `2.32 ms` @ 31K across all 52 layers — cutting the `+6.8 ms` 31K decode cliff to just `+1.6 ms`, `20.35 ms/step` at 35K context).
   - Dual CUDA graphs (`DECODE [1..64]` + capped `TARGET_VERIFY [1, 2, 4]`) with `SGLANG_DFLASH_MAX_BS=4`: shrinks target + draft graph memory from `3.47 GB -> 0.47 GB` (`4.53 GB` free VRAM headroom), doubles `C=16` throughput (`1,120 tok/s`), hits `2,153 tok/s` at `C=64`, and keeps `_ATTN_WS` statically sized (`2048` tiles) so post-burst `C=1` DFlash-2 recovers cleanly.
   - `dflash_draft_attn`: fused split-K attention with `out_scale = 1/256` and sliding-window support (`0.155–0.619 ms` for all 5 draft layers across `plen = 1..2048`, **178× faster** than Triton).
   - `is_all_swa_dflash_draft` in `triton_backend.py`: eliminates full-prefix `kv_indices` gather and `compact_cache` CPU-GPU syncs for 1M-context safety.
4. **DFlash-2 TP4 W8A16 + NV2 P2P + Scale-Before-AR Fix (`models/dflash.py`):**
   - Quantizes & packs 30 draft linear matrices into `.v100w` W8A16 format (`-643 MB/GPU`, `1.56 ms` vs `2.68 ms` cuBLAS FP16).
   - Fixes TP4 `DFlashMLP` scale-before-AllReduce ordering (`laguna_scale_output_sm70` before NV2 `push_ar_f16`).
5. **Hardware Ceiling Audit (`4× V100-SXM2-32GB`, `~780 GB/s` sustained HBM2/GPU):**
   - Non-spec W8A16 `C=1`: `11.1 ms/step` (`89.9 tok/s`) vs `~9.9 ms` HBM2 weight-read floor (`~89%` of silicon wall).
   - DFlash-2 `C=1`: `17.6–18.6 ms/step` (`13.4 ms` 52L target verify + `4.2 ms` 5L W8 draft/selector/mat) vs `~15.5–16.5 ms` realistic V100 floor (**`~90–94%`** of realistic hardware ceiling).
