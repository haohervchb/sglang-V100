# Muse-Glimmer-1.5-30B on 4× NVIDIA Tesla V100 32 GB NVLink

Full SM70 Volta integration and optimization guide for [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (`30B` dense 3:1 iRoPE hybrid: `39` SWA-2048 + `13` Full-Attention = `52` layers, `6656` hidden size, `32Q/2KV` -> `8Q/1KV` per GPU on TP4, `1M` native context, Vision encoder, `<|thought|>` reasoning, ATEM tool calling) and its official DFlash-2 drafter [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) (`5`-layer all-SWA block-16 draft model).

## Quick Start

### 1. Default — Pull Docker `:v8` and Play (No Repo Needed, Unified `C=1..64`, `1.07M` HBM2 KV)

All SM70 Muse-Glimmer, NV2 P2P, and `.v100w` fast-pack extensions (`120/120` kernels, `100% STACK:0 LOCAL:0`) are pre-compiled inside `geesegeesegeese/sglang-v100:v8.1`. Automatically scales DFlash-2 speculative block width across concurrency (`C=1..2: block=16`, `C=3..4: block=8`, `C=5..8: block=4`, `C=9..16: block=3` for both greedy and stochastic `t=1.0, top_k=64, top_p=0.95`) while routing `C=17..64` seamlessly to 1-token `DECODE` CUDA graphs (`SGLANG_DFLASH_TIERED=1`, `SGLANG_DFLASH_MAX_BS=16`, `CHUNKED_PREFILL_SIZE=8192`) on one live server with instant post-burst recovery:

```bash
docker pull geesegeesegeese/sglang-v100:v8.1
docker run --rm --entrypoint cat geesegeesegeese/sglang-v100:v8.1 /usr/local/bin/muse_glimmer.sh > muse_glimmer.sh
bash muse_glimmer.sh --port 8082
```

*(From a local git checkout, `bash scripts/muse_glimmer.sh --port 8082` runs the same launcher.)*

### 2. Target-Only Max-KV Mode (`--spec none`, `2.04M` Pure-HBM2 FP16 KV)

```bash
bash muse_glimmer.sh recreate --port 8082 --spec none
```

### 3. Exact FP16 Weights (Zero Weight Quantization)

```bash
bash muse_glimmer.sh recreate --port 8082 --mode fp16 --spec none
```

### 4. Host / Foreground Launch (Prepared Python Environment)

```bash
bash scripts/muse_glimmer.sh host --port 8082
# or directly:
MUSE_MODE=w8a16 MUSE_SPEC=dflash bash scripts/serve_muse_glimmer_v100.sh
```

> **Note on `reasoning_effort`:** `Muse-Glimmer-1.5-30B`'s chat template defaults to `reasoning_effort="xhigh"` (extended `<|thought|>` chains before visible content). For low-latency coding/JSON/assistant workloads, pass `"chat_template_kwargs": {"reasoning_effort": "low"}` in `/v1/chat/completions`.

---

## Verified 4× Tesla V100-SXM2-32GB (NVLink NV2) Benchmarks

All measurements taken live over HTTP (`/v1/chat/completions`, streaming with `include_usage=True`) on `4× Tesla V100-SXM2-32GB` (`TP4`, pure-HBM2 FP16 KV cache, `1,048,576` native context, Vision + Reasoning + ATEM Tool parsers enabled, `4.28 GB` free VRAM headroom, `56 s` cold-to-ready startup).

### Unified Tiered Server (`W8A16 + Tiered DFlash-2 W8`, `SGLANG_DFLASH_TIERED=1`, `SGLANG_DFLASH_MAX_BS=16`, `1,073,210` Pure-HBM2 FP16 KV)

#### Unified Concurrency Sweep (`C=1..64` on One Live Server, Zero Restart, Mixed 6-Scenario Workload)

| Concurrency | Mode (Automatic) | Steady Aggregate Decode | Server Peak | Per-User Decode | E2E Throughput | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `C=1` (Copy, `low` / default) | DFlash-2 (`block=16`) | **`687.3 tok/s`** | — | `687.3 tok/s` | `390.7–473.9 tok/s` | `16.3 ms/step`; post-burst recovery instant |
| `C=1` (Code AVL, `low`, `t=0` / `t=1.0`) | DFlash-2 (`block=16`) | **`471.8` / `322–424 tok/s`** | **`559 tok/s`** | `471.8 tok/s` | `461 tok/s` | `acc=6.3–9.5` after un-folded draft unary logits fix |
| `C=1` (JSON Schema, `low`, `t=0` / `t=1.0`) | DFlash-2 (`block=16`) | **`438.7` / `375.1 tok/s`** | `436 tok/s` | `438.7 tok/s` | `428 tok/s` | `acc=6.0–7.2` (`t=0` & default `t=1.0, k=64, p=0.95`) |
| `C=1` (Technical Prose, `low`, `t=0` / `t=1.0`) | DFlash-2 (`block=16`) | **`170.9` / `208.4 tok/s`** | `238 tok/s` | `170.9 tok/s` | `168 tok/s` | Non-repeating prose essay (`500` tok) |
| `C=4` (Mixed, `t=0` / `t=1.0`) | DFlash-2 (`block=8`) | **`667.1` / `665.8 tok/s`** | `788–1,164 tok/s` | `166.8 tok/s` | `517–567 tok/s` | Greedy & default stochastic match within 0.2% |
| `C=8` (Mixed, `t=0` / `t=1.0`) | DFlash-2 (`block=4`) | **`1,093.3` / `1,066.4 tok/s`** | `1,132 tok/s` | `136.7 tok/s` | `885–899 tok/s` | **+74%** vs 1-tok decode |
| `C=16` (Mixed, `t=0` / `t=1.0`) | DFlash-2 (`block=3`) | **`1,660.7` / `1,635–1,703 tok/s`** | **`2,039 tok/s`** | **`103.8` / `102.2–106.5 tok/s`** | `1,338–1,405 tok/s` | Sparse-TP verify with `final_logit_softcapping=20.0` |
| `C=32` (Mixed) | Auto 1-tok `DECODE` (`M=32`) | **`2,059.9 tok/s`** | `2,089 tok/s` | `64.4 tok/s` | `1,864.7 tok/s` | **+20%** vs previous W8A16 `1,711 tok/s` |
| `C=64` (Mixed) | Auto 1-tok `DECODE` (`M=64`) | **`2,889.9 tok/s`** | **`2,919 tok/s`** | **`45.2 tok/s`** | `2,614.4 tok/s` | **+34%** vs previous W8A16 `2,153 tok/s` (`21.8 ms/step`) |

#### `C=16` 6-Scenario Breakdown (`eff_block=3` Greedy vs Auto 1-tok `DECODE` Stochastic)

| Scenario | `C=16` Greedy Steady (`eff_block=3`) | `C=16` Greedy Per-Stream | `C=16` Greedy Peak | `C=16` Stochastic (`temp=0.7, top_p=0.95`) |
| --- | ---: | ---: | ---: | ---: |
| **Math & Logic** | **`2,009.3 tok/s`** | `126.1 tok/s` | `2,039 tok/s` | **`1,174.9 tok/s`** (`73.4 tok/s/user`) |
| **JSON Structured** | **`1,834.5 tok/s`** *(1,884 `low`)* | `117.5 tok/s` | `1,963 tok/s` | **`1,176.1 tok/s`** (`73.5 tok/s/user`) |
| **Doc QA** | **`1,664.7 tok/s`** | `107.6 tok/s` | `1,626 tok/s` | **`1,172.6 tok/s`** (`73.3 tok/s/user`) |
| **Prose & Story** | **`1,578.9 tok/s`** | `102.5 tok/s` | `1,993 tok/s` | **`1,173.7 tok/s`** (`73.4 tok/s/user`) |
| **Code Generation** | **`1,554.4 tok/s`** | `97.8 tok/s` | `1,525 tok/s` | **`1,175.2 tok/s`** (`73.5 tok/s/user`) |
| **General Analysis** | **`1,408.3 tok/s`** | `93.2 tok/s` | `2,827 tok/s` | **`1,174.5 tok/s`** (`73.4 tok/s/user`) |

#### Long-Context Cold Prefill + `C=1` DFlash-2 Decode + NIAH (`CHUNKED_PREFILL_SIZE=8192`)

| Context | Prompt Tokens | TTFT | E2E Prefill | Peak Chunk Prefill | `C=1` Decode | `accept len` | NIAH Retrieval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `1K` | 1,244 | `0.30 s` | `4,167 tok/s` | — | **`277.9 tok/s`** | `5.64` | **PASS** |
| `6K` | 6,472 | `1.27 s` | **`5,106 tok/s`** | — | **`246.1 tok/s`** | `3.94` | **PASS** |
| `16K` | 17,146 | `3.47 s` | **`4,938 tok/s`** | **`6,227 tok/s`** | **`219.7 tok/s`** | `4.09` | **PASS** |
| `32K` | 34,066 | `7.17 s` | **`4,753 tok/s`** | **`5,723 tok/s`** | **`198.2 tok/s`** | `3.92` | **PASS** |
| `64K` | 69,977 | `16.02 s` | **`4,368 tok/s`** | **`5,073 tok/s`** | **`171.7 tok/s`** | `3.69` | **PASS** |
| `100K` | 110,406 | `27.53 s` | **`4,010 tok/s`** | **`5,145 tok/s`** | **`151.1 tok/s`** | `3.49` | **PASS** |

#### Realistic Non-Repeating Long-Context `C=1` Sweep (`1K -> 48K`, `max_tokens=500`, Greedy vs Default Stochastic `t=1.0, top_k=64, top_p=0.95`)

| Context | Prompt Tokens | Cold Prefill | `C=1` Greedy (`t=0`) | `C=1` Default Stochastic (`t=1.0, k=64, p=0.95`) |
| --- | ---: | ---: | ---: | ---: |
| `1K` | `1,305` | `4,028 tok/s` | **`179.6 tok/s`** | **`157.5 tok/s`** |
| `6K` | `7,924` | **`5,237 tok/s`** | **`151.0 tok/s`** | **`150.6 tok/s`** |
| `16K` | `21,160` | **`5,029 tok/s`** | **`145.3 tok/s`** | **`148.8 tok/s`** |
| `36K` | `47,563` | **`4,708 tok/s`** | **`154.8 tok/s`** | **`143.1 tok/s`** |
| `53K` NIAH | `53,493` | **`4,643 tok/s`** | — | **`143.2 tok/s`** (**PASS**) |

### Target-Only Reference (`--spec none`)

| Concurrency | W8A16 (`2,037,935` FP16 KV) | Exact FP16 (`--mode fp16`) |
| --- | ---: | ---: |
| `C=1` | **`89.9 tok/s`** (`11.1 ms/step`) | **`54.5 tok/s`** |
| `C=4` | **`331.4 tok/s`** | **`208.7 tok/s`** |
| `C=8` | **`629.3 tok/s`** | **`338.6 tok/s`** *(+14.5% vs cuBLAS)* |
| `C=16` | **`1,136.4 tok/s`** | **`577.7 tok/s`** |
| `C=32` | **`2,042+ tok/s`** *(with row-streamed W8A16)* | **`1,052.4 tok/s`** |
| `C=64` | **`2,877+ tok/s`** *(with row-streamed W8A16)* | **`1,836.5 tok/s`** |

### Functional Verification (Post-Burst + Post-110K, Live with Tiered DFlash-2 Active)

- **Reasoning parser (`--reasoning-parser muse`):** PASS (`reasoning_content` + exact answer `1700` on `25 * 68`).
- **ATEM Tool calling (`--tool-call-parser muse`):** PASS both non-streaming and streaming (`get_weather({"city": "Tokyo"})`).
- **Multimodal vision (`--enable-multimodal`):** PASS (`red` dominant-color PNG recognition).
- **Long-context NIAH (`1K`, `6K`, `16K`, `32K`, `64K`, `110K`):** 6/6 PASS, `0` server error/traceback lines.

---

## SM70 Architecture & Kernel Engineering Summary

Every CUDA kernel in `python/sglang/jit_kernel/csrc/sm70_muse_glimmer.cu` (**`120/120` kernels**) and `sm70_nv2_p2p.cu` is `cuobjdump --dump-resource-usage` verified at **`STACK:0 LOCAL:0` (`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`)**:

1. **Transposed `[K, N]` W8A16 Dequant + Cached Volta `(OP_N, OP_N)` `cublasLtMatmul` (`s884gemm`) Prefill:**
   - `muse_dequant_packed_u8_kn_kernel` unpacks MMA-packed W8A16 weights directly into `[K, N]` FP16 (`max_err = 0.000000`) and calls cached `cublasLtMatmul(OP_N, OP_N)` so Volta hits its `256×128 s884gemm` fast path (**`101.4 TFLOPs`** sustained = 94% of V100 silicon wall; 52L prefill GEMMs `M=4096: 650 -> 600 ms`, `M=8192: 1,260 -> 1,164 ms`).
   - Chunked SP4 `project_target_hidden` in `models/dflash.py` shards `[M, 33280] -> [M, 6656]` across TP4 for all `M >= 256` (including `M=8192` and non-multiples-of-4), pushing 8K prefill chunks to **`6,227 tok/s`**.
2. **Native Volta `hmma.884` GQA-8 Direct-Paged Prefill Attention (`muse_paged_prefill_d128_kernel`, `BM=128 × BN=96`):**
   - Reads paged KV directly via `req_to_token` (zero gather copy), shares each K/V tile across all 8 Q heads per KV group, and fuses `sigmoid(gate)` into the epilogue (`max_err <= 0.00012`).
   - Cuts `39× SWA-2048` by **2.77–3.01×** (`83.8 -> 30.3 ms` @ 4K, `171.2 -> 56.9 ms` @ 8K) and `13× Full-Attention` at `100K` from `695.3 -> 436.8 ms` (`128K: 918.0 -> 555.4 ms`), sustaining **`4,010 tok/s`** end-to-end at `110K` tokens.
3. **Row-Streamed W8A16 `muse_w8a16_rows_sm70_kernel` (`M=9..192`) + Single-Wave `Units=3` 3-Way Peer-Rotated DirectPush:**
   - Double-buffered SMEM A-ring (1 barrier / 256 K), 2-ahead `__ldcs` weight prefetch, 128B coalesced epilogues, and `Units=3, S=4` (`70 CTAs` = 1 wave on 80 SMs) for wide matrices including `o_proj`/`down_proj` (`N=6656`) and `lm_head` (`N=50528`).
   - 52L W8A16 GEMMs drop to **`8.71 ms` (`M=16`, `810 GB/s`)**, **`9.46 ms` (`M=32`, `746 GB/s`)**, **`11.56 ms` (`M=48`)**, **`14.15 ms` (`M=64`, 1.80× faster)**; `lm_head` `[50528×6656]` drops to **`0.419 ms` (`M=16`) / `0.689 ms` (`M=64`)**; single-wave `DirectPush` cuts `104× DP+RecvNorm` from `5.52 -> 3.24 ms` (`M=64`) and `3.14 -> 1.30 ms` (`M=32`).
4. **4-Tier DFlash-2 Multi-Block-Size CUDA Graphs (`SGLANG_DFLASH_TIERED=1`, `SGLANG_DFLASH_MAX_BS=16`):**
   - Captures 4 contiguous target + draft verify tiers (`(3, [10,12,14,16])`, `(4, [5,6,8])`, `(8, [3,4])`, `(16, [1,2])`) with folded per-tier `_DFlash2GraphSampler` alongside full `DECODE [1..64]` graphs in `4.28 GB` free VRAM headroom.
   - Delivers **`1,635–2,009 tok/s`** at `C=16` (`block=3`, `M=48`) for **both** greedy and default stochastic (`t=1.0, top_k=64, top_p=0.95`) while routing `C >= 17` to 1-token `DECODE` (`2,060 tok/s` at `C=32`, `2,890 tok/s` steady / `2,919` peak at `C=64`).
   - **Exact Draft Unary-Logit Un-Folding + Sparse-TP Softcap (`models/dflash.py`, `models/muse_glimmer.py`, `speculative/dflash_utils.py`):** Compensates target `lm_head._folded_output_multiplier` (`0.196116135` -> `5.099x` on `[M, 16]` FP32 top-k unary logits) so `DFlash2DraftModel` + `CandidateSelector` match upstream raw-head logit scales (`+40–315%` stochastic/code `accept len`), and applies target `final_logit_softcapping=20.0` directly on `[M, k]` FP32 top-k logits in sparse-TP verification.
5. **Volta `hmma.884` Shared-KV Flash-Verify & DFlash-2 Draft Attention:**
   - `muse_paged_verify_shared_kv_kernel` packs 8 Q heads × 8 queries = 64 rows/CTA (`0` spills), keeping `C=1` decode fast all the way to **`110K` context** (`151–220 tok/s`).
   - `dflash_draft_attn` (`0.155–0.619 ms` for all 5 draft layers, **178× faster** than Triton) + `is_all_swa_dflash_draft` for 1M-context safety.
