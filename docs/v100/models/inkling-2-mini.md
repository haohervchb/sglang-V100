# Serving `thinkingmachines/Inkling-2-Mini` on Tesla V100 (SM70)

`thinkingmachines/Inkling-2-Mini` (`26B-A5.4B` looped Mixture-of-Experts with
multimodal vision, `inkling` reasoning, `inkling2` tool calling, and bundled
`mtp.safetensors` DSPARK-7 speculative decoding) runs natively on Volta SM70
across **7 V100 hardware topologies** — from a single 32 GB card or dual 16 GB
PCIe cards up to 4× 32 GB NVLink SXM2.

## Supported V100 Hardware Profiles

Select a profile via `INKLING2_PROFILE=<profile>` (Docker/host) or `--profile <profile>`:

| Profile | Hardware | TP | Interconnect | Target KV | Context / Max KV Tokens | Peak VRAM (No-Spec / DSPARK) |
| --- | --- | ---: | --- | --- | --- | --- |
| `nvlink-4x32` | 4× V100 32 GB SXM2 | 4 | NVLink | FP16 | 131K / 262,144 | 19,088 / 21,416 MiB |
| `nvlink-2x32` | 2× V100 32 GB SXM2 | 2 | NVLink | FP16 | 131K / 163,840 | 25,644 / 28,140 MiB |
| `1x32` | 1× V100 32 GB | 1 | Single GPU | FP16 | 65K / 45,056 | 27,826 / 29,976 MiB |
| `nvlink-4x16` | 4× V100 16 GB SXM2 | 4 | NVLink | FP16 | 65K / 98,304 | **11,912 / 13,500 MiB** |
| `nvlink-2x16` | 2× V100 16 GB SXM2 | 2 | NVLink | FP8 E5M2 | 32K / 32,768 | **13,010 / 14,736 MiB** |
| `pcie-2x32` | 2× V100 32 GB PCIe | 2 | PCIe Gen3 x16 | FP16 | 131K / 163,840 | 25,530 / 28,032 MiB |
| `pcie-2x16` | 2× V100 16 GB PCIe | 2 | PCIe Gen3 x16 | FP8 E5M2 | 32K / 32,768 | **12,880 / 14,608 MiB** |

All three 16 GB configurations (`nvlink-4x16`, `nvlink-2x16`, `pcie-2x16`) enforce
a hard per-GPU memory ceiling below 16 GB (`< 16,000 MiB/GPU`, with `1.2–4.1 GiB`
of free headroom thanks to online W8A16 dense quantization and FP16 frozen AttnRes
blocks) through C16 concurrency in both target-only and DSPARK modes.

---

## Measured V100 Performance Across All 7 Topologies

All 14 runs below were measured cold (`POST /flush_cache` before each prompt/batch),
validating exact arithmetic (`37 * 43 = 1591`), multimodal vision (`Red`), and
`inkling2` function calling (`get_weather(Sydney)`) on every configuration.
PCIe profiles were verified on SXM2 hardware with `NCCL_P2P_DISABLE=1`,
`SGLANG_SM70_NV2_P2P=0`, and `--disable-custom-all-reduce`.
- **Math (C1)** is end-to-end single-request chain-of-thought reasoning throughput (`temperature=0`).
- **Prefill** reports end-to-end client throughput (`prompt_tokens / TTFT`), with steady chunk server throughput in parentheses where measured.
- **C1 / C4 / C8 / C16** report end-to-end aggregate decode throughput across concurrent streams, with steady CUDA-graph server throughput in parentheses.

| Profile | Mode | Math (C1) | 1K Prefill | 8K Prefill (e2e / steady) | 25.6K Prefill | C1 Decode (e2e / steady) | C4 Decode (e2e / steady) | C8 Decode (e2e / steady) | C16 Decode (e2e / steady) | Accept Len (Math / C16) | Peak MiB/GPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nvlink-4x32` | Target-only | 125.2 tok/s | **6,842** | **10,651** (12,820) | **10,591** | **130.1** (139.6) | **385.7** (428.7) | **592.2** (639.8) | **1,015.7** (1,133.2) | 1.00 | 19,088 |
| `nvlink-4x32` | DSPARK-7 | **233.6 tok/s** | 6,495 | 10,482 (12,715) | 10,420 | 128.5 | 304.6 | 472.3 | 768.0 | 4.20 / 2.15 | 21,416 |
| `nvlink-4x16` | Target-only | 124.2 tok/s | **6,837** | **10,009** (10,810) | **9,587** | **128.3** (137.9) | **374.7** (419.3) | **593.2** (650.3) | **1,001.8** (1,120.7) | 1.00 | **11,912** |
| `nvlink-4x16` | DSPARK-7 | **230.4 tok/s** | 6,376 | 9,835 (10,707) | 9,489 | 118.7 (124.8) | 304.6 (366.3) | 489.6 | 756.9 (786.5) | 4.20 / 2.12 | **13,500** |
| `nvlink-2x32` | Target-only | 110.1 tok/s | **4,948** | **6,838** (7,554) | **6,406** | **111.7** (121.2) | **261.4** (327.6) | **486.0** (529.7) | **745.2** (861.9) | 1.00 | 25,644 |
| `nvlink-2x32` | DSPARK-7 | **188.8 tok/s** | 4,736 | 6,791 (7,529) | 6,378 | 99.5 (110.7) | 229.3 | 369.7 | 497.5 (541.4) | 4.20 / 2.11 | 28,140 |
| `nvlink-2x16` | Target-only | 109.2 tok/s | **5,087** | **6,442** (6,617) | **5,956** | **113.4** (121.5) | **290.9** (312.8) | **478.3** (512.6) | **765.4** (860.1) | 1.00 | **13,010** |
| `nvlink-2x16` | DSPARK-7 | **194.4 tok/s** | 4,925 | 6,256 (6,559) | 5,951 | 92.1 (102.8) | 222.9 | 349.6 | 504.1 (530.9) | 4.22 / 2.12 | **14,736** |
| `pcie-2x32` | Target-only | 96.0 (100.5)* | **3,328** | **4,113** (4,909) | **3,980** | **96.0** (101.4) | **162.7*** (267.6) | **271.4*** (442.7) | **414.1*** (659.5) | 1.00 | 25,530 |
| `pcie-2x32` | DSPARK-7 | **160.6 tok/s** | 3,293 | 4,099 (4,901) | 3,990 | 79.4 | 183.7 (199.6) | 255.5 (266.0) | 370.6 (390.7) | 4.17 / 2.15 | 28,032 |
| `pcie-2x16` | Target-only | 92.6 tok/s | **3,358** | **3,976** (4,040) | **3,790** | **93.9** (100.4) | **246.1** (264.9) | **399.1** (431.9) | **582.9** (640.9) | 1.00 | **12,880** |
| `pcie-2x16` | DSPARK-7 | **161.7 tok/s** | 3,303 | 3,968 (4,028) | 3,776 | 82.4 | 184.0 | 269.6 | 384.2 (407.5) | 4.17 / 2.35 | **14,608** |
| `1x32` | Target-only | 84.9 tok/s | **3,499** | **4,243** | **3,660** | **94.1** (99.4) | **222.9** (235.1) | **349.7** | **567.3** (623.9) | 1.00 | 27,826 |
| `1x32` | DSPARK-7 | **157.2 tok/s** | 3,398 | 4,216 | 3,798 | 63.9 | 160.9 (185.0) | 222.8 | 325.9 (332.8) | 4.20 / 2.26 | 29,976 |

*`pcie-2x32` Target-only ran cold right after first-time `.v100w` pack creation, so its first-request math (`58.3` e2e) and e2e C4/C8/C16 timings included initial NCCL/Triton JIT warmup; steady server decode (`101.4` C1 / `267.6` C4 / `442.7` C8 / `659.5` C16 tok/s) slightly exceeds warm `pcie-2x16` (`100.4` / `264.9` / `431.9` / `640.9` steady, `582.9` C16 e2e).*

### Choosing `INKLING2_SPEC=dspark` vs `INKLING2_SPEC=none`
- **`dspark` (default, `--spec`):** Uses the bundled `mtp.safetensors` 3-layer bidirectional + Markov-RNN drafter (`block_size=8`, `gamma=7`). Best for **single-stream / low-concurrency coding, math, tool calls, and structured reasoning** where acceptance averages `3.5–4.5` tokens/step, delivering **1.7×–1.9×** faster C1 generation (`233.6` vs `125.2 tok/s` on `nvlink-4x32`, `194.4` vs `109.2` on `nvlink-2x16`, `161.7` vs `92.6` on `pcie-2x16`, `157.2` vs `84.9` on `1x32`).
- **`none` (`--no-spec`):** Best for **high-concurrency (`C4–C16`) open-ended serving** and maximum KV capacity. Because `none` evaluates `16` tokens/step at C16 instead of DSPARK's `128` verify tokens/step (`8×` verify FLOPs vs `~2.1×` open-ended acceptance), target-only achieves **1.3×–1.7× higher aggregate C16 throughput** (`1,015.7` e2e / `1,133.2` steady tok/s on `nvlink-4x32`, `765.4 / 860.1` on `nvlink-2x16`, `582.9 / 640.9` on `pcie-2x16`, `567.3 / 623.9` on `1x32`) while saving `~1.6–2.5 GiB/GPU` of draft weights, KV cache, and CUDA graphs.

---

## Quickstart: Repo-Free Docker (`inkling2.sh`)

**No git checkout, Conda environment, or host CUDA toolkit is needed.** Extract
the standalone launcher directly from the Docker image and start your profile:

```bash
export INKLING2_IMAGE=geesegeesegeese/sglang-v100:latest
docker pull "$INKLING2_IMAGE"
docker run --rm --entrypoint cat "$INKLING2_IMAGE" /usr/local/bin/inkling2.sh > inkling2.sh

# Default: 4x V100 32 GB NVLink with DSPARK speculative decoding on port 8082
bash inkling2.sh
```

Select any of the 7 hardware profiles or switch between DSPARK and target-only via environment variables:

```bash
# 4x V100 32 GB NVLink for max C4-C16 concurrency throughput (1,016 e2e / 1,133 steady tok/s):
INKLING2_PROFILE=nvlink-4x32 INKLING2_SPEC=none bash inkling2.sh recreate

# Dual V100 16 GB PCIe (FP8 E5M2 KV, <15 GB/GPU):
INKLING2_PROFILE=pcie-2x16 bash inkling2.sh recreate

# Single V100 32 GB without speculative decoding (567 e2e / 624 steady tok/s @ C16):
INKLING2_PROFILE=1x32 INKLING2_SPEC=none bash inkling2.sh recreate

# 4x V100 16 GB NVLink (<14 GB/GPU):
INKLING2_PROFILE=nvlink-4x16 bash inkling2.sh recreate
```

Manage the container:

```bash
bash inkling2.sh logs
bash inkling2.sh status
bash inkling2.sh stop
```

### `.v100w` Instant Startup in Repo-Free Docker
1. All 9 SM70 C++/CUDA extensions (including `sm70_inkling2_ops`, `sm70_inkling2_moe`, `sm70_v100w_loader`, and `sm70_nv2_p2p`) are pre-compiled inside `/opt/sglang-v100-prebuilt/` in the Docker image — zero `nvcc`/`ninja` compilation occurs at startup.
2. `inkling2.sh` mounts `$HOME/.cache/huggingface` into `/root/.cache/huggingface`. On the first launch (when `>= 25 GB` of disk space is free), the loader automatically serializes the post-processed per-rank GPU slabs (including online W8A16 dense projections and TP-sharded NVFP4/MXFP8 MoE packs) into `~/.cache/huggingface/v100w-packs/Inkling2*.v100w` (`~4.8 GiB/rank` target + `~0.21 GiB/rank` MTP on TP4; `~9.3 GiB/rank` on TP2).
3. Every subsequent `start`, `restart`, or `recreate` streams the `.v100w` rank slabs directly into GPU HBM via multi-threaded pinned-ring `pread` + async H2D in **2.3–2.5 seconds** (up to `4.0 GiB/s/rank`), reaching `/health = 200` (including target + draft CUDA graph capture) in **71–80 seconds**. Set `SGLANG_SM70_FAST_PACK=0` to disable `.v100w` caching on constrained disks.

---

## Foreground Host Launch

From an installed `sglang-v100` checkout on `main`:

```bash
# 4x V100 32 GB NVLink (DSPARK-7 for max C1 reasoning: 233.6 tok/s)
bash scripts/serve_inkling2_mini_v100.sh --profile nvlink-4x32

# 4x V100 32 GB NVLink (target-only for max C8-C16 throughput: 1,016 e2e / 1,133 steady tok/s)
bash scripts/serve_inkling2_mini_v100.sh --profile nvlink-4x32 --no-spec

# 2x V100 16 GB PCIe
bash scripts/serve_inkling2_mini_v100.sh --profile pcie-2x16
```

---

## SM70 Architecture & Kernel Optimizations

`Inkling-2-Mini` combines a 24-physical-layer / 48-visit looped transformer
(`6` prelude + `3 × 12` core passes + `6` coda), Block-Attention Residuals
(`AttnRes`), 4-tap depthwise `ShortConvolution` on hidden/K/V streams,
learned `d_rel=16 -> 1024` relative-position biases + `GateSink` sigmoid output
gating, and 128-expert top-8 `NVFP4` / `MXFP8` MoE (`44` NVFP4 + `4` MXFP8 visits)
with `gate_softcap=4.0` / `up_softcap=25.0`.

Key Volta SM70 kernels (`python/sglang/jit_kernel/csrc/sm70_inkling2_moe.cu`,
`python/sglang/jit_kernel/csrc/sm70_inkling2_ops.cu`, and Python wrappers):
- **Register-Decoded TP-Sharded NVFP4 & MXFP8 MoE (`sm70_inkling2_moe.cu`):** Scale-hoisted register decode kernels (`decode_w13`, `decode_w2`), paired-2 token reuse kernels (`paired2_w13`, `paired2_w2` with deterministic `moe_reduce_topk8_vec8_kernel` for `M=4..28`), and tuned `hmma.884` Tensor Core grouped GEMM (`BM=8/16/32`, `BN=64` split-K) with fused softcaps across TP1/TP2/TP4 (`4.5×–9.5×` overall speedup across topologies).
- **Online W8A16 Dense Projections + Narrow-K HMMA (`SGLANG_SM70_INKLING2_W8A16=1`):** Quantizes `kvqr`, `wo_ud`, `message_controllers`, `lm_head` sidecar, and MTP folded projections to per-row `uint8 (q+128) + FP16 scale` at load time, cutting dense HBM traffic and VRAM ~2×; pairs `BN=16` warp-streaming GEMV with `dense_w8_hmma_tile_kernel` (`BN=64`) for `K=64` controller projections and `dense_tiny_n_kernel` (`N<=16`) for `dyn_sconv`.
- **Volta `hmma.884` `BM=32, BN=64` Flash-Attention + Relative-Bias + Fused `GateSink` (`rel_extend_attn`):** Unioned shared-memory `BN=64` Tensor Core prefill kernel supporting FP16 and FP8 E5M2 paged KV caches (`10.65K` e2e / `12.82K` steady tok/s 8K prefill on 4× V100).
- **Fused 2-Kernel `msg_ctrl_fused_prefill` & Split-K Decode Controller:** Eliminates `151 MB` of intermediate `pair`/`gf_raw` prefill allocations with exact `(1 - tanh(f))*d + tanh(g)*m` HMMA fusion, plus `msg_ctrl_down_splitk_hmma_kernel` (`2.5×` faster at `T=5..32`).
- **Split-K HMMA F32 Router (`router_hmma_f32_splitk_kernel`), 2-Barrier FP16 `AttnRes`, & Strided Fused `ShortConvolution`:** `SPLIT_K=9` router cuts C16 routing `2.5×`; 1-pass `block_attn_res_h2304_1pass_kernel` reads FP16 frozen blocks (`SGLANG_SM70_INKLING2_FP16_BLOCKS=1`); static decode `kv_sconv` fuses directly into `qkvr_norm_clip_kernel` (deleting 80 kernel launches/step) and strided `sconv4` deletes 96 contiguous copies/step.
- **NV2 3-Peer P2P AllReduce & Folded DSPARK-7 Proposal Graph:** Uses 300 GB/s NVLink P2P collectives on NVLink profiles (auto-disabled on PCIe profiles) and a W8A16-accelerated 7-step Markov-RNN draft CUDA graph with 8-byte TP top-1 argmax gather.

---

## API Examples (Reasoning, Vision, and Tool Calling)

### Chat / Reasoning
```bash
curl -sS http://127.0.0.1:8082/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "thinkingmachines/Inkling-2-Mini",
    "messages": [{"role": "user", "content": "Compute 37 * 43 step by step."}],
    "temperature": 0,
    "max_tokens": 256
  }' | jq
```

### Multimodal Vision
```bash
curl -sS http://127.0.0.1:8082/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "thinkingmachines/Inkling-2-Mini",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg"}},
        {"type": "text", "text": "Describe this image concisely."}
      ]
    }],
    "temperature": 0,
    "max_tokens": 128
  }' | jq
```

### Tool Calling (`--tool-call-parser inkling2`)
```bash
curl -sS http://127.0.0.1:8082/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "thinkingmachines/Inkling-2-Mini",
    "messages": [{"role": "user", "content": "What is the current weather in Paris?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"]
        }
      }
    }],
    "temperature": 0,
    "max_tokens": 192
  }' | jq
```
