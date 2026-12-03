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
| `nvlink-4x32` | 4× V100 32 GB SXM2 | 4 | NVLink | FP16 | 131K / 262,144 | 17,936 / 22,026 MiB |
| `nvlink-2x32` | 2× V100 32 GB SXM2 | 2 | NVLink | FP16 | 131K / 163,840 | 24,200 / 28,640 MiB |
| `1x32` | 1× V100 32 GB | 1 | Single GPU | FP16 | 65K / 45,056 | 27,032 / 32,078 MiB |
| `nvlink-4x16` | 4× V100 16 GB SXM2 | 4 | NVLink | FP16 | 65K / 98,304 | 11,356 / 14,788 MiB |
| `nvlink-2x16` | 2× V100 16 GB SXM2 | 2 | NVLink | FP8 E5M2 | 32K / 32,768 | 12,410 / 15,928 MiB |
| `pcie-2x32` | 2× V100 32 GB PCIe | 2 | PCIe Gen3 x16 | FP16 | 131K / 163,840 | 24,080 / 28,532 MiB |
| `pcie-2x16` | 2× V100 16 GB PCIe | 2 | PCIe Gen3 x16 | FP8 E5M2 | 32K / 32,768 | 12,278 / 15,800 MiB |

All three 16 GB configurations (`nvlink-4x16`, `nvlink-2x16`, `pcie-2x16`) enforce
a hard per-GPU memory ceiling below 16 GB (`< 16,000 MiB/GPU`) through C16
concurrency in both target-only and DSPARK modes.

---

## Measured V100 Performance Across All 7 Topologies

All rows below were measured cold (`POST /flush_cache` before each prompt/batch)
with 256 generated tokens per request, validating exact arithmetic (`37 * 43 = 1591`),
multimodal vision, and `inkling2` function calling on every run.
- **Math (C1)** is end-to-end single-request chain-of-thought reasoning throughput (`temperature=0`).
- **C1 / C4 / C8 / C16** are pure aggregate decode token/s across concurrent streams (excluding TTFT).

| Profile | Mode | Math (C1) | 1K Prefill | 8K Prefill | 25.6K Prefill | C1 Decode | C4 Decode | C8 Decode | C16 Decode | Accept Len | Peak MiB/GPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `nvlink-4x32` | DSPARK-7 | **64.9 tok/s** | 1,928 tok/s | 2,383 tok/s | 2,312 tok/s | 29.9 tok/s | 63.0 tok/s | **131.9 tok/s** | **221.7 tok/s** | 2.59 | 22,026 |
| `nvlink-4x32` | Target-only | 34.8 tok/s | 2,045 tok/s | **2,422 tok/s** | **2,337 tok/s** | **35.2 tok/s** | **78.7 tok/s** | 117.8 tok/s | 174.2 tok/s | 1.00 | 17,936 |
| `nvlink-4x16` | DSPARK-7 | **65.5 tok/s** | 1,878 tok/s | 2,319 tok/s | 2,244 tok/s | 32.9 tok/s | 56.9 tok/s | **116.8 tok/s** | **214.0 tok/s** | 2.65 | 14,788 |
| `nvlink-4x16` | Target-only | 34.7 tok/s | **2,046 tok/s** | **2,354 tok/s** | **2,267 tok/s** | **35.2 tok/s** | **80.1 tok/s** | 116.5 tok/s | 175.7 tok/s | 1.00 | 11,356 |
| `nvlink-2x32` | DSPARK-7 | **45.3 tok/s** | 1,341 tok/s | 1,565 tok/s | 1,519 tok/s | 22.8 tok/s | 42.7 tok/s | 78.1 tok/s | **126.5 tok/s** | 2.54 | 28,640 |
| `nvlink-2x32` | Target-only | 28.3 tok/s | **1,421 tok/s** | **1,613 tok/s** | **1,534 tok/s** | **28.8 tok/s** | **54.7 tok/s** | **78.3 tok/s** | 111.9 tok/s | 1.00 | 24,200 |
| `nvlink-2x16` | DSPARK-7 | **42.5 tok/s** | 1,341 tok/s | 1,551 tok/s | 1,477 tok/s | 19.4 tok/s | 39.7 tok/s | 74.1 tok/s | **127.5 tok/s** | 2.59 | 15,928 |
| `nvlink-2x16` | Target-only | 28.0 tok/s | **1,420 tok/s** | **1,574 tok/s** | **1,493 tok/s** | **28.4 tok/s** | **55.6 tok/s** | **77.3 tok/s** | 110.8 tok/s | 1.00 | 12,410 |
| `pcie-2x32` | DSPARK-7 | **43.7 tok/s** | 1,197 tok/s | 1,377 tok/s | 1,327 tok/s | 22.3 tok/s | 40.2 tok/s | **76.8 tok/s** | **114.2 tok/s** | 2.52 | 28,532 |
| `pcie-2x32` | Target-only | 26.9 tok/s | **1,245 tok/s** | **1,396 tok/s** | **1,339 tok/s** | **27.1 tok/s** | **53.5 tok/s** | 75.6 tok/s | 106.6 tok/s | 1.00 | 24,080 |
| `pcie-2x16` | DSPARK-7 | **41.0 tok/s** | 1,199 tok/s | 1,352 tok/s | 1,299 tok/s | 23.9 tok/s | 35.9 tok/s | **76.5 tok/s** | **116.9 tok/s** | 2.55 | 15,800 |
| `pcie-2x16` | Target-only | 26.6 tok/s | **1,259 tok/s** | **1,371 tok/s** | **1,311 tok/s** | **27.1 tok/s** | **53.7 tok/s** | 73.8 tok/s | 106.0 tok/s | 1.00 | 12,278 |
| `1x32` | DSPARK-7 | **29.2 tok/s** | 891 tok/s | 1,014 tok/s | 953 tok/s | 14.4 tok/s | 25.2 tok/s | 45.5 tok/s | **77.3 tok/s** | 2.56 | 32,078 |
| `1x32` | Target-only | 20.6 tok/s | **936 tok/s** | **1,028 tok/s** | **961 tok/s** | **21.2 tok/s** | **36.7 tok/s** | **47.5 tok/s** | 65.7 tok/s | 1.00 | 27,032 |

### Choosing `INKLING2_SPEC=dspark` vs `INKLING2_SPEC=none`
- **`dspark` (default):** Uses the bundled `mtp.safetensors` 3-layer bidirectional + Markov-RNN drafter (`block_size=8`, `gamma=7`). Delivers **1.4×–1.9×** faster single-stream generation on code, math, tool calls, and structured reasoning, and **+10% to +27%** higher aggregate decode throughput at `C8–C16`.
- **`none` (`--no-spec`):** Saves `~3.4–4.4 GiB/GPU` of draft weights, KV cache, and CUDA graphs (recommended on tight `2×16 GB` or `1×32 GB` setups when maximizing KV context capacity or serving high-entropy creative text at `C1–C4`).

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

Select any of the 7 hardware profiles or disable speculative decoding via environment variables:

```bash
# Dual V100 16 GB PCIe (FP8 E5M2 KV, <16 GB/GPU):
INKLING2_PROFILE=pcie-2x16 bash inkling2.sh recreate

# Single V100 32 GB without speculative decoding (maximum free KV headroom):
INKLING2_PROFILE=1x32 INKLING2_SPEC=none bash inkling2.sh recreate

# 4x V100 16 GB NVLink:
INKLING2_PROFILE=nvlink-4x16 bash inkling2.sh recreate
```

Manage the container:

```bash
bash inkling2.sh logs
bash inkling2.sh status
bash inkling2.sh stop
```

### `.v100w` Instant Startup in Repo-Free Docker
1. All SM70 C++/CUDA extensions (`sm70_inkling2_ops`, `sm70_v100w_loader`, `sm70_nv2_p2p`, etc.) are pre-compiled inside `/opt/sglang-v100-prebuilt/` in the Docker image — zero `nvcc`/`ninja` compilation occurs at startup.
2. `inkling2.sh` mounts `$HOME/.cache/huggingface` into `/root/.cache/huggingface`. On the first launch (when `>= 25 GB` of disk space is free), the loader automatically serializes the post-processed per-rank GPU slabs into `~/.cache/huggingface/v100w-packs/Inkling2*.v100w` (`~5.0 GiB/rank` target + `~0.23 GiB/rank` MTP on TP4).
3. Every subsequent `start`, `restart`, or `recreate` streams the `.v100w` rank slabs directly into GPU HBM via multi-threaded pinned-ring `pread` + async H2D in **~2.4 seconds** (`>2.1 GiB/s/rank`), reaching `/health = 200` (including target + draft CUDA graph capture) in **~80 seconds**. Set `SGLANG_SM70_FAST_PACK=0` to disable `.v100w` caching on constrained disks.

---

## Foreground Host Launch

From an installed `sglang-v100` checkout on `main`:

```bash
# 4x V100 32 GB NVLink (DSPARK default)
bash scripts/serve_inkling2_mini_v100.sh --profile nvlink-4x32

# 2x V100 32 GB NVLink (target-only)
bash scripts/serve_inkling2_mini_v100.sh --profile nvlink-2x32 --no-spec

# 2x V100 16 GB PCIe
bash scripts/serve_inkling2_mini_v100.sh --profile pcie-2x16
```

---

## SM70 Architecture & Kernel Optimizations

`Inkling-2-Mini` combines a 24-physical-layer / 48-visit looped transformer
(`6` prelude + `3 × 12` core passes + `6` coda), Block-Attention Residuals
(`AttnRes`), 4-tap depthwise `ShortConvolution` on hidden/K/V streams,
learned `d_rel=16 -> 1024` relative-position biases + `GateSink` sigmoid output
gating, and 128-expert top-8 `NVFP4` MoE with `gate_softcap=4.0` / `up_softcap=25.0`.

Key Volta SM70 kernels (`python/sglang/jit_kernel/csrc/sm70_inkling2_ops.cu` and
`python/sglang/jit_kernel/sm70_inkling2_ops.py`):
- **Volta `hmma.884` Flash-Attention + Relative-Bias + Fused `GateSink` (`rel_extend_attn`):** `BM=32, BN=32, D=128` Tensor Core prefill kernel supporting both FP16 and FP8 E5M2 paged KV caches (`153×` faster than unfused attention on 8K sequences, within 1 FP16 ULP of FP32 reference).
- **GQA-Shared Native Split-KV Decode + Fused `GateSink` (`rel_split_kv_attn`):** Two-stage CUDA decode & `TARGET_VERIFY` kernel sharing K/V loads across all 3 query heads per KV group (`24Q / 8KV`).
- **Grouped-4 Warp-Streaming & `hmma.884` NVFP4 MoE (`moe_forward`):** Static `__constant__` E4M3 scale LUT, grouped-4 (`kDecodeGroupM=4`) weight-reuse warp streaming for `M <= 32` decode/verify batches, and `hmma.884` Tensor Core grouped GEMM for `M > 32` prefill batches with fused softcaps.
- **CUDA-Graph-Safe 48-Visit `ShortConvolution` State Pool (`sconv4_forward_kernel`):** Tracks persistent 3-token history, 8-wide speculative `TARGET_VERIFY` windows (`commit_verify`), and a 32-slot Radix-cache boundary checkpoint ring.
- **Folded DSPARK-7 Proposal Graph:** Fuses `forward_embed`, 3-layer hybrid SWA/full bidirectional draft attention, `mix_rmsnorm` context KV injection, `rnn_step_sm70` Markov-RNN gates, folded `hidden_out @ lm_head` projection, and 8-byte TP top-1 argmax gather inside a single draft CUDA graph.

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
