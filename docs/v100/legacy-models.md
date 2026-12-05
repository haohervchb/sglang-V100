# Archived V100 Model Benchmarks and Serving Guides

[Back to main README](../../README.md)

This page archives earlier V100 benchmark rows (including superseded `Qwen3.8-Flash-Next-NVFP4` Docker v2/v4 milestones, `Qwen3.6`, `Laguna-S-2.1`, and `Qwen3.5-122B`) and links to the serving guides for older model generations. For the latest V100 models, optimized launch commands, and full project acknowledgements, see the [main README](../../README.md).

## Archived V100 benchmark results

Unless a row says otherwise, LLM results use TP4 on 4× NVIDIA V100 32 GB NVLink, one cold request, and 256 greedy output tokens. Prefill is input length divided by client time to first token; decode excludes that first-token time.

| Model checkpoint | Measured configuration | 1K prefill | 1K decode | 25K prefill | 25K decode | Results |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `Qwen/Qwen4-35B-A3B` | DFlash2-8, BF16→FP16, Docker/host v5.7 | 11,807 tok/s (8K; 19.4K peak) | **268.8 tok/s** (Math wall; 215.9 Code steady) | **12,867 tok/s** (12,885 @ 64K) | — | **18.31 GB/GPU; 492K FP16 GPU KV; C1 Math: 268.8 (`AL=5.53`); Code C4: 420.6; C8: 695.4; C16: 956.8 steady; MTP-3/4: 214.0 Math / 1,018.8 C16 steady.** [Qwen4-35B-A3B V100 guide](models/qwen4-35b-a3b.md) |
| `Qwen/Qwen4-35B-A3B` | Target only, BF16→FP16, Docker/host v5.7 | **11,807 tok/s** (8K; 19.4K peak) | **139.6 tok/s** steady | **12,867 tok/s** (12,885 @ 64K) | — | **17.56 GB/GPU; 842K FP16 GPU KV; C4: 283.4 (388.4 steady); C8: 488.0 (609.2 steady); C16: 649.1 (860.7 steady).** [Qwen4-35B-A3B V100 guide](models/qwen4-35b-a3b.md) |
| `Qwen/Qwen3.8-27B-FP8` | Target only, E5M2 KV | 2,992 tok/s | 60.9 tok/s | 3,714 tok/s | 56.3 tok/s | **4K prefill/decode: 4,224/63.2; 70K decode: 59.1; 200K decode: 49.6 tok/s** with the SM70 CUDA split-KV decode partial and fused QPN8 gate/up path; [audited FP8 sweep](../../benchmark/qwen38_27b_fp8_target_e5m2_v100_20260822/README.md) |
| `Qwen/Qwen3.8-27B-FP8` | DFlash2-8, E5M2 KV | 1,803 tok/s | 136.6 tok/s | 2,701 tok/s | 102.3 tok/s | 118.1 tok/s warm short decode; **cold 150K: 134; cold 200K: 112 tok/s**; 79.2 tok/s at 70K (warm); [docker 1K/25K runs](../../benchmark/qwen38_27b_fp8_dflash2_e5m2_v100_20260821/README.md)‡ |
| `Qwen/Qwen3.8-27B` | DFlash2-8, FP16 KV | 2,094 tok/s | 86.7 tok/s | 2,992 tok/s | 68.6 tok/s | [docker 1K/25K runs](../../benchmark/qwen38_27b_fp16_dflash2_v100_20260821/README.md) |
| `Qwen/Qwen3.8-27B` | DSpark-7, FP16 KV | 2,020 tok/s | 73.6 tok/s | 3,001 tok/s | 74.5 tok/s | [docker 1K/25K runs](../../benchmark/qwen38_27b_fp16_dspark_v100_20260821/README.md) |
| `MiniMaxAI/MiniMax-H3` | TP4 W4A16, 960×544, 15 s clip, 10 steps | — | — | — | — | ~500 s/video; [MiniMax-H3 guide](models/minimax-h3.md) |
| `RadixArk/Qwen3.8-Flash-Next-NVFP4` | Target only, E5M2 KV, Docker v4; 2K output | 2,704 tok/s | 74.265 tok/s | 4,872 tok/s | 73.548 tok/s | Fresh host decode matched within 0.03%; [Docker/host validation](../../benchmark/qwen38_nvfp4_v100_docker_v4_20260908/README.md) |
| `RadixArk/Qwen3.8-Flash-Next-NVFP4` | MTP-3/4, E5M2 KV, Docker v4; prose/code, 1K output | 3,269 tok/s | 117.55 tok/s | 4,693 tok/s | 119.84 tok/s | 1K–70K mean decode within 2.9% of fresh host; individual requests 114–126 tok/s; [Docker/host validation](../../benchmark/qwen38_nvfp4_v100_docker_v4_20260908/README.md) |
| `RadixArk/Qwen3.8-Flash-Next-NVFP4` | Target only, E5M2 KV, optimized host source | 2,444 tok/s | 73.46 tok/s | 4,865 tok/s | 71.96 tok/s | **25K→8K: 71.83 decode tok/s; slowest 256-token window: 71.71.** [Source benchmark and limits](../../benchmark/qwen38_nvfp4_v100_70tps_20260907/README.md); source changes are included in Docker v4 |
| `RadixArk/Qwen3.8-Flash-Next-NVFP4` | Target only, E5M2 KV, Docker v2 | 2,299 tok/s¶ | 60.2 tok/s¶ | — | — | **1K→25K: 60.09 output tok/s; 8K→1K at c4: 137.26 aggregate output tok/s.** [Fixed-image benchmark](../../benchmark/qwen38_flash_next_qsa_prefill_fix_v100_20260830/README.md); [current Docker command](../../README.md#serve-qwen38-flash-next-nvfp4-from-docker) |
| `RadixArk/Qwen3.8-Flash-Next-NVFP4` | Built-in MTP-3/4, E5M2 KV, Docker v2 | 2,055 tok/s¶ | 88.2 tok/s¶ | — | — | **1K→25K: 88.07 output tok/s; 8K→1K at c4: 149.25 aggregate output tok/s.** Acceptance length: 3.493 and 3.089. [Fixed-image benchmark](../../benchmark/qwen38_flash_next_qsa_prefill_fix_v100_20260830/README.md); [current Docker command](../../README.md#serve-qwen38-flash-next-nvfp4-from-docker) |
| `Qwen/Qwen3.6-27B-FP8` | DFlash-16, FP16 KV | 2,774 tok/s | 154.0 tok/s | 3,128 tok/s | 126.2 tok/s | [13-point TP2/TP4 sweep](../../benchmark/qwen36_27b_fp8_tp_scaling_20260802/README.md) |
| `poolside/Laguna-S-2.1-INT4` | Marlin, DFlash-8 | 3,334 tok/s† | 77.3 tok/s | 4,327 tok/s† | 67.0 tok/s | [Context sweep](../../benchmark/dflash_v100_20260716/README.md) and [Laguna tuning](https://github.com/haohervchb/sglang-V100/commit/491bb6095a) |
| `Qwen/Qwen3.6-35B-A3B` | FP16, DFlash-16 | 4,240 tok/s | 150.1 tok/s | 12,258 tok/s | 136.4 tok/s | [35B optimization results](https://github.com/haohervchb/sglang-V100/commit/7b8615f26e) |
| `Qwen/Qwen3.6-27B` | FP16, DFlash-16 | 3,261 tok/s | 101.2 tok/s | 3,631 tok/s | 86.6 tok/s | [Audited context sweep](../../benchmark/dflash_v100_20260716/README.md) |
| `QuantTrio/Qwen3.6-35B-A3B-AWQ` | AWQ target/DFlash | — | — | — | — | Supported; comparable run not retained |
| `Qwen/Qwen3.5-122B-A10B-GPTQ-Int4` | GPTQ-Marlin, DFlash-16 | 3,426 tok/s | 109.2 tok/s | 4,718 tok/s | 81.9 tok/s | [Audited context sweep](../../benchmark/dflash_v100_20260716/README.md) |
| `QuantTrio/Qwen3.5-122B-A10B-AWQ` | AWQ-Marlin target only | — | — | — | — | Supported; comparable run not retained |

‡Qwen3.8-27B DFlash2 1K/25K figures are Docker single-request measurements; 150K and 200K figures are clean cold-cache host runs, while 70K is from the earlier warm bring-up. †Laguna prefill comes from the retained DFlash sweep; its later Marlin selector changed low-token-count decode and left effective prefill unchanged within normal cold-run variation. The Laguna decode columns are the later tuned block-8 results. ¶The Flash Next Docker v2 rows use the 2026-08-30 fixed-image validation, whose long request had 1,000 input and 25,000 output tokens rather than the standard 256-token output. Its 1K prefill and decode columns are derived from TTFT and mean TPOT, and the c4 figures are aggregate output throughput for four exact 8,192-input/1,024-output requests.

## Legacy model serving guides

Each guide retains the model's target-only, speculative decoding, and Docker launch commands where available:

| Model checkpoint | Serving guide |
| --- | --- |
| `Qwen/Qwen3.8-27B` / `Qwen3.8-27B-FP8` | [Target-only, DFlash2, DSpark and Docker](models/qwen38-27b.md) |
| `MiniMaxAI/MiniMax-H3` | [TP4 W4A16 video generation guide](models/minimax-h3.md) |
| `Qwen/Qwen3.6-27B-FP8` | [Target-only, DFlash and Docker](models/qwen36-27b-fp8.md) |
| `poolside/Laguna-S-2.1-INT4` | [Target-only and DFlash](models/laguna-s-2-1-int4.md) |
| `Qwen/Qwen3.6-35B-A3B` | [FP16 target-only and DFlash](models/qwen36-35b-a3b.md) |
| `Qwen/Qwen3.6-27B` | [FP16 target-only, DFlash and MTP](models/qwen36-27b.md) |
| `QuantTrio/Qwen3.6-35B-A3B-AWQ` | [AWQ target-only and DFlash](models/qwen36-35b-a3b-awq.md) |
| `Qwen/Qwen3.5-122B-A10B-GPTQ-Int4` | [GPTQ target-only, DFlash and MTP](models/qwen35-122b-a10b-gptq-int4.md) |
| `QuantTrio/Qwen3.5-122B-A10B-AWQ` | [AWQ target-only](models/qwen35-122b-a10b-awq.md) |
