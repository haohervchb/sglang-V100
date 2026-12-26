# SGLang for 4x NVIDIA V100 32 GB NVLink

SGLang serving commands and measured performance for SM70 V100 GPUs.

[Performance](#current-v100-performance) · [Build from source](docs/v100/build-from-source.md) ·
[Docker](#docker) · [Latest models](#latest-model-serving-guides) ·
[Community reports](#community-field-reports) · [Archived models](docs/v100/legacy-models.md) ·
[Attribution](#references-and-attribution) · [License](#license)

**License:** [`MITNC-1.0`](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`) for all V100 / SM70 kernels, scripts, docs, benchmarks, and modifications in this fork (upstream SGLang remains [Apache-2.0](LICENSE-APACHE)).

**Docker image:** [geesegeesegeese/sglang-v100](https://hub.docker.com/r/geesegeesegeese/sglang-v100/tags) (`:latest` / `:v7`)

### Quick Start

#### 1. NemoChonk-Nano-95B-A7B — Pull Docker `:v7` and Play (No Repo Needed, ~24 s Boot)

Pre-compiled standalone zero-Python C++20/CUDA SM70 engine (`100% STACK:0 LOCAL:0`) + prebuilt SGLang SM70 kernels are baked inside `:v7`. Auto-downloads weights from HuggingFace into `$HF_HOME/hub` and boots all 4× V100s in **`~24 s`**:

```bash
docker pull geesegeesegeese/sglang-v100:v7
docker run --rm --entrypoint cat geesegeesegeese/sglang-v100:v7 /usr/local/bin/nemochonk.sh > nemochonk.sh
bash nemochonk.sh --port 8082
```

Pass `--backend sglang` to run SGLang's Python runtime instead (all NemoChonk SM70 kernels & `mistral-common==2.0.0rc1` pre-installed), or build natively on bare metal without Docker (`git clone ... && bash scripts/nemochonk_cpp.sh --port 8082`).

#### 2. Qwen4-35B-A3B-FP8 — Pull Docker `:v7` and Play (No Repo Needed)

Everything is pre-compiled inside the container (all 15 SM70 CUDA/C++ extensions + standalone NemoChonk C++ engine, auto-detects `4×32`, `2×32`, or `4×16` V100s on NVLink or PCIe, auto-enables Active QSA Host-KV on `4×16` or HiCache on `4×32`/`2×32`, and auto-downloads weights from HuggingFace):

```bash
docker pull geesegeesegeese/sglang-v100:v7
docker run --rm --entrypoint cat geesegeesegeese/sglang-v100:v7 /usr/local/bin/qwen4_35b.sh > qwen4_35b.sh
bash qwen4_35b.sh --port 8082
```

Follow startup progress with `bash qwen4_35b.sh logs` (first boot downloads ~59 GB of weights and compiles one-time JIT caches in ~10–12 min; subsequent starts take ~1.3 min). Once ready, point any OpenAI-compatible client (or `curl`) at `http://127.0.0.1:8082/v1` — with **Qwen4-35B-A3B-FP8**, **built-in MTP-3/4** (zero external draft repo; `--spec dflash2` optional), **FP8 E5M2 KV (`2.52M` GPU KV)**, **1M context + HiCache**, **multimodal vision**, **reasoning**, and **tool calling** ready out of the box. (See [Docker](#docker) below for Inkling-2-Mini and Qwen3.8 Flash Next launchers.)

## Current V100 performance

Showing the **5 latest models** on 4× V100 32 GB NVLink (TP4), grouped newest to
oldest. Older models (`Qwen3.8-27B`, `MiniMax-H3`, `Qwen3.6`, `Laguna-S-2.1`,
`Qwen3.5-122B`), BF16 Qwen4 rows, and earlier Flash-Next v2/v4 milestones are
archived in **[docs/v100/legacy-models.md](docs/v100/legacy-models.md)**.

| Model checkpoint | Mode (`v7`) | Prefill | C1 Decode | Long-Ctx / Concurrency Highlights | Guide & Docker |
| --- | --- | ---: | ---: | --- | --- |
| **`meta-models/Muse-Glimmer-1.5-30B`** | **W8A16 + Tiered DFlash-2 W8** (`scripts/muse_glimmer.sh`, NV2 P2P) | **5.2K tok/s** 6K (**6.3K** chunk peak, **4.6K** @ 53K, **4.0K** @ 110K NIAH) | **171–687 tok/s** greedy (Prose 171 / JSON 439 / Code 472 / Copy 687) · **157–424 tok/s** `t=1.0` · **143–180 tok/s** @ 1K–48K (`t=0` & `t=1.0`) | **1.07M pure-HBM2 FP16 KV** (`>1M` ctx), 4-tier DFlash-2 (`16/8/4/3`): **C4 667 / C8 1,093 / C16 1,661** greedy (**1,635–1,703** `t=1.0`) / **C32 2,060 / C64 2,890 tok/s** (`2,919` peak) + Vision/Reasoning/ATEM Tools | [Guide](docs/v100/models/muse-glimmer-1.5-30b.md) · [Launcher](#muse-glimmer-15-30b-w8a16--exact-fp16-dflash-2-1m-hbm2-kv) |
| `meta-models/Muse-Glimmer-1.5-30B` | W8A16 Target only (`--spec none`) | **4.4K tok/s** 19K (**3.7K** @ 75K NIAH) | **89.9 tok/s** (`11.1 ms` step) | **2.04M pure-HBM2 FP16 KV**; **C4 331 / C8 629 / C16 1,136 / C32 1,737 / C64 2,189 tok/s** | [Guide](docs/v100/models/muse-glimmer-1.5-30b.md) |
| `meta-models/Muse-Glimmer-1.5-30B` | Exact FP16 (`--mode fp16 --spec none`) | **4.4K tok/s** | **54.5 tok/s** | **1.40M+ pure-HBM2 FP16 KV**; **C4 209 / C8 339 / C16 578 / C32 1,052 / C64 1,837 tok/s** | [Guide](docs/v100/models/muse-glimmer-1.5-30b.md) |
| **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** | **Standalone C++20/CUDA** (`engines/nemochonk_v100`, Adaptive MTP-3/16, DCP4+INT8 KV) | **12.7K tok/s** 16.7K (**12.3K** @ 54K, **11.4K** @ 158K, **8.3K** @ 1M NIAH) | **316.6 tok/s** greedy · **241.2 tok/s** sampled (**301 tok/s** @ 158K in 1M graph) | **2.09M GPU KV + 100 GiB RAM KV Swap (2.30M verified)** + 90 GiB Prefix Cache + Pixtral Vision; **C12 1,322–1,455 / C16 1,613–1,712 / C32 2,162–2,264 / C64 3,125–3,186 tok/s** (`64.0/64`, `19.9 ms` ITL) | [Guide](docs/v100/models/nemochonk-nano-95b.md) · [C++ Engine](#nemochonk-nano-95b-a7b-standalone-c20cuda-sglang-1m-ram-kv-c64) |
| `mistralai/NemoChonk-Nano-95B-A7B-Preview` | SGLang-V100 Python/Docker (`scripts/nemochonk_95b.sh`) | **12K–14K tok/s** (`6K–237K` SP4 prefill) | Built-in MTP-3 | Native SGLang integration with 1M Host-KV offload, MXFP4 MoE + W8A16 Dense + NV2 SP4 | [Guide](docs/v100/models/nemochonk-nano-95b.md) |
| **`Qwen/Qwen4-35B-A3B-FP8`** | **MTP-3/4, FP8 E5M2 KV** *(default)* | **21.7K tok/s** 8K peak (**`19.6K` E2E @ 446K NIAH**) | **247–349 tok/s** greedy · **227–322 tok/s** sampled (`9.4–9.9 ms` step; **2.83s / 3.13s** 26K 5-turn agent) | **2.52M GPU KV (+32%)** (+3.78M HiCache, 1M ctx, zero external draft repo); **C4 624 / C8 1,005 / C16 1,538–1,546 tok/s** greedy (**C8 944–964 / C16 1,399–1,465 tok/s** sampled); **`4×16` 1M Active Host-KV** · **`2×32`** + Vision | [Guide](docs/v100/models/qwen4-35b-a3b.md) · [Docker](#serve-qwen4-35b-a3b-from-docker) |
| `Qwen/Qwen4-35B-A3B-FP8` | DFlash2-4 (`--spec dflash2`), FP8 E5M2 KV | **21.7K tok/s** 8K peak (**`19.6K` E2E @ 446K NIAH**) | **250–318 tok/s** greedy · **228–310 tok/s** sampled (`8.18 ms` step) | **1.91M GPU KV** (+2.87M HiCache); **C4 577 / C8 913 / C16 1,348 tok/s** greedy (**C8 798 / C16 1,254 tok/s** sampled) on identical B2B suite | [Guide](docs/v100/models/qwen4-35b-a3b.md) |
| `Qwen/Qwen4-35B-A3B-FP8` | Target only (`--spec none`) | **15.0K tok/s** (`14.0K` @ 153K) | **155 tok/s** *(150 non-greedy)* | `9.57 GB/GPU`; **145 tok/s** @ 52.5K; **C4 503 / C8 790 / C16 1,132 tok/s** | [Guide](docs/v100/models/qwen4-35b-a3b.md) |
| **`thinkingmachines/Inkling-2-Mini`** | **DSPARK-7**, FP16 KV | 10.5K tok/s (8K/25K) | **233.6 tok/s** (Math) | **C8 472 / C16 768 tok/s**; 7 V100 profiles (`4×32` down to `1×32` & `2×16`) | [Guide](docs/v100/models/inkling-2-mini.md) · [Docker](#serve-inkling-2-mini-from-docker) |
| `thinkingmachines/Inkling-2-Mini` | Target only, FP16 KV | **10.7K tok/s** (8K/25K) | **130–140 tok/s** | **C4 429 / C8 640 / C16 1,133 tok/s** steady; `4×16`: 1,121 tok/s | [Guide](docs/v100/models/inkling-2-mini.md) |
| **`RadixArk/Qwen3.8-Flash-Next-NVFP4`** | **MTP-3/4**, FP16 KV | 7.5K–8.1K tok/s | **149.2 tok/s** | **C4 449 / C8 701 / C16 938 tok/s** (1,065 peak); 160K TTFT `20.2s` | [Guide](docs/v100/models/qwen38-flash-next-nvfp4.md) · [Docker](#serve-qwen38-flash-next-nvfp4-from-docker) |
| `RadixArk/Qwen3.8-Flash-Next-NVFP4` | Target only, FP16 KV | 7.5K–8.1K tok/s | **96.1 tok/s** | **C4 278 / C8 499 / C16 770 / C64 1,452 tok/s** | [Guide](docs/v100/models/qwen38-flash-next-nvfp4.md) |

*Older models & full historical sweeps (`Qwen3.8-27B`, `MiniMax-H3`, `Qwen4` BF16, `Qwen3.6`, `Laguna-S-2.1`, `Qwen3.5-122B`): see [Archived V100 models & benchmarks](docs/v100/legacy-models.md).*

## Install on the host

For the complete step-by-step native Linux & Docker build instructions (including CUDA 12.8, Rust gRPC, Grouped-QSA, Vision `flash_attn_v100`, and pre-compiling all 13 SM70 C++/CUDA extensions), see the **[Build from source guide](docs/v100/build-from-source.md)**.

Quick host install on Ubuntu:

```bash
if [[ -d "$HOME/sglang-V100/.git" ]]; then
  git -C "$HOME/sglang-V100" pull --ff-only
else
  git clone https://github.com/haohervchb/sglang-V100.git "$HOME/sglang-V100"
fi

bash "$HOME/sglang-V100/scripts/install_v100.sh"
conda activate sglang-v100
```

Validate an existing installation:

```bash
conda activate sglang-v100
bash "$HOME/sglang-V100/scripts/smoke_v100.sh"
```

## Docker

Open the [Docker Hub repository and tag list](https://hub.docker.com/r/geesegeesegeese/sglang-v100/tags),
or pull the current image directly:

```bash
docker pull geesegeesegeese/sglang-v100:latest
```

For a reproducible deployment, pin the tested `v7` release (includes NemoChonk-Nano-95B pre-compiled C++20/CUDA engine + SGLang kernels, Qwen4-35B-A3B FP8/BF16 + DFlash2, Inkling-2-Mini, and Qwen3.8 Flash Next with all 15 SM70 C++/CUDA extensions pre-compiled):

```bash
docker pull geesegeesegeese/sglang-v100:v7
```

Build the Docker image from source (see [Build from source](docs/v100/build-from-source.md#option-b-build-the-docker-image-from-source) for both the clean `v100.Dockerfile` base build and the full `v6` serving image):

```bash
cd "$HOME/sglang-V100"
DOCKER_BUILDKIT=1 docker build --network=host \
  -f docker/v100.Dockerfile \
  -t sglang-v100:latest .
```

No repository checkout is needed — extract the launcher straight from the image and run:
- **NemoChonk-Nano-95B-A7B (recommended for 95B / C=64):** [Serve NemoChonk-Nano-95B from Docker (`:v7`)](#nemochonk-nano-95b-a7b-standalone-c20cuda-sglang-1m-ram-kv-c64)
- **Qwen4-35B-A3B (recommended):** [Serve Qwen4-35B-A3B from Docker](#serve-qwen4-35b-a3b-from-docker)
- **Inkling-2-Mini:** [Serve Inkling-2-Mini from Docker](#serve-inkling-2-mini-from-docker)
- **Qwen3.8 Flash Next:** [Serve Qwen3.8 Flash Next from Docker](#serve-qwen38-flash-next-nvfp4-from-docker)

Docker creates named JIT/cache volumes and downloads missing HuggingFace checkpoints automatically.

## Latest model serving guides

The 5 latest models on `main` are **Muse-Glimmer-1.5-30B (W8A16 + DFlash-2 & Exact FP16)**,
**NemoChonk-Nano-95B-A7B (Standalone C++20/CUDA & SGLang)**,
**Qwen4-35B-A3B (FP8 & BF16)**, **Inkling-2-Mini**, and **Qwen3.8 Flash Next NVFP4**. Their current
launch examples are below. Run one server at a time on the GPUs and activate
`sglang-v100` for host commands.

### Muse-Glimmer-1.5-30B (W8A16 & Exact FP16, DFlash-2, 1M HBM2 KV)

`meta-models/Muse-Glimmer-1.5-30B` (`30B` dense 3:1 iRoPE hybrid: `39` SWA-2048 + `13` Full-Attention = `52` layers, `1M` native context, Vision encoder, `<|thought|>` reasoning, ATEM tool calling) + official DFlash-2 drafter `meta-models/Muse-Glimmer-1.5-30B-assistant` (`5`-layer all-SWA) ship with `120/120` zero-spill SM70 kernels (`STACK:0 LOCAL:0`): transposed `[K, N]` W8A16 dequant + cached Volta `(OP_N, OP_N)` `s884gemm` prefill (`101+ TFLOPs`), native `hmma.884` GQA-8 direct-paged prefill attention (`BM=128×BN=96`, fused `sigmoid(gate)`), row-streamed W8A16 `muse_w8a16_rows_sm70` (`M=9..192`) with single-wave `Units=3` 3-way peer-rotated DirectPush NV2 epilogue, Volta `hmma.884` Shared-KV Flash-Verify, 4-tier DFlash-2 CUDA graphs (`SGLANG_DFLASH_TIERED=1`, `SGLANG_DFLASH_MAX_BS=16`), and `.v100w` instant warm startup:

- **Unified Tiered Server (`C=1..64`, default):** Automatically scales DFlash-2 block width across concurrency (`C=1..2: block=16`, `C=3..4: block=8`, `C=5..8: block=4`, `C=9..16 greedy: block=3`) while routing `C=9..16` stochastic (`temp>0`) and `C=17..64` directly to 1-token `DECODE` CUDA graphs (**C=1 `207–687 tok/s`** greedy, `16.3 ms/step`; **C=4 `534 tok/s`** (`788–1,164` peak); **C=8 `969 tok/s`** (`1,132` peak); **C=16 `1,408–2,009 tok/s`** greedy (`2,039` peak) / **`1,175 tok/s`** `temp=0.7`; **C=32 `2,042 tok/s`** (`2,082` peak); **C=64 `2,877 tok/s`** (`2,926` peak, `45.2 tok/s/user`)), with **`5.1K tok/s`** 6K prefill (**`6.2K` chunk peak**, **`4.4K` @ 70K**, **`4.0K` @ 110K**, 6/6 NIAH PASS), **`1.07M` pure-HBM2 FP16 KV**, and **`4.28 GB` free VRAM headroom**.
- **Target-Only Max-KV (`--spec none`):** **`2.04M` pure-HBM2 FP16 KV**, **C=1 `89.9` / C=8 `629` / C=16 `1,136` / C=32 `1,737` / C=64 `2,189 tok/s`** (or Exact FP16 `--mode fp16 --spec none`: `C=1 54.5 / C=8 338.6 / C=64 1,836.5 tok/s`).

```bash
bash scripts/muse_glimmer.sh --port 8082                            # Unified W8A16 + Adaptive DFlash-2 (default, C=1..64)
bash scripts/muse_glimmer.sh recreate --port 8082 --spec none       # W8A16 target-only (2.04M KV)
bash scripts/muse_glimmer.sh recreate --port 8082 --mode fp16 --spec none  # Exact FP16 weights
```

See the [full Muse-Glimmer-1.5-30B V100 guide](docs/v100/models/muse-glimmer-1.5-30b.md) for complete benchmarks, SM70 kernel details, and tuning flags.

### NemoChonk-Nano-95B-A7B (Standalone C++20/CUDA + SGLang, 1M RAM-KV, C=64)

`mistralai/NemoChonk-Nano-95B-A7B-Preview` (`95B-A7B` hybrid GDP-SSM + DeepSeek Sparse Attention + 512-expert MXFP4 MoE + Pixtral-30L Vision + built-in MTP-3) ships with both a **zero-Python standalone C++20/CUDA engine** (`engines/nemochonk_v100/`, 100% `STACK:0 LOCAL:0` SM70 kernels) and full SGLang-V100 Python/Docker support (`scripts/nemochonk_95b.sh`):

- **Standalone C++20/CUDA throughput (`4× V100-SXM2-32GB`):** **C=1 `241–317 tok/s`**, **C=16 `1,613–1,712 tok/s`** (adaptive MTP-16), **C=32 `2,162–2,264 tok/s`**, **C=64 `3,125–3,186 tok/s`** (`64.0/64` eff. concurrency, `19.9–20.1 ms` ITL, `842 ms` TTFT P50), **`12.7K tok/s`** cold 16.7K prefill, **`301 tok/s`** decode at 158K context inside full `{2K, 16K, 131K, 1M}` CUDA Graphs, and **`998K` 1M NIAH + `2.30M` concurrent Host-RAM KV swap** verified with 0 leaks.
- **Pull Docker `:v7` and play (no repo needed, ~24 s boot):**

```bash
docker pull geesegeesegeese/sglang-v100:v7
docker run --rm --entrypoint cat geesegeesegeese/sglang-v100:v7 /usr/local/bin/nemochonk.sh > nemochonk.sh
bash nemochonk.sh --port 8082                   # standalone C++20/CUDA (default, fastest)
bash nemochonk.sh recreate --backend sglang     # or SGLang Python runtime (all kernels prebuilt)
```

- **Bare-metal build & launch from repo (no Docker):**

```bash
bash scripts/nemochonk_cpp.sh --port 8082
```

See the [full NemoChonk-Nano-95B V100 guide](docs/v100/models/nemochonk-nano-95b.md) and [`engines/nemochonk_v100/README.md`](engines/nemochonk_v100/README.md) for complete benchmarks, SM70 kernel architecture, and tuning flags.

### Qwen4-35B-A3B (FP8 & BF16, Auto-Detect NVLink/PCIe, 1M HiCache, MTP-3/4 & DFlash2-4, Multimodal)

`Qwen/Qwen4-35B-A3B-FP8` (**default**, `9.82 GB/GPU` on TP4 with built-in MTP-3/4; `10.48 GB/GPU` with `--spec dflash2`) and
`Qwen/Qwen4-35B-A3B` (BF16→FP16) ship in **`v6`** with **100% lossless Volta SM70
silicon-wall prefill (`21.7K tok/s` peak 8K chunks, `19.6K tok/s` E2E at 446K NIAH)
and fused decode (`8.18 / 8.29 ms` BS=1 @ 1K, `9.21 / 9.27 ms` @ 446K, `10.80 ms` BS=4,
`12.57 ms` BS=8, `15.91 / 16.77 ms` BS=16)** powered by native Volta `hmma.884` GDN prefill
& row-major `causal_conv1d_fwd`, direct compressed-512 Full-D E5M2 QSA grouped prefill &
11-bit Split-K `fast_topk`, FP8 MoE `v4c`/`v5b`/`w13_k16` + fused `topk8+sort_v4`,
M-split zero-fence NV2 Branch-HC `down+up`, fused GDN `conv1d+verify+RMSNormGated` (`BS=5..16`),
fused DFlash2 `conv+Laguna RMSNorm` & `output_scale`, zero-sync small prefill (`121 ms` @ 500 tok,
`158 ms` @ 1K tok), `.v100w` instant warm startup (`3.97 s` target + `0.73 s` draft), and
**zero-config hardware auto-detection** across `4×32`, `4×16`, and `2×32` on both
**SXM2 NVLink** (300 GB/s NV2 P2P) and **PCIe** (NCCL fallback). By default, **FP8 E5M2 KV
(`2.52M` GPU KV on `4×32` with MTP-3/4 / `1.91M` with `--spec dflash2`, `752K+` on `2×32`, and auto-ON `1.06M` Active QSA Host-KV with
8-way `160 MiB` GPU tee-cache inside `15.21 GiB` peak VRAM on `4×16`) + 1M native context +
smart RAM/cgroup/memlock-aware HiCache, built-in lossless MTP-3/4 (zero external draft repo; `--spec dflash2` optional), `qwen4` reasoning/tool parsers, multimodal
vision (`fa2_v100`), `.v100w` fast-pack, and automatic HuggingFace Hub downloads are all ON**.

#### Serve Qwen4-35B-A3B from Docker

**No repository checkout is needed.** Extract `qwen4_35b.sh` from the image and pass your port:

```bash
export QWEN4_IMAGE=geesegeesegeese/sglang-v100:v7
docker pull "$QWEN4_IMAGE"
docker run --rm --entrypoint cat "$QWEN4_IMAGE" /usr/local/bin/qwen4_35b.sh > qwen4_35b.sh
bash qwen4_35b.sh --port 8082
```

Auto-detects `4×32`, `4×16`, or `2×32` and NVLink vs PCIe automatically, downloads missing checkpoints into `$HF_HOME/hub`, and caches `.v100w` rank packs for ~4 s restarts. Common overrides:

```bash
# Custom port (positional or --port / -p):
bash qwen4_35b.sh 8085

# Optional external DFlash2-4/8 drafter, BF16->FP16 checkpoint, or FP8 target-only:
bash qwen4_35b.sh recreate --port 8082 --spec dflash2
DFLASH_BLOCK_SIZE=8 bash qwen4_35b.sh recreate --port 8082 --spec dflash2
bash qwen4_35b.sh recreate --port 8082 --variant bf16
bash qwen4_35b.sh recreate --port 8082 --spec none

# Force a specific topology profile or bind-mount local checkpoints:
bash qwen4_35b.sh recreate --port 8082 --profile pcie-2x32
MODELS_DIR=/srv/models HF_HUB_OFFLINE=1 bash qwen4_35b.sh recreate --port 8082
```

#### Foreground host launch

```bash
bash scripts/serve_qwen4_35b_a3b_v100.sh --port 8082
```

See the [full Qwen4-35B-A3B V100 guide](docs/v100/models/qwen4-35b-a3b.md) for
complete FP8/BF16 `8K/25.6K/64K` prefill, `C1–C16` decode, `4×16`/`2×32`/PCIe
1M HiCache Host RAM offload (`40.4K–52.4K tok/s` reload, `write_back`), `.v100w` instant startup,
reasoning/tool-calling, and multimodal vision examples.

### Inkling-2-Mini (4×32, 2×32, 1×32, 4×16, 2×16 NVLink & PCIe)

`thinkingmachines/Inkling-2-Mini` (`26B-A5.4B` looped NVFP4 MoE with vision,
tool calling, `.v100w` instant warm startup, and bundled `mtp.safetensors`
DSPARK-7 speculative decoding) includes tuned profiles for all 7 common V100
hardware setups: `nvlink-4x32` (default), `nvlink-2x32`, `1x32`, `nvlink-4x16`,
`nvlink-2x16`, `pcie-2x32`, and `pcie-2x16`.

#### Serve Inkling-2-Mini from Docker

**No repository checkout is needed.** Extract `inkling2.sh` from the image and launch:

```bash
export INKLING2_IMAGE=geesegeesegeese/sglang-v100:latest
docker pull "$INKLING2_IMAGE"
docker run --rm --entrypoint cat "$INKLING2_IMAGE" /usr/local/bin/inkling2.sh > inkling2.sh
bash inkling2.sh
```

Switch hardware topology or speculative mode with `INKLING2_PROFILE` and `INKLING2_SPEC`:

```bash
# 2x V100 16 GB PCIe (<16 GB/GPU, FP8 E5M2 KV):
INKLING2_PROFILE=pcie-2x16 bash inkling2.sh recreate

# Single V100 32 GB (target-only):
INKLING2_PROFILE=1x32 INKLING2_SPEC=none bash inkling2.sh recreate
```

#### Foreground host launch

```bash
bash scripts/serve_inkling2_mini_v100.sh --profile nvlink-4x32
```

See the [full Inkling-2-Mini 7-profile V100 guide](docs/v100/models/inkling-2-mini.md)
for complete `1K/8K/25.6K` prefill + `C1–C16` decode benchmark tables, VRAM caps,
multimodal vision, and tool-calling examples.

### Qwen3.8 Flash Next NVFP4

The current image (`v5.6`) contains the validated MTP-3/4 throughput profile for
four V100 32 GB GPUs with NVLink: FP16 KV, up to 16 concurrent request slots,
8K macro-chunk prefill with fused 3-peer NV2 MoE ReduceScatter, Branch-Sharded
FP16 HyperConnection, pre-compiled SM70 CUDA/C++ kernels, `.v100w` instant warm
startup (`~92s` after initial pack creation), and 262K context. Model and kernel
parameters live in the shell scripts, and concurrent requests share the KV pool.
Startup and restarts are manual.

#### Serve Qwen3.8 Flash Next NVFP4 from Docker

**No repository checkout is needed.** On a Linux host with Docker and the
NVIDIA Container Toolkit, copy the launcher out of the image and run it:

```bash
export QWEN38_IMAGE=geesegeesegeese/sglang-v100:latest
docker pull "$QWEN38_IMAGE"
docker run --rm --entrypoint cat "$QWEN38_IMAGE" /usr/local/bin/qwen38.sh > qwen38.sh
bash qwen38.sh
```

This starts port **8082**, model name **qwen**, and keeps downloaded model
weights, `.v100w` pre-packed rank files (`~/.cache/huggingface/v100w-packs`),
and runtime Triton/TileLang caches in persistent host volumes. The current
release tag is `v6`; replace `latest` above with that
tag to pin it. No Conda, host CUDA compiler or systemd setup is required: all
native SM70 C++/CUDA extensions are pre-compiled inside the image, and on first
startup (when sufficient disk space is available under `HF_HOME`) the server
automatically builds persistent `.v100w` rank packs so every subsequent `start`,
`restart` or `recreate` reaches `/health = 200` in **~92 seconds**.

```bash
bash qwen38.sh logs
bash qwen38.sh status
bash qwen38.sh stop
```

The API is `http://127.0.0.1:8082/v1` (listening on `0.0.0.0:8082` by default;
set `HOST=127.0.0.1` for localhost-only). Check readiness with
`curl --fail http://127.0.0.1:8082/health`. Set `PORT=8083`,
`HF_HOME=/srv/huggingface`, or `SGLANG_SM70_FAST_PACK=0` before the launcher to
change the port, model-cache location, or disable `.v100w` pack caching. One
serving instance uses the four GPUs. Nothing is enabled at boot.

#### Foreground host launch

For an already prepared V100 host environment on `main`:

```bash
git checkout main && git pull --ff-only
bash scripts/serve_qwen38.sh
```

The script finds the prepared serving Python. Logs stay in the terminal;
Ctrl-C stops the server. Set `SGLANG_PYTHON` for a custom serving environment.

See the [model setup guide](docs/v100/models/qwen38-flash-next-nvfp4.md)
for caches, `.v100w` instant startup, high-concurrency profiles, and updates,
and the [v5.2 validation baseline](benchmark/qwen38_v52_20261111/README.md)
for full-context, image, tool and concurrency check scripts. The earlier
[v4 deployment](benchmark/qwen38_nvfp4_v100_full_context_mtp_concurrency_20260925/README.md)
and [8× V100 community report](benchmark/qwen38_nvfp4_v100_opencode_field_report_20260927/README.md)
retain their original configurations and measurements.

## Archived models

Serving guides and historical V100 benchmarks for older models are archived with full launch commands:

- **MiniMax-H3 (video & audio generation):** [MiniMax-H3 V100 guide](docs/v100/models/minimax-h3.md)
- **Qwen3.8-27B (FP8 & BF16, DFlash2 / DSpark):** [Qwen3.8-27B V100 guide](docs/v100/models/qwen38-27b.md)
- **All archived models & historical sweeps (`Qwen3.6-27B`, `Qwen3.6-35B-A3B`, `Laguna-S-2.1-INT4`, `Qwen3.5-122B-A10B`, earlier Flash-Next v2/v4):** [docs/v100/legacy-models.md](docs/v100/legacy-models.md)

## OpenAI-compatible chat request

This example matches the Docker Quick Start above (`Qwen/Qwen4-35B-A3B-FP8` on
port `8082`). Replace the port and model name if you launched a different model
or host launcher.

```bash
curl -sS http://127.0.0.1:8082/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen4-35B-A3B-FP8",
    "messages": [{"role": "user", "content": "Write a short hello-world program."}],
    "temperature": 0,
    "max_tokens": 256
  }'
```

## Community field reports

Real-world deployments contributed by V100 users:

- **8× V100 32 GB, 2×TP4 Qwen3.8 Flash Next:** long-context OpenCode,
  multimodal validation, dual-replica smoke testing, and reboot recovery —
  [read the full field report](benchmark/qwen38_nvfp4_v100_opencode_field_report_20260927/README.md).

## References and attribution

<!-- Keep the full references and attribution in this main README. -->

The following upstream projects were used as code dependencies, algorithmic
references, performance references, or model assets for the V100 work in this
repository. The relationship column states which kind of use applies.

| Work in this repository | Upstream project | Relationship | License / revision |
| --- | --- | --- | --- |
| SGLang serving runtime and model integration | [sgl-project/sglang](https://github.com/sgl-project/sglang) | Framework this V100 fork is based on. | Apache-2.0 |
| TileLang attention, FP8-KV bridge, GDN, and fused normalization kernels | [tile-ai/tilelang](https://github.com/tile-ai/tilelang) | Kernel language, compiler, and runtime; host and Docker currently install `tilelang==0.1.8`. | MIT / `0.1.8` |
| SM70 long-context attention and FP8 optimization campaign | [1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM/tree/6ada86ed64af6d1a7b3cb0f34df237fd86f06d48) | Performance and design reference for D=256 paged attention, dense-KV gathering, K-axis splitting, FP8 E5M2 KV conversion, and long-context decode. | Apache-2.0 / `6ada86e` |
| Chunked GDN / gated-delta-rule algorithm | [QwenLM/FlashQLA](https://github.com/QwenLM/FlashQLA/tree/v0.1.2) | Algorithm and API reference for chunk-64 KKT solving, gating, recurrent-state propagation, and variable-length GDN prefill. | MIT / `v0.1.2` |
| GDN utility and correctness-reference operators | [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention) | Source of the adapted FLA utilities already carried under `python/sglang/srt/layers/attention/fla`; also used as the numerical reference for the SM70 GDN path. | MIT |
| TurboMind GEMM and MoE kernel lineage | [InternLM/lmdeploy](https://github.com/InternLM/lmdeploy) | Original TurboMind project and kernel architecture. | Apache-2.0 |
| SM70 TurboMind FP8, AWQ, and FP16-MoE build source | [1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM/tree/6ada86ed64af6d1a7b3cb0f34df237fd86f06d48/csrc/sm70_turbomind) | Pinned sparse source snapshot used to build the current SGLang TurboMind adapter; its embedded TurboMind sources derive from LMDeploy. | Apache-2.0 / `6ada86e` |
| SM70 Marlin GPTQ/AWQ dense and MoE kernels | [zhinianqin/marlin_v100](https://github.com/zhinianqin/marlin_v100/tree/6d72a49939701d26b15b617a4cd2423174adb2d1) | Native extension built by `scripts/setup_v100_marlin.sh`, with the compatibility and Qwen tuning patches in this repository. | Apache-2.0 / `6d72a49` |
| QPN8 SM70 W8A16 decode kernel | [dnv2003/v100-skinny](https://github.com/dnv2003/v100-skinny) | Kernel architecture adapted for Qwen3.8 block-wise scales; this repository adds its own word-parallel FP8 decoder and paired gate/up SiLU epilogue. | MIT |
| FlashInfer sampling and remaining SM70-compatible runtime operations | [haohervchb/flashinfer](https://github.com/haohervchb/flashinfer/tree/c3c40a7b90b792fc59f90f8f55c9e2de9c1b6833), derived from [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) | Pinned source dependency with this repository's reduced SM70 compatibility patch. | Apache-2.0 / `c3c40a7` |
| Tensor-core templates used by TurboMind and Marlin builds | [NVIDIA/CUTLASS](https://github.com/NVIDIA/cutlass) | Header/template build dependency. TurboMind uses `da5e086`; Marlin uses CUTLASS `v4.2.1`. | BSD-3-Clause |
| Qwen3.8 DFlash2 speculative decoding | [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) | Draft checkpoint, published block configuration, and model contract used by the DFlash2 integration and benchmarks. | Apache-2.0 / model revision `ac04198` |
| Qwen3.8 DSpark speculative decoding | [RadixArk/Qwen3.8-27B-DSpark](https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark) | Draft checkpoint and model configuration used by the DSpark serving path and benchmarks. | See model card |
| Inkling-2-Mini looped MoE + bundled MTP drafter | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Model checkpoint, vision tower, NVFP4 quantization metadata, and bundled `mtp.safetensors` DSPARK-7 draft checkpoint served on SM70. | Apache-2.0 |
| Qwen4-35B-A3B hybrid MoE + DFlash2-8 drafter | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | FP8 and BF16 target checkpoints, vision tower, `qwen4` reasoning/tool format, and block-8 DFlash2 draft checkpoint served on SM70. | Apache-2.0 |
| Muse-Glimmer-1.5-30B + DFlash-2 assistant drafter | [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), [meta-models/Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) | Dense 52-layer hybrid SWA/Full-Attention multimodal checkpoint, reasoning/ATEM tool format, and 5-layer block-16 DFlash-2 draft checkpoint served on SM70. | See model card |

## License

All original V100 / SM70 kernels, runtime optimizations, serving scripts, benchmarks, documentation, and modifications in this repository are licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`). See [`LICENSE`](LICENSE) for the standalone license file.

Unmodified upstream [sgl-project/sglang](https://github.com/sgl-project/sglang) code retains its original [Apache License 2.0](LICENSE-APACHE), and third-party dependencies listed in [References and attribution](#references-and-attribution) remain under their respective licenses.

```text
MIT + NO CLAUDE License (MITNC-1.0)
SPDX-License-Identifier: LicenseRef-MITNC-1.0

Copyright (c) 2026 haohervchb

Permission is hereby granted, free of charge, to any person or entity —
EXCEPT any Excluded Party defined below — obtaining a copy of this
software, source code, research, prose, documentation, benchmarks,
datasets, weights, configurations, and associated files (the "Work"),
to deal in the Work without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Work, and to permit persons to whom the Work
is furnished to do so, subject to the following conditions:

1. NOTICE AND FLOW-DOWN.
   The above copyright notice, this permission notice, and Section 2
   (NO CLAUDE EXCLUSION) shall be included in all copies or substantial
   portions of the Work. Any redistribution, sublicense, or derivative
   work (including trained weights, datasets, or benchmarks derived from
   the Work) must remain subject to Section 2. Any purported license or
   sublicense to an Excluded Party is void.

2. NO CLAUDE EXCLUSION AND RESERVATION OF RIGHTS.
   This Section 2 is a limitation on the scope of the license grant and
   an express reservation of all rights against Excluded Parties,
   including an express machine-readable and contractual opt-out from
   text and data mining (including under Article 4(3) of EU Directive
   2019/790 and equivalent laws worldwide). No license, permission, or
   right of any kind under copyright, patent, or otherwise is granted
   to any Excluded Party.

   (a) "Excluded Party" means:
       (i)   Anthropic, PBC, its successors and assigns, and any entity
             that controls, is controlled by, or is under common control
             with Anthropic, PBC ("Affiliate", where "control" means
             ownership of more than 50% of voting interests or the direct
             power to direct management or policies);
       (ii)  any officer, director, employee, contractor, or agent when
             acting for, on behalf of, or at the direction of Anthropic,
             PBC or its Affiliates; and
       (iii) any crawler, scraper, training pipeline, evaluation harness,
             model, product, service, or automated system owned, operated,
             or controlled by Anthropic, PBC or its Affiliates (including
             without limitation Claude, Claude Code, ClaudeBot,
             Claude-Web, Claude-User, Claude-SearchBot, anthropic-ai, and
             any successor or internal research model) to the extent
             operating for the benefit of Anthropic, PBC or its Affiliates.

   (b) Excluded Uses. All rights are reserved against any Excluded Party
       with respect to accessing, copying, crawling, scraping, indexing,
       ingesting, training on, pretraining on, post-training on,
       fine-tuning on, reinforcing on, distilling from, evaluating on,
       benchmarking on, generating synthetic data from, modifying,
       distributing, or otherwise using the Work — in whole or in part,
       whether source code, research, prose, documentation, benchmarks,
       datasets, weights, prompts, configurations, or any other material
       — for any purpose whatsoever, including model training, algorithmic
       or compute-multiplier research, safety or alignment evaluation,
       commercial products, or internal research.

   (c) No Pass-Through; Independent Users. No licensee may sublicense,
       transfer, sell, or knowingly provide the Work (or any derivative
       work, dataset, or weights derived from it) to an Excluded Party.
       Merely hosting or publishing the Work on a public repository or
       website does not breach this section. Nothing in Section 2
       restricts independent third-party licensees from using the Work
       with their own chosen tools or services for their own non-Anthropic
       purposes; however, such use grants no license or right of any kind
       to Anthropic, PBC or its Affiliates to retain, train on, evaluate
       on, distill from, or otherwise use the Work.

   (d) Termination and Severability. Any violation of Section 2
       automatically terminates the breaching party's rights under this
       license without affecting the rights of compliant downstream
       recipients. A non-Excluded licensee who cures an unintentional
       breach within 30 days of written notice has its rights reinstated.
       If any part of Section 2 is held unenforceable, no license or right
       is granted to any Excluded Party to the maximum extent permitted by
       law, and all remaining provisions remain in full effect.

3. DISCLAIMER.
   THE WORK IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
   OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
   MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
   IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
   CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
   TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE WORK
   OR THE USE OR OTHER DEALINGS IN THE WORK.
```
