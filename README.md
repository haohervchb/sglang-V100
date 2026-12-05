# SGLang for 4x NVIDIA V100 32 GB NVLink

SGLang serving commands and measured performance for SM70 V100 GPUs.

[Performance](#current-v100-performance) · [Install](#install-on-the-host) ·
[Docker](#docker) · [Latest models](#latest-model-serving-guides) ·
[Community reports](#community-field-reports) · [Archived models](docs/v100/legacy-models.md) ·
[Attribution](#references-and-attribution)

**Docker image:** [geesegeesegeese/sglang-v100](https://hub.docker.com/r/geesegeesegeese/sglang-v100/tags) (`:latest` / `:v100-qwen38-flash-next-v5.7`)

### Quick Start — Pull the Docker Image and Play (No Repo Needed)

Everything is pre-compiled inside the container (all 12 SM70 CUDA/C++ kernels, auto-detects `4×32`, `2×32`, or `4×16` V100s on NVLink or PCIe, auto-sizes Host RAM HiCache, and auto-downloads weights from HuggingFace):

```bash
docker pull geesegeesegeese/sglang-v100:latest
docker run --rm --entrypoint cat geesegeesegeese/sglang-v100:latest /usr/local/bin/qwen4_35b.sh > qwen4_35b.sh
bash qwen4_35b.sh --port 8082
```

Then point any OpenAI-compatible client (or `curl`) at `http://127.0.0.1:8082/v1` — with **Qwen4-35B-A3B-FP8**, **DFlash2-4**, **FP8 E5M2 KV**, **1M context + HiCache**, **multimodal vision**, **reasoning**, and **tool calling** ready out of the box. (See [Docker](#docker) below for Inkling-2-Mini and Qwen3.8 Flash Next launchers.)

## Community field reports

Real-world deployments contributed by V100 users:

- **8× V100 32 GB, 2×TP4 Qwen3.8 Flash Next:** long-context OpenCode,
  multimodal validation, dual-replica smoke testing, and reboot recovery —
  [read the full field report](benchmark/qwen38_nvfp4_v100_opencode_field_report_20260927/README.md).

## Current V100 performance

Active models are grouped newest to oldest below. Unless a row says otherwise,
LLM results use 4× V100 32 GB NVLink (TP4), one cold request, and 256 greedy
output tokens; prefill is input length divided by client time to first token,
and decode excludes first-token time. MiniMax-H3 reports wall-clock video
generation time. Earlier model benchmarks (`Qwen3.6`, `Laguna-S-2.1`,
`Qwen3.5-122B`) and superseded `Qwen3.8-Flash-Next` Docker v2/v4 milestones are
archived in [docs/v100/legacy-models.md](docs/v100/legacy-models.md).

| Model checkpoint | Measured configuration | 1K prefill | 1K decode | 25K prefill | 25K decode | Results |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `Qwen/Qwen4-35B-A3B-FP8` | DFlash2-4, FP8 E5M2 KV, Docker/host v5.7 (**default**) | **15,037 tok/s** 8K chunks (`13.6K` E2E @ 52.5K; `209.9K` HiCache hit) | **198.5–307.8 tok/s** (Prose/Code/Math; **184–308** non-greedy `T=1,k=20,p=.95`) | **13,557–13,813 tok/s** E2E (52.5K–103K; `14.5K–15.0K` chunks) | **220.8 tok/s** @ 52.5K (`191.3` NG; **`195.8`** @ 103K) | **10.48 GB/GPU; 1.92M GPU KV (FP8 E5M2; 752K on 2×32, 137K/109K on strict 15.75 GiB 4×16) + smart RAM/cgroup-aware 2.87M RAM KV (`KV + MAMBA + QSA_INDEXER + Draft KV`, 1M ctx, `write_back`); 12 prebuilt SM70 CUDA/C++ kernels (Volta `hmma.884` Branch-HC, fused `nv2_hc_sig_mul_mean_push_ag` & `hc_combine_norm`, distributed sparse non-greedy speculative sampler, WMMA GDN/DFlash2/QSA, FP8 MoE v4b, QSA HMMA G12 `int4`); C4: 586–616 stream (708 peak); C8: 1,028–1,030 stream (1,152 peak); C16: 1,564–1,671 stream (1,633 steady); 4×16 HiCache: 289.9 Math / 186.9 Prose NG; PCIe 4×32: 216.7 Math / 163.9 8K; `DFLASH_BLOCK_SIZE=8` optional for pure math.** [Qwen4-35B-A3B V100 guide](docs/v100/models/qwen4-35b-a3b.md); [Docker command](#serve-qwen4-35b-a3b-from-docker) |
| `Qwen/Qwen4-35B-A3B-FP8` | Target only, FP16 KV, Docker/host v5.7 | **15,037 tok/s** 8K chunks (`13.4K` E2E @ 52.5K) | **154.7 tok/s** greedy (**149.7** non-greedy) | **13,437–14,406 tok/s** E2E (`14.0K` @ 153K) | **144.9 tok/s** @ 52.5K (`137.6` @ 75K; `129.1` @ 153K) | **9.57 GB/GPU; 1.67M GPU KV + 1.95M RAM KV; 100% pure FP16 weights; C4: 438.8 wall (502.5 stream / 515 steady); C8: 659–691 wall (770–790 stream / 800 steady); C16: 1,059.0 (1,131.7 steady / 1,165.5 peak); 2×32 TP2: 98.0 / 327.4 / 519.1 steady.** [Qwen4-35B-A3B V100 guide](docs/v100/models/qwen4-35b-a3b.md) |
| `Qwen/Qwen4-35B-A3B` | DFlash2-8, BF16→FP16, Docker/host v5.7 | 11,807 tok/s (8K; 19.4K peak) | **268.8 tok/s** (Math wall; 215.9 Code steady) | **12,867 tok/s** (12,885 @ 64K) | — | **18.31 GB/GPU; 492K GPU KV; C1 Math: 268.8 (`AL=5.53`); Code C4: 420.6; C8: 695.4; C16: 956.8 steady; MTP-3/4: 214.0 Math / 1,018.8 C16 steady.** [Qwen4-35B-A3B V100 guide](docs/v100/models/qwen4-35b-a3b.md) |
| `Qwen/Qwen4-35B-A3B` | Target only, BF16→FP16, Docker/host v5.7 | **11,807 tok/s** (8K; 19.4K peak) | **139.6 tok/s** steady | **12,867 tok/s** (12,885 @ 64K) | — | **17.56 GB/GPU; 842K GPU KV; C4: 283.4 (388.4 steady); C8: 488.0 (609.2 steady); C16: 649.1 (860.7 steady).** [Qwen4-35B-A3B V100 guide](docs/v100/models/qwen4-35b-a3b.md) |
| `thinkingmachines/Inkling-2-Mini` | DSPARK-7, FP16 KV, Docker/host | 6,495 tok/s (10,482 @ 8K; 12,715 steady) | **233.6 tok/s** (Math) | 10,420 tok/s | — | **C1 Math: 233.6 tok/s (`acc=4.20`); C8: 472.3; C16: 768.0 dec; 4×16 (13.5 GB): 230.4 / 756.9; 2×32 & 2×16 NVLink: 188.8–194.4 / 504.1; PCIe 2×32 & 2×16: 160.6–161.7 / 384.2; 1×32: 157.2 / 325.9 dec.** [7-profile V100 guide](docs/v100/models/inkling-2-mini.md); [Docker command](#serve-inkling-2-mini-from-docker) |
| `thinkingmachines/Inkling-2-Mini` | Target only, FP16 KV, Docker/host | **6,842 tok/s** (**10,651 @ 8K**; 12,820 steady) | **130.1 tok/s** (139.6 steady) | **10,591 tok/s** | — | **C4: 385.7 (428.7 steady); C8: 592.2 (639.8 steady); C16: 1,015.7 (1,133.2 steady) dec; 4×16 (11.9 GB): 1,001.8 (1,120.7); 2×32 & 2×16 NVLink: 745.2–765.4 (861.9); PCIe 2×32 & 2×16: 582.9 (640.9–659.5); 1×32: 567.3 (623.9) dec.** [7-profile V100 guide](docs/v100/models/inkling-2-mini.md) |
| `RadixArk/Qwen3.8-Flash-Next-NVFP4` | MTP-3/4, FP16 KV, Docker/host v5.6; 1K output | 7,503 tok/s (8K) | 149.2 tok/s | 8,092 tok/s | — | **C4: 403/449 dec; C8: 636/701 dec; C16: 875/938 dec (peak 1,065); 160K TTFT: 20.21s (7,918 tok/s); ~92s `.v100w` warm boot.** [v5.6 guide](docs/v100/models/qwen38-flash-next-nvfp4.md); [Docker command](#serve-qwen38-flash-next-nvfp4-from-docker) |
| `RadixArk/Qwen3.8-Flash-Next-NVFP4` | Target only, FP16 KV, Docker/host v5.6; 1K output | 7,503 tok/s (8K) | 96.1 tok/s | 8,092 tok/s | — | **C4: 269/278 dec; C8: 475/499 dec; C16: 744/770 dec; C64: 1,302/1,452 dec; ~82s `.v100w` warm boot.** [v5.6 guide](docs/v100/models/qwen38-flash-next-nvfp4.md) |
| `Qwen/Qwen3.8-27B-FP8` | Target only, E5M2 KV | 2,992 tok/s | 60.9 tok/s | 3,714 tok/s | 56.3 tok/s | **4K prefill/decode: 4,224/63.2; 70K decode: 59.1; 200K decode: 49.6 tok/s** with the SM70 CUDA split-KV decode partial and fused QPN8 gate/up path; [audited FP8 sweep](benchmark/qwen38_27b_fp8_target_e5m2_v100_20260822/README.md) |
| `Qwen/Qwen3.8-27B-FP8` | DFlash2-8, E5M2 KV | 1,803 tok/s | 136.6 tok/s | 2,701 tok/s | 102.3 tok/s | 118.1 tok/s warm short decode; **cold 150K: 134; cold 200K: 112 tok/s**; 79.2 tok/s at 70K (warm); [docker 1K/25K runs](benchmark/qwen38_27b_fp8_dflash2_e5m2_v100_20260821/README.md)‡ |
| `Qwen/Qwen3.8-27B` | DFlash2-8, FP16 KV | 2,094 tok/s | 86.7 tok/s | 2,992 tok/s | 68.6 tok/s | [docker 1K/25K runs](benchmark/qwen38_27b_fp16_dflash2_v100_20260821/README.md) |
| `Qwen/Qwen3.8-27B` | DSpark-7, FP16 KV | 2,020 tok/s | 73.6 tok/s | 3,001 tok/s | 74.5 tok/s | [docker 1K/25K runs](benchmark/qwen38_27b_fp16_dspark_v100_20260821/README.md) |
| `MiniMaxAI/MiniMax-H3` | TP4 W4A16, 960×544, 15 s clip, 10 steps | — | — | — | — | ~500 s/video |

‡The DFlash2 1K/25K figures are Docker single-request measurements; the 150K and
200K figures are clean cold-cache host runs (freshly restarted server, zero
cached prompt tokens), while the 70K figure is from the earlier warm bring-up.

## Install on the host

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

For a reproducible deployment, pin the tested `v5.7` release (includes Qwen4-35B-A3B FP8/BF16 + DFlash2, Inkling-2-Mini, and Qwen3.8 Flash Next with all 12 SM70 C++/CUDA extensions pre-compiled):

```bash
docker pull geesegeesegeese/sglang-v100:v100-qwen38-flash-next-v5.7
```

Build the current checkout:

```bash
cd "$HOME/sglang-V100"
DOCKER_BUILDKIT=1 docker build --network=host \
  -f docker/v100.Dockerfile \
  -t sglang-v100:latest .
```

No repository checkout is needed — extract the launcher straight from the image and run:
- **Qwen4-35B-A3B (recommended):** [Serve Qwen4-35B-A3B from Docker](#serve-qwen4-35b-a3b-from-docker)
- **Inkling-2-Mini:** [Serve Inkling-2-Mini from Docker](#serve-inkling-2-mini-from-docker)
- **Qwen3.8 Flash Next:** [Serve Qwen3.8 Flash Next from Docker](#serve-qwen38-flash-next-nvfp4-from-docker)

Docker creates named JIT/cache volumes and downloads missing HuggingFace checkpoints automatically.

## Latest model serving guides

The most recently implemented models on `main` are Qwen4-35B-A3B (FP8 & BF16),
Inkling-2-Mini, Qwen3.8 Flash Next, Qwen3.8-27B and MiniMax-H3. Their current
launch examples are below. Run one server at a time on the GPUs and activate
`sglang-v100` for host commands.

### Qwen4-35B-A3B (FP8 & BF16, Auto-Detect NVLink/PCIe, 1M HiCache, DFlash2-4, Multimodal)

`Qwen/Qwen4-35B-A3B-FP8` (**default**, `10.48–10.84 GB/GPU` on TP4) and
`Qwen/Qwen4-35B-A3B` (BF16→FP16) ship in `v5.7` with native SM70 Block-128×128
FP8 MoE v2, native CUDA GDN `T=4/8` verify (6× faster than Triton), standalone
Volta `hmma.884` grouped Page4 QSA, Volta WMMA DFlash2 sliding-window & grouped
QSA indexer verify (`12.6–13.9 ms/step` flat `0.5K–187K`), `.v100w` instant warm startup (`3.97 s`
target + `0.73 s` draft), and **zero-config hardware auto-detection** across
`4×32`, `4×16`, and `2×32` on both **SXM2 NVLink** (full 300 GB/s NV2 P2P +
Branch-HC + custom all-reduce) and **PCIe** (automatic PCIe-safe NCCL
fallback). By default, **FP8 E5M2 KV cache (`1.92M` GPU KV on `4×32`, `752K` on `2×32`,
`137K`/`109K` inside strict `15.75 GiB` `4×16`) + 1M native context (`1,048,576`) +
smart RAM/cgroup/memlock-aware HiCache pinned Host RAM offload (`KV + MAMBA +
QSAIndexerPoolHost + DFlash2`, up to `+2.95M` host KV), DFlash2 block-4
(`RadixArk/Qwen4-35B-A3B-Dflash2`, `DFLASH_BLOCK_SIZE=8` optional for pure math), `--reasoning-parser qwen4`,
`--tool-call-parser qwen4`, multimodal vision (`fa2_v100`), `.v100w` instant
loading, and automatic HuggingFace Hub weight downloads are all ON**.

#### Serve Qwen4-35B-A3B from Docker

**No repository checkout is needed.** Extract `qwen4_35b.sh` from the image and pass your port:

```bash
export QWEN4_IMAGE=geesegeesegeese/sglang-v100:v100-qwen38-flash-next-v5.7
docker pull "$QWEN4_IMAGE"
docker run --rm --entrypoint cat "$QWEN4_IMAGE" /usr/local/bin/qwen4_35b.sh > qwen4_35b.sh
bash qwen4_35b.sh --port 8082
```

Auto-detects `4×32`, `4×16`, or `2×32` and NVLink vs PCIe automatically, downloads missing checkpoints into `$HF_HOME/hub`, and caches `.v100w` rank packs for ~4 s restarts. Common overrides:

```bash
# Custom port (positional or --port / -p):
bash qwen4_35b.sh 8085

# Full BF16->FP16 checkpoint, block-8 pure-math DFlash2, or FP8 target-only (1.62M GPU KV):
bash qwen4_35b.sh recreate --port 8082 --variant bf16
DFLASH_BLOCK_SIZE=8 bash qwen4_35b.sh recreate --port 8082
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
release tag is `v100-qwen38-flash-next-v5.6`; replace `latest` above with that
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

### Qwen3.8-27B

These commands use `Qwen/Qwen3.8-27B-FP8`, TP4 and E5M2 target KV. Keep
`--max-total-tokens` equal to the 262,144-token context for this one-request
configuration so that KV allocation leaves enough activation headroom.

#### Target-only

```bash
FLASHINFER_DISABLE_VERSION_CHECK=1 \
NCCL_P2P_LEVEL=NVL \
SGLANG_CUSTOM_ALLREDUCE_ALGO=1stage \
SGLANG_MAMBA_CONV_DTYPE=float16 \
SGLANG_MAMBA_SSM_DTYPE=float16 \
SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 \
sglang serve \
  --trust-remote-code \
  --model-path Qwen/Qwen3.8-27B-FP8 \
  --dtype float16 \
  --kv-cache-dtype fp8_e5m2 \
  --attention-backend tilelang_fa_v100 \
  --linear-attn-prefill-backend tilelang \
  --linear-attn-decode-backend triton \
  --tensor-parallel-size 4 \
  --host 0.0.0.0 \
  --port 8082 \
  --mem-fraction-static 0.75 \
  --context-length 262144 \
  --max-total-tokens 262144 \
  --max-running-requests 1 \
  --chunked-prefill-size 8192 \
  --mamba-full-memory-ratio 0.1 \
  --mamba-scheduler-strategy extra_buffer \
  --cuda-graph-max-bs 1 \
  --cuda-graph-bs 1 \
  --enable-nccl-nvls \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder
```

#### DFlash2

The checkpoint uses block size 8 and a 2,048-token draft window. The target
cache remains E5M2; the smaller draft cache uses FP16.

```bash
FLASHINFER_DISABLE_VERSION_CHECK=1 \
NCCL_P2P_LEVEL=NVL \
SGLANG_CUSTOM_ALLREDUCE_ALGO=1stage \
SGLANG_MAMBA_CONV_DTYPE=float16 \
SGLANG_MAMBA_SSM_DTYPE=float16 \
SGLANG_ENABLE_SPEC_V2=1 \
SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 \
sglang serve \
  --trust-remote-code \
  --model-path Qwen/Qwen3.8-27B-FP8 \
  --dtype float16 \
  --kv-cache-dtype fp8_e5m2 \
  --attention-backend tilelang_fa_v100 \
  --linear-attn-prefill-backend tilelang \
  --linear-attn-decode-backend triton \
  --tensor-parallel-size 4 \
  --host 0.0.0.0 \
  --port 8082 \
  --mem-fraction-static 0.75 \
  --context-length 262144 \
  --max-total-tokens 262144 \
  --max-running-requests 1 \
  --chunked-prefill-size 8192 \
  --mamba-full-memory-ratio 0.1 \
  --mamba-scheduler-strategy extra_buffer \
  --cuda-graph-max-bs 1 \
  --cuda-graph-bs 1 \
  --enable-nccl-nvls \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path z-lab/Qwen3.8-27B-DFlash2 \
  --speculative-dflash-block-size 8 \
  --speculative-draft-model-quantization unquant \
  --speculative-draft-window-size 2048 \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder
```

For DSpark, use the same speculative command with
`--speculative-algorithm DSPARK`, draft model
`RadixArk/Qwen3.8-27B-DSpark`, and `--speculative-dspark-block-size 7`.
Remove the two DFlash-specific arguments (`--speculative-dflash-block-size`
and `--speculative-draft-window-size`).

The [full Qwen3.8-27B guide](docs/v100/models/qwen38-27b.md) includes the
complete DSpark and Docker commands, KV choices, performance comparisons and
native-kernel tuning notes. FP16-checkpoint results remain in the performance
table and linked reports.

### MiniMax-H3 video and audio

#### Serve H3 on the host

Use the W4A16 configuration for text-to-video-and-audio or first/last-frame
generation:

```bash
conda activate sglang-v100

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
NCCL_P2P_LEVEL=NVL \
sglang serve \
  --model-path MiniMaxAI/MiniMax-H3 \
  --model-variant fl2va \
  --num-gpus 4 \
  --tp-size 4 \
  --sp-degree 1 \
  --ulysses-degree 1 \
  --ring-degree 1 \
  --performance-mode speed \
  --quantization v100_w4a16_awq \
  --attention-backend tilelang_fa_v100 \
  --dit-cpu-offload false \
  --text-encoder-cpu-offload \
  --vae-cpu-offload \
  --enable-torch-compile false \
  --warmup false \
  --server-warmup false \
  --host 0.0.0.0 \
  --port 30010
```

#### Serve H3 from Docker

```bash
mkdir -p "$HOME/.cache/huggingface"

docker run --rm --gpus all --network host --ipc host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -v sglang-v100-jit:/root/sglang-v100-jit \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  geesegeesegeese/sglang-v100:latest \
  --model-path MiniMaxAI/MiniMax-H3 \
  --model-variant fl2va \
  --num-gpus 4 \
  --tp-size 4 \
  --sp-degree 1 \
  --ulysses-degree 1 \
  --ring-degree 1 \
  --performance-mode speed \
  --quantization v100_w4a16_awq \
  --attention-backend tilelang_fa_v100 \
  --dit-cpu-offload false \
  --text-encoder-cpu-offload \
  --vae-cpu-offload \
  --enable-torch-compile false \
  --warmup false \
  --server-warmup false \
  --host 0.0.0.0 \
  --port 30010
```

#### Generate a text-to-video-and-audio clip

This produces 960x544 output:

```bash
video_id=$(
  curl -sS -X POST http://127.0.0.1:30010/v1/videos \
    -H 'Content-Type: application/json' \
    -d '{
      "model": "MiniMaxAI/MiniMax-H3",
      "prompt": "A tiger walks slowly through morning fog while birds and leaves are heard around it.",
      "task": "t2va",
      "conditions": [],
      "target": {
        "short_edge": 544,
        "aspect_ratio": "16:9",
        "duration_seconds": 5.0
      },
      "num_inference_steps": 50,
      "flow_shift": 12.0,
      "audio_flow_shift": 3.0,
      "seed": 1101
    }' | jq -r '.id'
)

while true; do
  status=$(curl -sS "http://127.0.0.1:30010/v1/videos/$video_id" | jq -r '.status')
  [ "$status" = completed ] && break
  [ "$status" = failed ] && exit 1
  sleep 2
done

curl -sS -L "http://127.0.0.1:30010/v1/videos/$video_id/content" \
  -o minimax-h3-t2va.mp4
```

For W8A16 with DiT offload, first/last-frame requests and reference-media
generation, see the [full MiniMax-H3 guide](docs/v100/models/minimax-h3.md).

## Archived models

Historical V100 benchmark tables and serving guides for `Qwen3.6-27B`,
`Qwen3.6-35B-A3B`, `Laguna-S-2.1-INT4`, `Qwen3.5-122B-A10B`, and earlier
`Qwen3.8-Flash-Next` Docker releases are maintained in
[docs/v100/legacy-models.md](docs/v100/legacy-models.md).

## OpenAI-compatible chat request

This example targets the Flash Next host launcher above. Use the model name
and port configured for your server; its Docker example uses port 8082.

```bash
curl -sS http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen",
    "messages": [{"role": "user", "content": "Write a short hello-world program."}],
    "temperature": 0,
    "max_tokens": 256
  }' | jq
```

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
