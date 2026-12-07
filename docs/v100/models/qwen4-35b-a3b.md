# Serving `Qwen/Qwen4-35B-A3B-FP8` and `Qwen/Qwen4-35B-A3B` on Tesla V100 (SM70)

[Back to the main README](../../../README.md) · [Docker launcher](../../../scripts/qwen4_35b.sh) · [Host launcher](../../../scripts/serve_qwen4_35b_a3b_v100.sh)

`Qwen/Qwen4-35B-A3B-FP8` (Block-128×128 FP8, **recommended default**) and
`Qwen/Qwen4-35B-A3B` (BF16→FP16) run natively on Volta SM70 Tesla V100 GPUs —
both **SXM2 NVLink** and **PCIe** — with zero-config repo-free Docker startup:

- **Auto-detects hardware (`QWEN4_PROFILE=auto` default):** inspects
  `nvidia-smi` and `nvidia-smi topo -m` to pick `4×32`, `4×16`, or `2×32` AND
  NVLink vs PCIe automatically. Uses full **300 GB/s NV2 P2P + Branch-HC +
  fused MoE ReduceScatter + custom all-reduce** when NVLink is present, and
  automatically switches to **PCIe-safe NCCL collectives** (disabling NV2 P2P
  and custom all-reduce) on PCIe rigs so PCIe cards never hang or break.
- **FP8 E5M2 KV cache (`--kv-cache-dtype fp8_e5m2`) DEFAULT ON across ALL profiles:**
  native SM70 E5M2 kernels (`sm70_fp8_e5m2_cache_write`, `sm70_dflash_sliding_verify`,
  `sm70_grouped_qsa_hmma` Page4 prefill, and grouped split-KV decode) nearly **double**
  hot GPU KV capacity on every rig — **`1,915,456` tokens** on `4×32`, **`752,224` tokens**
  on `2×32`, and **`137,456` / `108,672` tokens** inside strict `15.75 GiB` `4×16`
  (NVLink / PCIe) — with zero decode speed regression (`293–299 tok/s` C1 Math wall,
  `338 tok/s` steady) and exact long-context needle & multimodal accuracy.
- **1M native context (`1,048,576`) + Smart RAM/cgroup-aware HiCache Host RAM offload DEFAULT ON:**
  `HiMambaRadixCache` (`KV + MAMBA + QSA_INDEXER + DFlash2 draft KV`, `write_back` — zero
  decode DMA stalls) auto-sizes via `--hicache-ratio` from `/proc/meminfo`, Docker/K8s
  cgroup v1/v2 memory limits (`--memory`), and `ulimit -l` (`RLIMIT_MEMLOCK`), scaling
  Target KV, Mamba, QSA compressed indexer (`QSAIndexerPoolHost`), and DFlash2 draft KV
  proportionally (`1.1M–2.95M` Host KV tokens on 96–256 GB rigs, and cleanly running
  GPU-only FP8 E5M2 KV on tight 64 GB rigs without OOM-kill).
- **`.v100w` instant warm startup DEFAULT ON:** streams pre-sharded FP8 target
  weights in **`3.97–4.08 s` (`3.41–3.50 GiB/s`)** and DFlash2 draft weights in
  **`0.73–0.76 s`**.
- **DFlash2-4 + Reasoning + Tool Calling + Multimodal Vision DEFAULT ON:**
  `RadixArk/Qwen4-35B-A3B-Dflash2` (`DFLASH_BLOCK_SIZE=4` default; set
  `DFLASH_BLOCK_SIZE=8` for pure greedy math), `--reasoning-parser qwen4`,
  `--tool-call-parser qwen4`, and `--enable-multimodal --mm-attention-backend fa2_v100`
  are all active out of the box.
- **Automatic HuggingFace Hub download:** if target or draft weights are not
  found in `/models` or `$HF_HOME/hub`, the launcher downloads them
  automatically into `$HF_HOME/hub` before starting TP workers.
- **Port number as CLI input:** pass `--port PORT`, `-p PORT`, or a positional
  port (`bash qwen4_35b.sh 8085` or `serve-qwen4 --port 8085`).

> **Why FP8 + DFlash2-4 is the default:** On 4× V100 32 GB NVLink,
> `Qwen4-35B-A3B-FP8` with `RadixArk/Qwen4-35B-A3B-Dflash2` (`DFLASH_BLOCK_SIZE=4`)
> uses **42% less VRAM** (`10.48 GB/GPU` vs `18.31 GB/GPU`), provides **~3.9×
> larger GPU KV cache** with default FP8 E5M2 KV (`1.92M` vs `492K` FP16 BF16-weight tokens), and decisively beats
> non-speculative decoding across **every** workload — Math (`297–308` vs `150–154 tok/s`),
> Code (`208–239` vs `155 tok/s`), Prose (`184–199` vs `150–155 tok/s`), 52.5K–103K
> long context (`191–221` vs `145 tok/s`), default non-greedy sampling (`T=1.0, top_k=20, top_p=0.95`),
> and C4/C8/C16 concurrency (`616` / `1,030` / `1,671 tok/s` stream). Pass
> `DFLASH_BLOCK_SIZE=8` if you only run pure greedy math.

---

## Supported V100 Hardware Profiles (Auto-Detected by Default)

`QWEN4_PROFILE` defaults to `auto`, automatically detecting GPU count, VRAM per
GPU, and NVLink vs PCIe topology. You can also override explicitly with
`--profile <profile>` or `QWEN4_PROFILE=<profile>`:

| Profile | Hardware | TP | Interconnect | Context / Hot GPU KV (`fp8_e5m2`, Default) | Smart Auto Host RAM Offload (`HiMambaRadixCache` + `QSAIndexerPoolHost`) | Weight VRAM/GPU |
| --- | --- | ---: | --- | --- | --- | ---: |
| `nvlink-4x32` *(auto)* | 4× V100 32 GB SXM2 | 4 | NVLink 300 GB/s | **1M** / **1,915,456** *(DFlash2)* | **`+2,873,200` Host KV** (`ratio 1.50` @ 256 GB) + `145` Mamba + QSA Indexer + Draft KV | **10.48 GB** |
| `pcie-4x32` *(auto)* | 4× V100 32 GB PCIe | 4 | PCIe NCCL | **1M** / **1,888,576** *(DFlash2)* | **`+2,832,880` Host KV** (`ratio 1.50` @ 256 GB) + `145` Mamba + QSA Indexer + Draft KV | **10.87 GB** |
| `nvlink-4x16` *(auto)* | 4× V100 16 GB SXM2 | 4 | NVLink 300 GB/s | **1M** / **1,064,960** *(Auto Active Host-KV + 160 MiB 8-way GPU tee-cache, `15.21 GiB` peak VRAM)* | Pinned Host RAM Active KV (`5.08 GB/rank`, `QSA_HOST_KV=1` auto-ON when RAM ≥ 36 GiB + `memlock=-1`; GPU-only `137K` fallback) | **10.48 GB** |
| `pcie-4x16` *(auto)* | 4× V100 16 GB PCIe | 4 | PCIe NCCL | **1M** / **108,672** *(strict 15.75 GiB cap)* | **`+869,376` Host KV** (`ratio 8.00` @ 128–256 GB) + `385` Mamba + QSA Indexer + Draft KV | **10.87 GB** |
| `nvlink-2x32` *(auto)* | 2× V100 32 GB SXM2 | 2 | NVLink | **1M** / **752,224** *(DFlash2)* | **`+2,933,680` Host KV** (`ratio 3.90` @ 128–256 GB; **`+2,031,008` @ 96 GB**; GPU-only @ 64 GB) | **19.87 GB** *(18.87 Target)* |
| `pcie-2x32` *(auto)* | 2× V100 32 GB PCIe | 2 | PCIe NCCL | **1M** / **755,760** *(DFlash2)* | **`+2,947,472` Host KV** (`ratio 3.90` @ 128–256 GB) + `250` Mamba + QSA Indexer + Draft KV | **19.87 GB** |
| `nvlink-4x32` *(BF16)* | 4× V100 32 GB SXM2 | 4 | NVLink 300 GB/s | **1M** / `~900K+` *(E5M2)* · `492K` *(FP16)* | Auto `--hicache-ratio` (`KV + MAMBA + QSA_INDEXER + Draft KV`) | 18.31 GB *(17.56 Target)* |

- **Smart RAM / cgroup / `ulimit -l` HiCache auto-sizing:** `serve_qwen4_35b_a3b_v100.sh`
  reads `min(/proc/meminfo MemAvailable, cgroup v2/v1 memory limit)` and caps by
  `RLIMIT_MEMLOCK` (`ulimit -l`). Using empirically calibrated reserves for the
  sharded host PLE table (`~19.5 GiB` FP8 / `~38 GiB` BF16 total across TP),
  per-rank worker/CUDA host backing, HTTP/tokenizer overhead, and OS headroom, it
  automatically selects `--hicache-ratio` (clamped `[1.25, 8.0]`, targeting
  `~3.2M` Host KV tokens max) so Target KV, Mamba, QSA compressed indexer
  (`QSAIndexerPoolHost`), and DFlash2 draft KV scale proportionally — cleanly
  running GPU-only FP8 E5M2 KV on tight-RAM boxes (e.g., 64 GB) or low `ulimit -l`
  containers instead of OOM-killing. Override anytime with `HICACHE_RATIO=<float>`,
  `HICACHE_SIZE=<GiB/rank>`, `HICACHE=0`, or `KV_CACHE_DTYPE=auto` (FP16).

---

## `v6` Lossless Roofline & Multi-Topology Benchmarks (Current Release)

All `v6` measurements below are **100% strictly lossless** (`SGLANG_SM70_W8A16_DENSE` OFF, FP16 target `lm_head`, exact math `17*23+19=410` + 85K/262K/446K NIAH needle recall verified) on `Qwen/Qwen4-35B-A3B-FP8` + `DFlash2-4` (`FP8 E5M2 KV`, `1M` ctx):

### `4×32` NVLink (`v5.7` → `v5.8-prefill-wall` → `v6` Progression)

| Metric (`4× V100-SXM2-32GB NV2`, TP4) | `v5.7` Baseline | `v5.8-prefill-wall` | **`v6` (Current)** | Gain vs `v5.7` |
|---|---:|---:|---:|---:|
| **Peak `8192`-tok Prefill Chunk** | `15,037 tok/s` | `21,588 tok/s` | **`21,731 tok/s`** (`21.2K` @ 70K) | **`+44.5%`** |
| **Long-Context Prefill (400K chunk / 446K NIAH E2E)** | `11.2K` / `11.5K tok/s` | `19,031` / `19,407 tok/s` | **`19,008` / `19,603 tok/s`** | **`+70.0%` E2E** |
| **Small Prefill (`~500` / `~1,000` tok)** | — | `179.2` / `297.3 ms` *(R1)* | **`123.2` / `158.5 ms`** | **`-31%` / `-47%` lat** |
| **BS=1 @ 1K Decode Step (min / med · ops)** | `~11–12.6 ms` | `8.92 / 9.07 ms` (`1,033`) | **`8.18 / 8.29 ms` (`874`)** · `249–314 tok/s` | **`-25%` to `-34%`** |
| **BS=1 @ 446K Decode Step (min / med)** | `~13.9 ms` *(187K)* | `10.20 / 10.35 ms` | **`9.21 / 9.27 ms`** (`+0.98 ms` vs 1K) | **Flat to 446K** |
| **BS=4 (`M=16`) Step · Stream Decode** | `616 tok/s` | `13.64 / 14.15 ms` | **`10.65 / 10.80 ms`** · **`706.5 tok/s`** | **`-23.7%` vs `v5.8`** |
| **BS=8 (`M=32`) Step · Stream Decode** | `1,030 tok/s` | `15.73 / 16.57 ms` | **`12.26 / 12.57 ms`** · **`1,182.7 tok/s`** | **`-24.1%` vs `v5.8`** |
| **BS=12 / BS=15 Step · Stream Decode** | — | — | **`14.77 / 15.34 ms`** (`1,513`) · **`15.88 / 16.49 ms`** (`1,736`) | Exact CUDA graphs |
| **BS=16 (`M=64`) Step · Stream Decode** | `1,671 tok/s` | `20.11 / 20.64 ms` (`1,220`) | **`15.91 / 16.77 ms` (`842`)** · **`1,776–1,804 tok/s`** | **`-18.8%` vs `v5.8`** |
| **Continuous Mixed Serving (C8 / C16 rolling 350–900t)** | — | `554` / `940 tok/s` *(R1 log)* | **`641.1` / `1,088.2 tok/s`** E2E (`225`/`346 ms` TTFT) | **`+15.7%` E2E** |

### Validated `4×16` (Active QSA Host-KV) & `2×32` (TP2) Topologies (`v6`)

| Metric | **`4×16` NVLink (Auto Active Host-KV, strict 16 GB cap)** | **`2×32` NVLink (TP2)** | **`4×32` NVLink (TP4 Ref)** |
|---|---:|---:|---:|
| **Peak VRAM / GPU** | **`15.21 GiB`** (`15,576 MiB` — fits `<16 GiB`) | `30.32 GiB` (`31,052 MiB`) | `29.8 GiB` |
| **Active KV Capacity** | **`1,064,960` tok** (pinned Host RAM + `160 MiB` 8-way GPU cache) | **`752,224` tok GPU** (+ HiCache) | `1,906,272` tok GPU |
| **Math / 85K NIAH / 262K NIAH** | **PASS / PASS / PASS** | **PASS / PASS / PASS** | **PASS / PASS / PASS** *(446K)* |
| **Prefill (Chunk Peak / 85K / 262K E2E)** | `14,219` *(2K)* / **`9,684`** / **`7,796 tok/s`** | `10,385` *(8K)* / **`9,865`** / **`9,575 tok/s`** | `21,731` / `19,549` / `19,603` *(446K)* |
| **BS=1 @ 1K (Step · Stream)** | **`8.42 / 8.48 ms`** · **`242.5 tok/s`** | **`13.77 / 13.90 ms`** · **`154.2 tok/s`** | `8.18 / 8.29 ms` · `249–314 tok/s` |
| **BS=2 / BS=4 (Step · Stream)** | `10.43 ms` (`390`) · **`12.11 ms` (`706.1 tok/s`)** | `17.99 ms` (`241`) · **`19.87 ms` (`424.3 tok/s`)** | `10.05 ms` (`395`) · `10.80 ms` (`706.5 tok/s`) |
| **Max Concurrency (Step · Stream)** | **BS=6: `12.47 / 12.79 ms` · `972.3 tok/s`** | **BS=8: `21.75 ms` (`725.3`) · BS=12: `26.62 ms` (`880.2 tok/s`)** | BS=16: `16.77 ms` (`1,776–1,804 tok/s`) |
| **BS=1 @ 262K (Step · Stream)** | **`10.80 / 11.30 ms`** · **`143.4 tok/s`** | **`14.52 / 14.66 ms`** · **`123.4 tok/s`** (`+0.76 ms` vs 1K) | *(446K: `9.21 / 9.27 ms`)* |

---

## Measured V100 Performance (Historical `v5.7` Detailed Baselines)

All measurements below were taken on **4× Tesla V100-SXM2-32GB** with reasoning
parser (`qwen4`), tool-call parser (`qwen4`), and multimodal vision
(`--enable-multimodal --mm-attention-backend fa2_v100`) active on every run.
PCIe profiles were verified with `QWEN4_INTERCONNECT=pcie` and
`NCCL_P2P_DISABLE=1`. Every configuration was validated for exact tool calling
(`get_weather(Sydney)`), chain-of-thought math (`37 * 43 = 1591`), and
multimodal image understanding (`Red`).

### 1. 4× V100 32 GB NVLink (TP4) — FP8 vs BF16, DFlash2-4 (Default) vs Target-only vs MTP-3/4

- **Math (C1):** end-to-end client throughput with `qwen4` thinking enabled (`temperature=0`, ~340–360 tokens).
- **Code / Essay (C1–C16):** client end-to-end aggregate throughput with steady CUDA-graph server throughput in parentheses.
- **Prefill:** end-to-end client throughput (`prompt_tokens / TTFT`); chunk steady prefill peaks at `19.4K–19.6K tok/s`.

| Checkpoint & Mode | VRAM/GPU | GPU KV Tokens | Accuracy (Tool / Math / Vision) | Prefill (8K / 25.6K / 64K) | C1 Math Wall (`AL`) | C1 Code / Essay (e2e / steady) | C4 (e2e / steady) | C8 (e2e / steady) | C16 (e2e / steady) |
| --- | ---: | ---: | --- | --- | ---: | --- | ---: | ---: | ---: |
| **`Qwen4-35B-A3B-FP8` + DFlash2-4** *(default)* | **10.48 GB** | **1,041,392** *(+1.56M RAM)* | **PASS / PASS / PASS** | **`15,037 tok/s`** 8K chunks (**`13.6K`** E2E @ 52.5K; **`13.8K`** E2E @ 103K; **`209.9K`** HiCache hit) | **297.3 tok/s** greedy / **307.8** non-greedy *(318–362 peak; `B8`: 370+ math)* | Code **239.0** *(208.4 NG)*; Prose **198.5** *(184.3 NG)*; 52.5K **220.8** *(191.3 NG)*; 103K **195.8** | Mixed **359.7–454.2 wall (586.3–616.1 stream, 708 peak)** | Mixed **700.4–773.0 wall (1,028–1,030 stream, 1,152 peak)** | Mixed **1,048–1,141 wall (1,564–1,671 stream, 1,633 steady)** |
| **`Qwen4-35B-A3B-FP8` Target-only** | **9.57 GB** | **1,667,616** *(+1.95M RAM)* | **3/3 / PASS / PASS** | **`15.0K`** 8K chunks (**`13.4K`** E2E @ 52.5K; **`14.0K`** @ 153K) | **154.4 tok/s** greedy / **149.7** non-greedy (`1.00`) | Code **154.7**; Prose **154.5** *(149.6 NG)*; 52.5K **144.9** | **438.8 wall (502.5 stream / 515 steady)** | **659.0–690.7 wall (770–790 stream / 800 steady)** | **1,059.0 wall (1,131.7 steady / 1,165.5 peak)** |
| `Qwen4-35B-A3B` (BF16) + DFlash2-8 | 18.31 GB | 492,496 | **5/5 / PASS / PASS** | `11.8K / 12.9K / 12.9K` | **268.8 tok/s** (`5.53`) | Code 156.5 (215.9); Essay 102.3 | Code 378.1 (420.6); Essay 244.4 (297.9) | Code 579.7 (695.4); Essay 428.6 (467.0) | Code 852.8 (956.8); Essay 596.7 (702.3) |
| `Qwen4-35B-A3B` (BF16) Target-only | 17.56 GB | 841,664 | **3/3 / PASS / PASS** | `11.8K / 12.9K / 12.9K` | 109.2 tok/s (`1.00`) | 121.2 (**139.6** steady) | 283.4 (388.4 steady) | 488.0 (609.2 steady) | 649.1 (860.7 steady) |
| `Qwen4-35B-A3B` (BF16) MTP-3/4 | ~18.0 GB | ~790K | **3/3 / PASS / PASS** | — | **214.0 tok/s** (`3.12`) | Essay 138.8 steady | 354.9 steady | 646.6 steady | 1,018.8 steady |


#### Repo-Free Head-to-Head: DFlash2-4 (Default) vs Non-Spec (`QWEN4_SPEC=none`, `v5.7`)

Measured directly from the repo-free `geesegeesegeese/sglang-v100:v5.7`
Docker image (zero repo bind-mounts) across greedy (`temperature=0`) and default
non-greedy sampling (`temperature=1.0, top_k=20, top_p=0.95`):

| Workload (`4× V100 32 GB NVLink`) | Target-Only (`QWEN4_SPEC=none`) | **DFlash2-4 Default (`v5.7`)** | Speedup |
| --- | ---: | ---: | ---: |
| **C1 Math** (Greedy / Non-Greedy) | `154.4` / `149.7 tok/s` | **`297.3` / `307.8 tok/s`** *(318–362 peak)* | **`1.93×` / `2.06×`** |
| **C1 Code** (Greedy / Non-Greedy) | `154.7` / `~149.7 tok/s` | **`239.0` / `208.4 tok/s`** *(294 peak)* | **`1.54×` / `1.39×`** |
| **C1 Prose** (Greedy / Non-Greedy) | `154.5` / `149.6 tok/s` | **`198.5` / `184.3 tok/s`** *(203–216 peak)* | **`1.28×` / `1.23×`** |
| **C1 52.5K Long Context** (Greedy / Non-Greedy) | `144.9 tok/s` | **`220.8` / `191.3 tok/s`** | **`1.52×` / `1.32×`** |
| **C1 103.3K Long Context** (Greedy) | — | **`195.8 tok/s`** *(221 steady; 7.48 s TTFT)* | **`1.35×+`** |
| **C4 Mixed** (Stream Greedy / Non-Greedy) | `502.5` / `485.6 tok/s` | **`586.3` / `616.1 tok/s`** *(708 peak)* | **`1.17×` / `1.27×`** |
| **C8 Mixed** (Stream Greedy / Non-Greedy) | `790.1` / `770.4 tok/s` | **`1,029.6` / `1,028.3 tok/s`** *(1,152 peak)* | **`1.30×` / `1.33×`** |
| **C16 Mixed** (Stream Greedy / Non-Greedy) | — | **`1,671.0` / `1,564.4 tok/s`** *(1,633 steady)* | — |
| **8K Prefill Chunks** (`0–52.5K` / `103K`) | `13,437 tok/s` E2E @ 52.5K | **`15,037 tok/s`** peak (`13.6K–13.8K` E2E; `209.9K` HiCache hit) | **15K target** |

#### Long-Context Decode Scaling (`0.5K–187K`, FP8 + DFlash2-8 + HiCache `write_back`)

With Volta WMMA DFlash2 sliding-window verify, Volta WMMA grouped QSA indexer verify, zero-sync overlap planning, and `write_back` HiCache, per-step latency stays flat from `0.5K` to `187K` tokens (**`72.1–79.3 steps/s` = `12.6–13.9 ms/step`**, up from `56.5–61.8 steps/s` with `23.3–24.3 ms` spikes):

| Prompt Length | TTFT | Prefill Speed | Pure Decode Speed (Prose, `AL≈1.8–2.7`) | Peak Steady Decode | Server Step Rate (`ms/step`) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `523` (`0.5K`) | `0.44 s` | `1.2K tok/s` | **156.0 tok/s** *(Code: **254.0**)* | **274.6 tok/s** *(Code)* | **79.3 steps/s** (`12.6 ms`) |
| `11,041` (`11K`) | `1.21 s` | `9,123 tok/s` | **168.2 tok/s** | **190.3 tok/s** | **76.1 steps/s** (`13.1 ms`) |
| `44,972` (`45K`) | `3.85 s` | **11,681 tok/s** | **158.7 tok/s** | **201.4 tok/s** | **75.3 steps/s** (`13.3 ms`) |
| `90,768` (`91K`) | `7.90 s` | **11,485 tok/s** | **144.8 tok/s** | **167.7 tok/s** | **74.4 steps/s** (`13.4 ms`) |
| `136,788` (`137K`) | `12.08 s` | **11,327 tok/s** | **147.4 tok/s** | **177.8 tok/s** | **73.4 steps/s** (`13.6 ms`) |
| `187,175` (`187K`) | `16.82 s` | **11,127 tok/s** | **130.2 tok/s** | **133.6 tok/s** | **72.1 steps/s** (`13.9 ms`) |

> **TP4 vs TP4+EP4 note:** On 4× V100 NVLink, pure `TP4` beats `TP4+EP4` by
> **+11–17%** across decode (`C1: 139.5 vs 125.4`, `C4: 453.0 vs 392.7`,
> `C8: 769.4 vs 660.2 tok/s` steady) because `TP4` retains Branch-Sharded FP16
> HyperConnection + fused 3-peer NV2 MoE ReduceScatter while avoiding sparse
> expert load imbalance across ranks (`EP4` prefill reaches `12,294 tok/s` @ 33.8K).

### 2. Tight-VRAM & PCIe Topologies (`4×16 GB`, `2×32 GB`, PCIe) + 1M HiCache Offload

| Topology & Mode | VRAM/GPU | GPU KV (+ Host RAM KV) | Accuracy | Prefill / RAM Reload | C1 Math Wall (`AL`) | C1 Essay Steady | C4 Essay Steady | C8 Essay Steady |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| **4×16 GB NVLink** *(sim `0.44`)* — FP8 + DFlash2-8 + **HiCache** | **10.84 GB** | `150,896` (**`+1,562,512` Host KV**) | **PASS / PASS / PASS** | **11.2K tok/s** @ 32K; **40,440 tok/s** RAM reload! | **306.7 tok/s** (`5.33`) | 134.3 tok/s | 377.7 tok/s | 574.1 tok/s |
| **4×16 GB PCIe** *(`NCCL_P2P_DISABLE=1`, 1M ctx)* — FP8 + DFlash2-8 + **HiCache** | **10.96 GB** | `168,592` (**`+1,562,512` Host KV**) | **PASS / PASS / PASS** | — | **141.3 tok/s** *(cold smoke)* | — | — | — |
| **2×32 GB NVLink** — FP8 + DFlash2-8 + **HiCache** | 19.87 GB | `381,760` (**`+1,562,512` Host KV**) | **PASS / PASS / PASS** | — | **209.9 tok/s** (`4.95`) | 97.0 tok/s | 265.8 tok/s | 388.2 tok/s |
| **2×32 GB NVLink** — FP8 Target-only | 18.87 GB | `381,760` | **PASS / PASS / PASS** | `7,496 tok/s` @ 33.8K | 93.2 tok/s (`1.00`) | 98.0 tok/s | 327.4 tok/s | 519.1 tok/s |
| **2×32 GB PCIe** *(`NCCL_P2P_DISABLE=1`, 1M ctx)* — FP8 + DFlash2-8 + **HiCache** | 19.87 GB | `378,128` (**`+1,562,512` Host KV**) | **PASS / PASS / PASS** | — | **124.4 tok/s** *(cold smoke)* | — | — | — |

#### Verified HiCache Pinned Host RAM Offload (`HiMambaRadixCache` + DFlash2)
On a simulated **4×16 GB** setup (`150,896` GPU KV tokens, `--enable-hierarchical-cache --hicache-size 16`, default `--hicache-write-policy write_back` — verified both `write_back` (`44,599 tok/s` reload with zero active-decode PCIe DMA stalls) and `write_through` (`40,440 tok/s` reload)):
- Attached full hybrid state pool: **`KV + MAMBA (40 layers) + DFlash2 draft KV`** (`1,562,512` host KV slots, `1,944` host Mamba/PLE slots, `1,562,528` host DFlash2 draft KV slots).
- Filled **6 distinct 32K documents (`6 × 32,235 = 193,410 tokens > 150,896 GPU KV`)** at full **`10,815–11,186 tok/s`** write-through speed (zero prefill slowdown), evicting Document 0 from GPU VRAM into pinned Host RAM.
- Re-queried evicted Document 0 (`32,232` tokens) from Host RAM in **`0.80 s` (`40,440 tok/s` effective TTFT — ~4× faster than re-prefill)** while keeping tool calling (`0.47 s`) and DFlash2 math (`257–307 tok/s`) at full speed.

#### Verified Repo-Free Clean-User 6-Topology Matrix (`v5.7`, FP8 E5M2 KV + `QSAIndexerPoolHost` + Multimodal)

Tested strictly repo-free (extracting `/usr/local/bin/qwen4_35b.sh` directly from
`geesegeesegeese/sglang-v100:v5.7` into `/tmp` with a fresh
JIT volume and zero repo bind-mounts). Every topology passed greedy math, non-greedy
prose, `qwen4` tool calling, **6 multimodal vision workloads** (single red/blue, 2×2
quadrant 4/4, 3-image multi-image, prefix-cached + non-greedy vision, `1280×960`
high-res + 16K needle, and eviction churn), 32K–97.5K needle retrieval, C8 concurrent
mixed + mid-stream TCP abort storms, over-length HTTP 400 guards, and `on_idle()`
`sanity_check()` audits with zero errors:

| Clean-User Profile (`v5.7`) | Hot GPU KV (`fp8_e5m2`) | Host RAM KV (`QSAIndexerPoolHost`) | Peak VRAM / Container RAM | C1 Math Wall | Multimodal (6/6) & Needle | C8 Mixed + Abort / HiCache Overflow `load_back` |
| --- | ---: | ---: | --- | ---: | --- | --- |
| **`nvlink-4x32`** *(auto)* | **1,915,456** | **2,873,200** (`ratio 1.50`) | `30.5 GiB` / `125.9 GiB` | **293.0 tok/s** *(338 steady)* | **6/6 PASS** · 48.9K (`3.96s`) & 97.5K (`7.83s`) | **8/8 PASS** (`3.98s`, **849.8 tok/s** C7) · 1.8M HTTP 400 |
| **`pcie-4x32`** *(PCIe)* | **1,888,576** | **2,832,880** (`ratio 1.50`) | `30.2 GiB` / `130.6 GiB` | **207.1 tok/s** | **6/6 PASS** · 32.6K (`3.38s`) | **8/8 PASS** (`5.07s`, **760.2 tok/s** C7) |
| **`nvlink-4x16`** *(hard 15.75 GiB cap)* | **137,456** | **1,099,648** (`ratio 8.00`) | `16.2 GiB` / `86.3 GiB` | **299.4 tok/s** | **6/6 PASS** · 32.6K (`2.92s`) | **8/8 PASS** (`4.25s`) · **332K overflow -> `1.08s` `load_back` needle PASS** |
| **`pcie-4x16`** *(hard 15.75 GiB cap)* | **108,672** | **869,376** (`ratio 8.00`) | `15.8 GiB` / `80.5 GiB` | **208.0 tok/s** | **6/6 PASS** · 32.6K (`3.63s`) | **8/8 PASS** (`4.93s`) · **291K overflow -> `1.16s` `load_back` needle PASS** |
| **`nvlink-2x32`** *(256 GB host)* | **752,224** | **2,933,680** (`ratio 3.90`) | `31.5 GiB` / `86.2 GiB` | **207.4 tok/s** | **6/6 PASS** · 48.9K (`6.81s`) | **8/8 PASS** (`5.31s`, **579.0 tok/s** C5) · 1.37M HTTP 400 |
| **`pcie-2x32`** *(256 GB host)* | **755,760** | **2,947,472** (`ratio 3.90`) | `31.0 GiB` / `86.4 GiB` | **180.4 tok/s** | **6/6 PASS** · 32.6K (`4.76s`) | **8/8 PASS** (`5.49s`, **533.3 tok/s** C4) |
| **`nvlink-2x32`** *(`--memory=64g` live)* | **752,224** | Auto GPU-only (`OOMKilled=false`) | `39.8 / 64.0 GiB` RAM | **211.0 tok/s** | **6/6 PASS** · 32.6K (`4.56s`) | **8/8 PASS** (`5.41s`) — cleanly skips HiCache on 64 GB RAM |
| **`nvlink-2x32`** *(`--memory=96g` live)* | **752,224** | **2,031,008** (`ratio 2.70`) | `71.9 / 96.0 GiB` RAM | **209.9 tok/s** | **6/6 PASS** · 32.6K (`4.43s`) | **8/8 PASS** (`5.34s`, `OOMKilled=false`) |

### 3. `.v100w` Instant Pre-Packed Rank Weight Loader

On first cold startup (with `SGLANG_SM70_FAST_PACK=1`, default ON), each TP rank
automatically writes a pre-sharded binary `.v100w` rank pack (`9.13 GiB GPU +
4.77 GiB CPU` per rank for FP8 target, `0.41 GiB GPU` per rank for DFlash2)
under `$HF_HOME/v100w-packs`. Subsequent starts stream weights directly into
HBM + pinned host PLE memory:

| Stage (`Qwen4-35B-A3B-FP8` + DFlash2-8, TP4) | Cold Safetensors | Warm `.v100w` Instant Boot |
| --- | ---: | ---: |
| Target weight stream (`Qwen4ExpForConditionalGeneration`) | ~31.1 s | **3.97–4.08 s (`3.41–3.50 GiB/s`; 10.2 s total weight load)** |
| Draft weight stream (`DFlash2DraftModel`) | 2.77 s | **0.73–0.76 s** |
| Resident GPU weight VRAM (Target + Draft) | 10.84 GB/GPU | **10.48 GB/GPU** (`9.57` target + `0.91` draft) |

---

## Start Docker (Recommended, Zero-Config, No Repo Checkout Needed)

Pull `geesegeesegeese/sglang-v100:v6` (or `:latest`),
extract `qwen4_35b.sh`, and launch with your desired port:

```bash
export QWEN4_IMAGE=geesegeesegeese/sglang-v100:v6
docker pull "$QWEN4_IMAGE"
docker run --rm --entrypoint cat "$QWEN4_IMAGE" /usr/local/bin/qwen4_35b.sh > qwen4_35b.sh
bash qwen4_35b.sh --port 8082
```

Everything happens automatically:
1. Detects `4×32`, `4×16`, or `2×32` GPUs AND NVLink vs PCIe (`nvidia-smi topo -m`).
2. Checks `$HF_HOME/hub` (and optional `/models`) and **auto-downloads** `Qwen/Qwen4-35B-A3B-FP8` and `RadixArk/Qwen4-35B-A3B-Dflash2` if not already cached.
3. Saves `.v100w` rank packs on first boot for **~4 s instant weight loading** on every restart.
4. Enables **1M context (`1,048,576`)**, **HiCache Host RAM offload**, **DFlash2-4** (`DFLASH_BLOCK_SIZE=8` optional), **`qwen4` reasoning & tool-call parsers**, and **multimodal vision (`fa2_v100`)** with all **13 SM70 C++/CUDA extensions pre-compiled inside `/opt/sglang-v100-prebuilt`** (zero runtime `nvcc` builds, zero `.cache` permission errors).

### Common Docker Commands & Overrides

```bash
# Start on a custom port (positional port or --port / -p)
bash qwen4_35b.sh 8085
bash qwen4_35b.sh --port 8085

# Follow logs / check health / stop
bash qwen4_35b.sh logs
curl --fail http://127.0.0.1:8082/health
bash qwen4_35b.sh stop

# Switch checkpoint variant (full BF16->FP16), block-8 pure-math DFlash2, or target-only (1.62M GPU KV)
bash qwen4_35b.sh recreate --port 8082 --variant bf16
DFLASH_BLOCK_SIZE=8 bash qwen4_35b.sh recreate --port 8082
bash qwen4_35b.sh recreate --port 8082 --spec none

# Force a specific profile or disable HiCache
bash qwen4_35b.sh recreate --port 8082 --profile pcie-2x32
HICACHE=0 bash qwen4_35b.sh recreate --port 8082

# Mount pre-downloaded local checkpoints from /srv/models
MODELS_DIR=/srv/models HF_HUB_OFFLINE=1 bash qwen4_35b.sh recreate --port 8082
```

### Direct `docker run` (Without Helper Script)

```bash
docker run --rm --init --gpus all --network host --ipc host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -v qwen4-v100-jit:/root/sglang-v100-jit \
  -e CUDA_VISIBLE_DEVICES= \
  geesegeesegeese/sglang-v100:v6 \
  /usr/local/bin/serve-qwen4 --port 8082
```

---

## Foreground Host Launch

On a prepared host checkout (`conda activate sglang-v100`):

```bash
bash scripts/serve_qwen4_35b_a3b_v100.sh --port 8082
```

All CLI flags (`--port`, `--profile`, `--variant`, `--spec`, `--model`) and
environment variables (`QWEN4_VARIANT`, `QWEN4_PROFILE`, `QWEN4_INTERCONNECT`,
`QWEN4_SPEC`, `HICACHE`, `HICACHE_SIZE`, `PORT`, `MODEL_PATH`, `DRAFT_MODEL`,
`REASONING_PARSER`, `TOOL_CALL_PARSER`, `MULTIMODAL`) work identically on host
and Docker.

---

## OpenAI API Examples (Reasoning, Tool Calling, Vision)

### Chain-of-Thought Reasoning (`qwen4` Parser Default ON)

Control thinking budget via `chat_template_kwargs.reasoning_effort` (`"off"`,
`"low"`, `"high"`, `"xhigh"`):

```bash
curl -sS http://127.0.0.1:8082/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen4-35B-A3B-FP8",
    "messages": [{"role": "user", "content": "Compute 37 * 43 step by step."}],
    "temperature": 0,
    "max_tokens": 512,
    "chat_template_kwargs": {"reasoning_effort": "low"}
  }' | jq '.choices[0].message | {reasoning_content, content}'
```

### Tool Calling (`qwen4` Detector Default ON)

```bash
curl -sS http://127.0.0.1:8082/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen4-35B-A3B-FP8",
    "messages": [{"role": "user", "content": "What is the weather in Sydney?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get weather for a city",
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"]
        }
      }
    }],
    "temperature": 0,
    "max_tokens": 256,
    "chat_template_kwargs": {"reasoning_effort": "low"}
  }' | jq '.choices[0].message.tool_calls'
```

### Multimodal Vision (`--enable-multimodal` Default ON)

Pass standard OpenAI `image_url` data URIs or URLs alongside text:

```bash
curl -sS http://127.0.0.1:8082/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen4-35B-A3B-FP8",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_PNG>"}},
        {"type": "text", "text": "What color is this image? Reply in one word."}
      ]
    }],
    "temperature": 0,
    "max_tokens": 32,
    "chat_template_kwargs": {"reasoning_effort": "off"}
  }' | jq '.choices[0].message.content'
```

---

## Volta SM70 Kernel & Engineering Notes

1. **Native SM70 Block-128×128 FP8 MoE v4b + Zero-VRAM Fused Router/Shared (`sm70_fp8_moe.cu`):**
   - Decode (`M <= 16`): `__ldg`-cached 256-byte coalesced warp tiling,
     `fp8_decode_w2_reduce_h32_kernel` (`M <= 2`, 64 CTAs), zero-VRAM fused
     Router + Shared `gate_up` (`M <= 512`), 2-warp register-only zero-barrier
     `topk8_e256_softmax_silu_mul` (`4.15–4.34 us/L`), and fused
     `shared_down_gate_add_inplace` (`1 <= M <= 4`).
   - Prefill (`M > 16`): `BM=8/16/32/64` coalesced W13 & zero-atomic W2 with
     1-slice `n_slice=H` on `>=24 GB` GPUs (`-17.6 ms/chunk`, keeping `n_slice=512`
     on 16 GB cards for OOM safety) and **3-peer-parallel `topk=1` NV2 MoE
     ReduceScatter** (`600.8 -> 280.4 us/L`, `2.14×` faster, saturating all 3×
     50 GB/s NVLink links with zero self-HBM roundtrip).
2. **Native SM70 Volta WMMA GDN Prefill v3 & `BV=2/4` Verify (`sm70_gdn_decode.cu`):**
   - Native Volta WMMA chunked GDN prefill (`2.67×` faster at `T=8192`,
     `-65.8 ms/chunk`), zero-copy `M=1` QKVZ/BA split (`qwen3_5.py`), and
     tuned `BV=2` (`N <= 2`) / `BV=4` (`N >= 3`) verify (`0.42 ms/30L` C1,
     `0.91 ms/30L` C8; `cos = 1.000000`).
3. **Standalone Volta `hmma.884` Grouped Page4 QSA (`sm70_grouped_qsa_hmma.cu`) + Volta WMMA Long-Context Verify (`sm70_longctx_decode.cu`):**
   - Prefill: supports Qwen4 head ratios `HQ=4` (TP4) and `HQ=6` (TP2) natively
     on SM70 tensor cores (`cos = 1.000000`), paired with CUDA split-KV decode
     and fused KV-FP4 fake-quantization.
   - **Volta WMMA DFlash2 sliding-window verify (`sm70_dflash_sliding_verify`):**
     uses `nvcuda::wmma` `16×16×16` FP16→FP32 tensor cores with direct
     `req_to_token` indexing (zero page-table copy or `.item()` sync), cutting
     5-layer DFlash2 draft attention from `186.1 us/L` (`0.931 ms/5L`) to
     **`32.8 us/L` (`0.164 ms/5L`, 5.67× faster)**.
   - **Volta WMMA grouped QSA indexer verify (`sm70_qsa_indexer_decode_grouped`):**
     shares compressed index keys across `G=4/8` verify tokens via `nvcuda::wmma`
     (`maxd = 0.00000` bit-exact), cutting indexer latency from `78.8 -> 21.5 us/L`
     at 64K (**3.67× faster**), `145.4 -> 32.8 us/L` at 131K (**4.44× faster**),
     and `505.9 -> 90.1 us/L` at `B=8, 64K` (**5.61× faster**).
   - **Zero-sync overlap + `write_back` HiCache:** `HybridLinearAttnBackend`
     delegates `needs_cpu_seq_lens` (`False`) with a GPU-only padding mask,
     `SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1` overlaps scheduling, and
     `HICACHE_WRITE_POLICY=write_back` eliminates `23–24 ms` PCIe DMA stalls
     during long-context decode.
4. **300 GB/s NV2 Full-Mesh P2P + Branch-HC v2 + 1-Kernel Lamport Deferred Logits Gather & PCIe Auto-Fallback:**
   - **Branch-HC v2 (`M=1..8`):** `__hfma2` + SMEM-staged zero-barrier `up_mul`
     with 64-thread parallel NVLink burst push (`0.907 ms` M=1, `1.112 ms` M=4,
     `1.474 ms` M=8 across 80 blocks) plus `nv2_branch_mean_f16` (`3.7×` faster).
   - **1-Kernel Lamport `nv2_local_top1_f16` + CUDA-Graph Deferred Logits Gather:**
     strict-greedy decode computes local logits + 1-kernel distributed argmax
     inside the CUDA graph (`11.9–12.8 us`, `20–26×` faster, saving up to
     `545 us/step`), while non-greedy (`temp>0`), logprob, or grammar batches
     materialize full logits on demand. Automatically falls back to `torch.max`
     + tiny NCCL gather on PCIe rigs (`QWEN4_INTERCONNECT=pcie`: `266.9 tok/s`
     C1 Math, `443.2 tok/s` C4, `3/3` tool calling).
   - **QSA HMMA Group-12 + Active-Page Early Exit + DFlash2 W8A16 Draft Head:**
     `sm70_grouped_qsa_hmma` Group-12 (`2 CTAs/SM`, fused GPU hash planner,
     `-25 ms/chunk`), QSA graph metadata active-page early exit (`133 -> ~3 us`),
     CUDA-graph-calibrated `sm70_hmma_gemm` bounds, and lazy W8A16 HMMA DFlash2
     draft `lm_head` (`-97 us/step` @ `M=7`, target weights remain 100% pure FP16)
     + SP4 `project_target_hidden` (K-sharded TP4 `fc` + `nv2.push_ar_f16`) + packed NV2 `compute_candidates`.
   - **Volta `hmma.884` Branch-HC `M=4..8` + Distributed Sparse Non-Greedy Sampling + 15K Prefill Fusions:**
     - Double-buffered `kKTile=512` Volta `hmma.884` Branch-HC `down_gate` & `up_mul` (`kPushCTAs=64`), widened `sm70_shared_down_gate_add_inplace` (`1 <= M <= 64`), restored `__ldcs` in `fp8_hmma_v4b`, specialized 2-warp `qsa_decode_partial_g4_kernel`, `sm70_small_gemm` draft shapes (`M=2, 4`), and high-priority QSA `alt_stream`.
     - **Tier A Distributed Sparse Top-K + Sparse Chain Speculative Sampling** (`sparse_chain_speculative_sampling_triton`, `5.0 us` vs `333 us` dense scan, with rank-0 NV2-broadcast uniforms for 100% TP4-consistent non-greedy sampling) + **Tier B** `nv2_all_gather_dim1_f16_to_f32` (`51 us` vs `380 us` NCCL).
     - **PLE & Draft/Verify Fusions:** CTA-capped masked `_gather_ple_embedding_from_pinned_kernel` (`124.9 -> 12.8 us`), fused `fused_qwen4_kq_gate_value` & `fused_qwen4_verify_short_conv_silu` (`460 -> 6.7 us`), native Triton `_dflash_grouped_conv_taps2_kernel` (`2.6 us`, zero `torch.compile` stalls), and single-kernel `_compute_mamba_verify_indices_kernel` (`2.9 us`).
     - **15,037 tok/s 8K Prefill Fusions:** `int4` vectorized Page4 QSA + `exp2f`, fused `nv2_hc_sig_mul_mean_push_ag_f16` (`367 -> 275 us`, bit-exact), `hc_combine_norm_large_m_f16` + `hc_gate_dot4_f16_kernel` (`238 -> 192 us`, NVLink & PCIe), and NV2 `all_gather_f16` for QSA `int32` block indices (`-1.9 ms/chunk`).
5. **Native Volta FP8 E5M2 KV Cache + `QSAIndexerPoolHost` HiCache Offload:**
   - **Zero-LUT SM70 E5M2 unpack (`__byte_perm`) across all Qwen4 attention & draft kernels:**
     fused `sm70_fp8_e5m2_cache_write` (round-to-nearest-even + satfinite inside
     `sm70_longctx_decode.cu`), templated E5M2 `dflash_sliding_verify_partial_kernel`
     (`T={4,8}`, `HQ={4,8}`, bit-exact vs dequantized FP16, skipping redundant Triton
     verify metadata to save `1.64 GB` draft graph VRAM), templated E5M2
     `sm70_grouped_qsa_hmma.cu` Page4 prefill (`HQ=6` & `grouped-12`, within `+0.21 ms/layer`),
     and native SM70 E5M2 draft KV cache (`dflash_worker_v2.py`) + exact QSA compressed
     indexer VRAM accounting in `pool_configurator.py`.
   - **`QSAIndexerPoolHost` (`PoolName.INDEXER` sidecar in `HiMambaRadixCache`):**
     backs up and restores `QSATokenToKVPool.qsa_compressed_k_buffer_pool` (and
     `QwenDSATokenToKVPool.dsa_index_k_buffer_pool`) in lockstep with `PoolName.KV`
     across layer-pipelined D2H/H2D transfers (`sgl_kernel.kvcacheio`, bit-exact
     `max_diff = 0.0` for `layer_first` & `page_first`), guaranteeing exact long-context
     needle retrieval after GPU→Host eviction and Host→GPU `load_back`.
6. **Known caveat — FP8 + native MTP-3/4 (`QWEN4_SPEC=mtp`):**
   - `Qwen4-35B-A3B-FP8` with `--speculative-algorithm EAGLE` (MTP-3/4) can
     occasionally emit malformed tool-call XML specifically under
     `reasoning_effort="low"`. Use the default **DFlash2 block-4**
     (`QWEN4_SPEC=dflash2`, or `DFLASH_BLOCK_SIZE=8`) or `QWEN4_SPEC=none` on FP8 — both pass
     tool-calling, math, and vision tests, and FP8+DFlash2 outperforms
     MTP-3/4 across workloads (`306.7` vs `214.0 tok/s` Math C1; `1,123` vs
     `1,019 tok/s` steady C16).
