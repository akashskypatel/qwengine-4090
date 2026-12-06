# qwengine-ada

A C++20 / CUDA inference engine for **Qwen4-35B-A3B** ([`satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated`](https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated), forked from [`satellitedown/qwengine`](https://github.com/satellitedown/qwengine)) engineered for **NVIDIA Ada Lovelace GPUs (`sm_89`, 16 GB+ VRAM such as RTX 4070 Ti Super / RTX 4080 / RTX 4090)** + **AVX-512 BF16 CPUs** (such as **AMD Ryzen 9 7950X3D**) while retaining full **Blackwell (`sm_120a`, 32 GB+)** support.

Loads Hugging Face NVFP4 safetensors checkpoints directly in ~5.2–6.6 seconds with zero conversion, supports **DFlash2** 7-token parallel block-diffusion speculative decoding (`--dflash-dir`, with `--dflash-full-head` + adaptive hybrid width selection) with **Multi-Segment CUDA Graphs** (capturing GPU-resident prefix layers `0..split`, per-layer static pre-MoE graphs for all offloaded layers `split..39`, and suffix/LM-head/DFlash2), uses a **phase-aliased + sliced GDN/MoE workspace** (`0.65 GiB` at `chunk 4096`, `1.12 GiB` at `chunk 8192`), auto-expands a **630–780+ slot Dynamic GPU Hot-Expert LRU Cache** with **4-deep async post-prefill hot-expert re-hydration** and **full GPU+CPU decode overlap**, and executes cold MoE misses from pinned 2 MiB hugepage DDR5 RAM via a **16-core 4-row ZMM AVX-512F+BW+BF16 CPU NVFP4 engine** with **single-barrier L1/L2-local dynamic work-stealing** — delivering up to **`5,732 tok/s` prefill** and **`242–246 tok/s` decode** at `256K`, or **`5,731 tok/s` prefill** and **`145–230 tok/s` decode** at **`384K` (`+50%` context)**, up to **`512K` (`2×` context)** inside **16 GB VRAM** (even on PCIe 4.0 x8).

## Measured Performance (RTX 4070 Ti Super 16 GB + Ryzen 9 7950X3D)

Measured on **NVIDIA GeForce RTX 4070 Ti Super** (`sm_89`, 16 GB VRAM, `672 GB/s`, PCIe 4.0 x8, driver `595.91.07` P0, CUDA 13.4) + **AMD Ryzen 9 7950X3D** (16 physical Zen 4 cores, AVX-512 BF16, 122 GB DDR5) with `satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated` + `RadixArk/Qwen4-35B-A3B-Dflash2` (`--dense fp8 --kv k8v4 --moe-offload hybrid --spec auto --dflash-full-head`):

### Lossless Context & Speed Matrix (`qwengine-bench` vs `llama.cpp b12994 IQ4_XS`)

| Configuration | Context | Placement (`VRAM` + LRU Pool) | Cold Load | `coding-turn1` (`--sample`) | `coding-turn2` (`--sample`) | Long Prefill (`pp8K–16K`) | `pp16384` Decode |
|---|---:|---|---:|---:|---:|---:|---:|
| `llama.cpp b12994` (`IQ4_XS`, `q8_0`) | `256K` | `15.41 GiB` VRAM | `~35 s` | `65.8 tok/s` | `65.8 tok/s` | `~1,350 tok/s` | `65.8 tok/s` |
| `qwengine-ada` v1 (MTP, `chunk 2048`) | `256K` | `18/40` GPU + 533 slots (`14.37 GiB`) | `6.1 s` | `131.0 tok/s` | `115.1 tok/s` | `2,318 tok/s` | `186.6 tok/s` |
| `qwengine-ada` v2 (DFlash2, `chunk 4096`) | `384K` | `17/40` GPU + 562 slots (`0.76 GiB` ws) | `5.6 s` | `137.0 tok/s` | `92.8 tok/s` | `3,873 tok/s` | `182.2 tok/s` |
| **`qwengine-ada` v3 (`chunk 4096`)** | **`384K`** *(+50%)* | **`17/40` GPU + 669 slots** (`0.65 GiB` ws) | **`5.3 s`** | **`150.1 tok/s`** | **`146.5 tok/s`** | `3,860 tok/s` | **`229.6 tok/s`** |
| **`qwengine-ada` v3 (`chunk 8192`)** | **`384K`** *(+50%)* | **`16/40` GPU + 637 slots** (`1.12 GiB` ws) | **`5.3 s`** | **`144.8 – 170+ tok/s`** | **`132.6 tok/s`** | **`5,730.7 tok/s`** | **`218.3 tok/s`** |
| **`qwengine-ada` v3 (`chunk 8192`)** | **`256K`** | **`18/40` GPU + 769 slots** (`1.12 GiB` ws) | **`5.2 s`** | **`172.3+ tok/s`** | **`145.4 tok/s`** | **`5,732.0 tok/s`** | **`242.3 tok/s`** *(6K: `245.7`)* |
| `qwengine-ada` v2 (`chunk 4096`) | `512K` *(2×)* | `14/40` GPU + 684 slots (`0.76 GiB` ws) | `6.6 s` | `111.0 – 127+ tok/s` | `78.5 tok/s` | `3,708 tok/s` | `164.0 tok/s` |

*(All v3 runs measured on a PCIe 4.0 x8 link; full PCIe 4.0 x16 doubles H2D DMA bandwidth for further prefill gains. Multi-segment offload CUDA graphs, 4-row ZMM AVX-512, and sliced GDN/MoE workspace verified 100% bit-exact (`0`-byte diff) against eager execution on `>5,000`-token multi-chunk prompts.)*

### Hybrid Offload Backend Comparison (`coding-chat`, `256K–384K k8v4`, `--spec auto`)

| `--moe-offload` Mode | Placement | `coding-turn1` Decode | `coding-turn2` Decode | Per-Layer `M=1` / `M=4` Micro-Bench |
|---|---|---:|---:|---|
| **`hybrid`** *(default `auto`)* | `16–19/40` GPU + 637–780-slot GPU LRU Cache + 16C AVX-512 cold misses | **`150.1 – 179.0 tok/s`** | **`132.6 – 146.5 tok/s`** | `34.0 µs` GPU / `42.2 µs` warm hit / `211.9 µs` (`M=1`) / `362.3 µs` (`M=4`) CPU |
| **`cpu`** | `19/40` GPU + 16C 4-Row ZMM AVX-512 BF16 DDR5 | `105.8+ tok/s` | `89.2+ tok/s` | `211.9 µs` (`M=1`) / **`362.3 µs` (`M=4`, `-22.5%` vs v1)** |
| **`cache`** | `18/40` GPU + GPU LRU Cache + PCIe 4.0 DMA | `65.4 tok/s` | `60.5 tok/s` | `42.2 µs` warm hit / `1,234.0 µs` cold PCIe |

- All 6 CUDA + AVX-512 test suites (`ctest`) pass 100% on RTX 4070 Ti Super: `gr_norm_down` (`rel_rmse = 0`), `nvfp4_moe` (`decode rel_rmse = 2.1e-7`), `hybrid_moe` (`cache rel_rmse = 0`, `cpu/hybrid M=4 rel_rmse = 6.3e-7`, double-buffered prefill `rel_rmse = 0`).
- `qwengine-profile` (`128K k8v8`, `20/40` GPU + `20/40` RAM): **`8.62 ms/step`** (`116.1 tok/s` raw `T=1`), **`9.60 ms/step`** (`104.2 steps/s` `T=4 verify+MTP`).

## Ada Lovelace (`sm_89`) & 16 GB Hybrid MoE Architecture

- **Branchless `sm_89` NVFP4 Codec (`src/kernels/common/nvfp4_codec.cuh`)**: Register-only `PRMT` LUT E2M1↔BF16/FP16/FP32 codecs for `__CUDA_ARCH__ < 1000`, keeping native hardware `cvt.rn.*` on Blackwell `sm_120a`.
- **Single-CTA Ada `gr_norm_down_kernel` (`src/kernels/gr/gr.cu`)**: Replaces `sm_90+` 4-CTA thread-block clusters with 64 CTAs (`FuseRows=4`, 97% fill on 66-SM RTX 4070 Ti Super), matching unfused output bit-for-bit (`rel_rmse = 0`).
- **Multi-Segment CUDA Graphs for Hybrid Offload (`src/model/step_graph.{h,cpp}`, `src/model/forward.{h,cpp}`)**: Pre-captures `prefix_graphs_[T]` (`step_copy` + `embed` + GPU layers `0..split-1`), per-layer static `offload_pre_graphs_[l][T]` for every offloaded layer `split..39` (attention + GR + router + shared expert + `moe_route_decode` + zero-copy `pack_offload_xchg_kernel`), and `suffix_graphs_[greedy][T]` (`final_mixer` + `lm_head` + `sample/accept` + `gdn_fold`/`ple_fold` + 5-layer DFlash2/MTP), eliminating ~280 eager kernel launches and 115 separate D2H/H2D DMAs per step.
- **Phase-Aliased + Sliced Prefill Workspace (`src/model/workspace.{h,cpp}`, `src/kernels/gdn/prefill.cu`, `src/kernels/moe/moe_prefill.cu`)**: Unions mutually exclusive per-stage scratch buffers (GDN, QSA, MoE prefill, PLE prefill, MTP pre-QSA, Loop), omits dead `X_mtp` buffers when DFlash2 replaces MTP, and internally sub-slices `gdn_prefill` & `moe_prefill` to 2,048-token tiles (`0.65 GiB` at `chunk 4096`, `1.12 GiB` at `chunk 8192`), unlocking `5,730+ tok/s` prefill inside 16 GB VRAM.
- **4-Row ZMM Single-Barrier AVX-512 BF16 CPU NVFP4 Engine (`src/kernels/moe/moe_cpu_avx512.cpp`)**: Persistent spin-hybrid thread pool pinned to physical cores (`0–15` on 7950X3D) with 4-row unrolled `N=1..4` ZMM accumulators, inline exact degree-5 minimax SiLU (`rel_err < 2.5e-7`), and single-barrier L1/L2-local dynamic work-stealing when `U >= n_threads` (`362.3 µs/layer` at `M=4`, `-22.5%` vs v1).
- **Unified Auto-Expanding VRAM Expert Pool & 4-Deep Re-Hydration (`src/model/expert_offload.cu`, `src/model/runtime.cpp`)**:
  - **Decode/Verify (`M = 1..8`)**: Launches BOTH GPU `moe_up_decode` AND `moe_down_combine_decode` (+ shared expert) concurrently with AVX-512 CPU misses via zero-copy mapped indices, adding CPU misses afterward via a single `3 µs` combine kernel.
  - **Post-Prefill Hot-Expert Re-Hydration**: Captures exact `prefill_ws.counts[256]` histograms during prefill and refills all 600–780 GPU LRU slots via a 4-deep async DMA ring on `transfer_stream_` in ~3–4 decode steps (~78 ms overlapped) instead of 60 steps.
  - **Short Prompts (`T <= 96`)**: 8-token mini-batch path preserving the warm decode LRU cache across chat turns.
  - **Long Prefill (`T > 96`)**: Double-buffered async PCIe 4.0 full-layer DMA (`2 × 432 MiB`) overlapped with GPU Tensor Core `moe_prefill` (`5,730+ tok/s` at `--prefill-chunk 8192`).
- **Hybrid Offload CLI / Environment Controls** (`qwengine`, `qwengine-serve`, `qwengine-bench`, `qwengine-profile`):
  - `--gpu-moe-layers N|auto` (`QWENGINE_GPU_MOE_LAYERS`): GPU-resident main MoE layers `[0..40]` (default: auto VRAM budget; `40` on >= 32 GB GPUs with full CUDA graphs).
  - `--expert-cache-mb N|auto` (`QWENGINE_EXPERT_CACHE_MB`): Unified VRAM cache / prefill staging pool in MiB (default: auto-expanded from `>= 900 MiB` in `hybrid`/`cache`, `440 MiB` in `cpu`).
  - `--moe-offload auto|hybrid|cpu|cache` (`QWENGINE_MOE_OFFLOAD`): Offload backend for RAM-resident MoE layers.
  - `--cpu-threads N` (`QWENGINE_CPU_THREADS`): CPU MoE worker threads (`0` = auto physical cores).

### Recommended 16 GB VRAM Launch Commands (RTX 4070 Ti Super)

```bash
# 384K (+50% context) OpenAI-compatible server with DFlash2 v3 (5,731 pp / 145-218 tok/s decode)
./build/apps/qwengine-serve \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4-Abliterated \
  --dflash-dir /path/to/Qwen4-35B-A3B-Dflash2 \
  --dflash-full-head \
  --host 127.0.0.1 --port 8080 \
  --ctx 393216 --prefill-chunk 8192 --kv k8v4 --spec auto --moe-offload hybrid \
  --pending-timeout-ms 900000 --max-pending 16 --cors

# Maximum-decode 384K (3,860 pp / 150-230 tok/s): use --prefill-chunk 4096.
# Maximum-speed 256K (5,732 pp / 172-246 tok/s): use --ctx 262144 --prefill-chunk 8192.
# Maximum-context 512K (2x context, 3,708 pp / 111-164 tok/s): use --ctx 524288 --prefill-chunk 4096.

# Interactive CLI
./build/apps/qwengine \
  --model-dir /path/to/Qwen4-35B-A3B-NVFP4-Abliterated \
  --ctx 262144 --prefill-chunk 2048 --kv k8v4 --spec auto --moe-offload hybrid \
  --prompt "Explain how Gated DeltaNet differs from softmax attention." \
  --reasoning-effort low --stats

# Build for Ada sm_89 (default) or Blackwell sm_120a
cmake --preset release      # sm_89 (Ada Lovelace)
cmake --preset blackwell    # sm_120a (Blackwell)
cmake --build build -j
```

---

## Upstream Highlights & RTX 5090 Reference

Loads Hugging Face safetensors checkpoints directly with zero offline pack conversion, keeps all 40 layers of NVFP4 routed experts + FP8-row dense weights + optional **DFlash2** block-diffusion drafter (or built-in MTP draft layer) in VRAM (~21 GiB on 32 GB+ GPUs), and automatically places the 19.07 GiB FP8-E4M3 per-layer n-gram embedding (PLE) table in **VRAM on 48–96+ GB GPUs** (or serves it via parallel multi-threaded `mmap` + non-blocking sequential background page-cache pre-warming on 16–32 GB GPUs).

## Highlights

- **Direct Hugging Face safetensors loading**: ~4.0 s cold load from `satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated` (no repack step), keeping `embed_tokens` in VRAM when `>= 4 GiB` headroom is available.
- **Native DFlash2 block-diffusion speculative decoding (`--dflash-dir`)**: 5-layer parallel 7-token drafter (`block_size = 8`) with 10 MiB sliding-window KV ring (`window = 2048`), dynamic 2-tap grouped convolutions, B=8 shared-KV split-K attention, Tensor Core SwiGLU MLP, lazy rank-256 candidate selector, and an L2-resident 32K draft head + per-sequence 512-token supplement (default on; opt out with `--dflash-full-head`). Replaces MTP when enabled, using **0.44 GiB less VRAM** at 256K context (`23.85 GiB` total).
- **100% GPU-resident NVFP4 MoE**: All 40 layers × 256 routed experts (top-8 softmax routing, `H=2048`, `I=512`) stay in VRAM (`16.88 GiB`), decoded with native Blackwell `cvt.rn.bf16x2.e2m1x2` + `HMUL2.BF16` and double-buffered `T=1..8` expert deduplication.
- **FP8-row dense weights & L2-resident draft head**: Dense linear projections quantized BF16 → FP8-E4M3 row-scaled on GPU at startup (`2.20 GiB` VRAM; `--dense bf16` validation mode available), plus a 32,768-row (64 MiB) L2-resident draft head.
- **Auto VRAM-resident or parallel `mmap` FP8 PLE n-gram table**: 128-shard `160M × 128` FP8-E4M3 table (`19.07 GiB`) automatically loaded directly into VRAM when `>= 21.1 GiB` free VRAM remains (e.g. RTX PRO 6000 96 GB — zero host gather, zero page-cache stalls; override via `QWENGINE_PLE_VRAM=0|1`), or gathered on 32 GB GPUs with a persistent multi-threaded worker pool + 8-row prefetch + non-blocking sequential background page-cache pre-warming (`QWENGINE_PLE_PREWARM=0|1`).
- **Full 256K context in 32 GB VRAM**: `23.85 GiB` total VRAM at `--ctx 262144 --prefill-chunk 4096 --kv k8v8 --spec auto --dflash-dir ...` (`22.48 GiB` at 128K with MTP).
- **Dual-bank CUDA-graphed decode & verify (`T = 1..8`)**: Pre-warmed at startup for both sampled and raw-greedy modes (zero graph invalidation when toggling `temperature=0`), dynamic SM sizing across Blackwell SKUs (RTX 5090 / RTX PRO 6000), cost-model speculation over DFlash2 (7 drafts) / MTP (up to 3 drafts) and prompt lookup (up to 7 drafts), 100% bit-exact greedy parity, and zero-CUB warp-bitonic top-20 exact speculative sampling.
- **Native CUDA-graphed recurrent-depth looping (`--loop`)**: Zero-LoRA Open-Channel v4 loop bridge support (`22.8 MiB` VRAM, compatible with `mlx/default_t{2,3}` and `sushi/default_t{2,3}` sidecars such as [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)), with fused BF16/FP32 CUDA kernels, per-pass GDN/QSA state isolation (core-sliced `gdn_fold`), full DFlash2/MTP speculative decoding, optional LoopCD-Hidden extrapolation (`--loop-cd-omega`), multi-turn snapshot reuse, and full 256K context in `25.39 GiB` (`T=2`) / `26.54 GiB` (`T=3`) on a single 32 GB RTX 5090.
- **OpenAI-compatible HTTP server (`qwengine-serve`)**: Streaming `/v1/chat/completions`, native `/v1/responses` (SSE + sync, reasoning, structured tool calls, multi-turn history merging), `/v1/models`, `/health`, reasoning splitting (`xhigh` / `high` / `low` / `off`), thinking-budget control, XML tool-call parsing, and multi-turn KV/state prefix snapshots.

## Measured Performance (RTX 5090)

Measured on NVIDIA GeForce RTX 5090 (`sm_120a`, CUDA 13.4) with `satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated`, `--kv k8v8`, `--dense fp8`, `--prefill-chunk 4096`:

| Workload | `--spec none` | `--spec auto` (MTP) | `--spec auto` / `dflash` (DFlash2) | DFlash2 Acceptance |
|---|---:|---:|---:|---|
| `coding-turn1` (greedy) | 395.8 tok/s | 765.8 tok/s | **1,144.6 tok/s** (`auto`) | 4.57 a/r (`5.57 tok/rd`) |
| `coding-turn2` (greedy) | 402.4 tok/s | 624.8 tok/s | **694.7 tok/s** (`auto`) | 2.46 a/r (`3.46 tok/rd`) |
| `coding-turn1` (`--sample`) | 330.2 tok/s | — | **882.2 tok/s** (`dflash`, peak 1,032) | 3.34 a/r (`4.34 tok/rd`) |
| `coding-turn2` (`--sample`) | 353.6 tok/s | — | **590.9 tok/s** (`dflash`) | 1.96 a/r (`2.96 tok/rd`) |
| `pp1024+tg256` | 402.4 tok/s | 661.3 tok/s | **1,174.3 tok/s** (`auto`, 11,781 pp) | 5.21 DF / 5.28 lkp |
| `pp4096+tg256` | 381.3 tok/s | 655.5 tok/s | **1,274.4 tok/s** (`auto`, 13,650 pp) | 5.43 DF / 6.54 lkp |
| `pp16384+tg256` | — | 1,453.0 tok/s | **1,434.2 tok/s** (`auto`, 13,321 pp) | 6.76 lkp |
| `pp32768+tg256` | 364.6 tok/s | 1,346.0 tok/s | **1,448.7 tok/s** (`auto`, 13,179 pp) | 7.00 lkp |

- CUDA-graph step latency (`qwengine-profile`): **3,080 us** (`T=1`), **3,697 us** (`T=4 verify+DFlash2`), **4,543 us** (`T=8 verify+DFlash2`, down from `5,276 us` initial integration).
- Cold startup time: **4.1–4.3 s** (including `0.14 s` DFlash2 load from page cache / NVMe).
- VRAM usage (DFlash2): **21.19–21.45 GiB** at 8K–33K ctx, **23.85 GiB** at 256K ctx (`k8v8`, `prefill-chunk 4096`, VRAM-resident `embed_tokens`).

### Recurrent-Depth Looping (`--loop`, RTX 5090 + DFlash2)

| Depth | Adapter VRAM | 32K Ctx VRAM | 256K Ctx VRAM | CUDA-Graph `T=1` | CUDA-Graph `T=8` Verify+DF2 | `coding-turn1` (`--spec auto`) | Real AIME Thinking |
|---|---:|---:|---:|---:|---:|---:|---:|
| `T=1` (off) | `0 MiB` | `21.45 GiB` | `23.85 GiB` | `3,080 us` | `4,543 us` | `718 tok/s` | `652–715 tok/s` |
| `T=2` | `22.5 MiB` | `22.05 GiB` | `25.39 GiB` | `4,071 us` | `6,191 us` | `672 tok/s` | `~530 tok/s` |
| `T=3` | `22.8 MiB` | `22.26 GiB` | `26.54 GiB` | `5,037 us` | `7,776 us` | `558 tok/s` | `410–450 tok/s` |

- Verified bit-exact greedy `T=3` parity across eager (`--spec none --no-cuda-graph`), CUDA-graphed MTP, and CUDA-graphed DFlash2 (`0` char diff), plus exact multi-turn prefix-cache snapshot reuse in `qwengine-serve`.
- On `satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated`, `T=3` preserves abliteration cleanly (`20–21/340` actual refusals vs `23/340` at `T=1`, `Math 20/20`, `Code 12/12`, `MCQ 12/12`) and reaches **100.0% uncapped accuracy across 120 paired AIME 2024+2025 trials** (`105/105` uncapped with MIT Phase-A; `107/120` total / `107/107` uncapped with Stage-2 GSPO RLVR, vs `105/120` / `105/108` at `T=1`).

## Quick Install (RTX 5090, Linux x86_64)

No system CUDA toolkit or Python setup required — the installer pulls a private CUDA 13.4 toolkit via `uv`, builds `qwengine`, installs the P0 NVIDIA profile, and downloads & SHA-256-verifies `satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated` (`46.1 GB`):

```bash
curl -fsSL https://raw.githubusercontent.com/satellitedown/qwengine/main/get.sh | bash
```

In the menu:
1. Choose **1** to install software, build `qwengine`, and download the model (set `QWENGINE_MODEL_DIR=/path/to/existing` beforehand to reuse an existing download).
2. Choose **5** to install the `qwengine` CLI (`~/.local/bin/qwengine`), then manage the server with:
   ```bash
   qwengine start    # starts systemd user unit on http://127.0.0.1:8004/v1 (256K ctx)
   qwengine status   # /health, /v1/models, GPU memory
   qwengine logs -f  # follow server logs
   qwengine stop     # stop and release VRAM
   qwengine update   # pull updates, rebuild, and interactively offer model upgrades
   ```

## Requirements

- NVIDIA Blackwell GPU (`sm_120a`, e.g. RTX 5090 32 GB or RTX PRO 6000 96 GB, >= 32 GB VRAM, driver >= 580)
- >= 32 GB system RAM (64 GB recommended on 32 GB GPUs so the 19.1 GiB PLE table stays hot in the Linux page cache; 48–96+ GB GPUs automatically place PLE in VRAM)
- Linux x86_64, `git`, `curl`, C++20 compiler (GCC <= 16 for CUDA 13.4)

## Manual Build (Developers)

```bash
cmake --preset release -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build -j
```

To build and run the unit & GPU kernel tests:

```bash
cmake --preset dev -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build -j
ctest --preset dev --output-on-failure
```

## Download Checkpoint

```bash
# Abliterated NVFP4 v2 checkpoint (built on Integral Inference's original NVFP4 quant; 0.0082 held-out KL divergence vs base — 3.55x lower than v1)
hf download satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated --local-dir /path/to/qwen4-nvfp4
```

You can also run the original non-abliterated Hessian-calibrated NVFP4 quantization by **Integral Inference** directly: [`Integral-Inference/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4).

Companion imatrix GGUF quantizations (`Q4_K_M`, `Q6_K`, `Q8_0` + `mmproj`) for llama.cpp / Ollama / LM Studio are available at [`satellitedown/Qwen4-35B-A3B-Abliterated-GGUF`](https://huggingface.co/satellitedown/Qwen4-35B-A3B-Abliterated-GGUF).

## Usage

### CLI (`qwengine`)

```bash
./build/apps/qwengine \
  --model-dir /path/to/qwen4-nvfp4 \
  --dflash-dir /path/to/qwen4-dflash2 \
  --prompt "Explain how Gated DeltaNet differs from softmax attention." \
  --reasoning-effort low \
  --max-new 512 \
  --stats
```

Disable thinking with `--no-thinking` or `--reasoning-effort off`. Supported Qwen4 reasoning efforts: `xhigh`, `high` (default), `low`, `off`.

### Recurrent-Depth Looping (`--loop`)

Pass any Open-Channel v4 `loop_adapter_mlx.{safetensors,json}` directory (such as [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)) to `qwengine`, `qwengine-serve`, `qwengine-bench`, or `qwengine-profile`:

```bash
./build/apps/qwengine \
  --model-dir /path/to/qwen4-nvfp4 \
  --dflash-dir /path/to/qwen4-dflash2 \
  --loop /path/to/loop-adapter \
  --loop-depth 3 \
  --prompt "Prove there are infinitely many primes congruent to 3 mod 4." \
  --stats
```

Optional flags: `--loop-depth 1|2|3` (default from adapter JSON), `--loop-cd-omega <float>` (LoopCD-Hidden extrapolation weight, default `0.0`), `--loop-cd-ref first|prev`. For the `qwengine` systemd wrapper, set `QWENGINE_LOOP_DIR`, `QWENGINE_LOOP_DEPTH`, and optionally `QWENGINE_LOOP_CD_OMEGA` in `~/.config/qwengine/env`.

### OpenAI-Compatible Server (`qwengine-serve`)

```bash
./build/apps/qwengine-serve \
  --model-dir /path/to/qwen4-nvfp4 \
  --dflash-dir /path/to/qwen4-dflash2 \
  --host 127.0.0.1 \
  --port 8004 \
  --ctx 262144
```

Exposes:
- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions` (streaming SSE, `reasoning_effort`, `enable_thinking`, `tools`, `timings_per_token`)

### Benchmark (`qwengine-bench`)

```bash
# Two-turn coding chat with DFlash2
./build/apps/qwengine-bench --model-dir /path/to/qwen4-nvfp4 --dflash-dir /path/to/qwen4-dflash2 --coding-chat -r 3 --spec auto

# Prompt-processing + token-generation sweep
./build/apps/qwengine-bench --model-dir /path/to/qwen4-nvfp4 --dflash-dir /path/to/qwen4-dflash2 -p 1024,4096,16384,32768 -n 256 -r 3 --spec auto
```

## Architecture Notes (`Qwen4-35B-A3B`)

- `hidden_size = 2048`, `hc_count = 4` gated-residual streams (`stream_hidden = 8192`, `gr_lowrank = 256`), `vocab_size = 248320`
- 40 decoder layers: 30 Gated DeltaNet layers (`16` QK heads, `32` V heads, `head_dim = 128`, `conv_kernel = 4`) interleaved 3:1 with 10 Qwen Sparse Attention (QSA) layers (`16` Q heads, `2` KV heads, `head_dim = 256`, `rotary_dim = 64`, 4-head block-4 indexer with top-512 blocks)
- MoE in every layer: 256 NVFP4 routed experts (`top_k = 8`, `inter = 512`, softmax renormalized) + BF16→FP8 shared expert (`inter = 512`) with sigmoid gate
- PLE n-gram injection at layer 1 (`16` heads = 8 bigram + 8 trigram × `128` FP8-E4M3, single `weight_scale`, dilated depthwise conv `[t-9, t-6, t-3, t]`)
- 1-layer QSA + MoE MTP head (default when `--dflash-dir` is omitted), or optional 5-layer DFlash2 block-diffusion drafter (`block_size = 8`, `sliding_window = 2048`, target taps at `attn_gr` mix of layers `[20, 24, 28, 32, 36]`, rank-256 candidate selector)

## Credits

- **Original NVFP4 Quantization**: [Integral Inference](https://huggingface.co/Integral-Inference) for the Hessian-calibrated [`Integral-Inference/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4) quantization that [`satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated`](https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated) is built on.
- **Recurrent-Depth Loop Architecture & Adapter**: Jason Titus ([`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B), MIT License) for the Open-Channel v4 loop bridge format and Phase-A adapter.
- **Base Model**: [Qwen](https://huggingface.co/Qwen) for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
