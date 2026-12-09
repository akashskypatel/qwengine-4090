# Qwengine-4090 — Post-Merge Architecture & Optimization Audit

**Status:** read-only source audit of the post-merge fork. The Ada compatibility merge is complete, but `main` remains a portable SM89 build of an Ada/Blackwell-oriented engine—not yet a measured RTX 4090-tuned profile.

| Audit property | Result |
| --- | --- |
| Repository | [akashskypatel/qwengine-4090](https://github.com/akashskypatel/qwengine-4090) |
| Branch | `main` |
| Audited commit | [`2db75e3`](https://github.com/akashskypatel/qwengine-4090/commit/2db75e3576dfd1ca96a9a3e580b14c853a3fc8f5) |
| Ada baseline | [`3ea3f78`](https://github.com/kursadrrr/qwengine-ada/commit/3ea3f784ef815644e46843e65eef962b4d61ea79) (`kursadrrr/qwengine-ada`) |
| Blackwell baseline | [`8123f93`](https://github.com/satellitedown/qwengine/commit/8123f93386e5ad13493c40289d507a54f81858b5) (`satellitedown/qwengine`) |
| Confirmed source delta from Ada merge | `README.md` and `runtime-manifest.json` only, per the supplied review; the merge adds Ada support while retaining many upstream Blackwell schedules and assumptions. |
| Validation | Static source inspection only. No build, test suite, or physical RTX 4090 profiling was performed. |

This update retains the findings in the attached review and adds a few cross-cutting issues exposed by checking how startup planning, persistent state, PLE, and Windows portability interact. Recommendations below are hypotheses until validated on the target GPU.

## 1. Hardware target and practical consequence

| Specification | RTX 4070 Ti Super | RTX 4090 | RTX 5090 (upstream) |
| --- | ---: | ---: | ---: |
| CUDA architecture | SM89 (Ada) | SM89 (Ada) | SM120a (Blackwell) |
| VRAM | 16 GB | 24 GB | 32 GB |
| Streaming multiprocessors | 66 | 128 | 170 |
| Memory bandwidth | 672 GB/s | 1,008 GB/s | 1,792 GB/s |
| L2 cache | 48 MB | 72 MB | 96 MB |
| Programmatic Dependent Launch (PDL) | No | No | Yes |

The 4090 needs no new instruction-set target relative to the 4070 Ti Super: both are SM89. The tuning target is instead a larger GPU with 128 SMs, 24 GB VRAM, 72 MB L2, higher bandwidth, and no PDL. Avoid treating the RTX 4090 as a scaled-up RTX 4070 Ti Super by simply multiplying memory budgets; likewise, do not assume Blackwell launch behavior or 170-SM schedules carry over.

## 2. Updated priority summary

| Priority | Area | Key files |
| --- | --- | --- |
| **P0** | Unified, measured 24 GB placement/residency planner; explicit override safety | `src/model/runtime.cpp`, `src/model/weights.cpp`, `src/model/vision_weights.cpp`, `src/model/state.cpp` |
| **P0** | Native Windows support and dev-path removal | `src/serve/media_loader.cpp`, `src/core/host_memory.cpp`, `src/core/safetensors.cpp`, `src/io/ple_store.cpp`, `src/kernels/moe/moe_cpu_avx512.cpp`, `CMakeLists.txt`, scripts |
| **P1** | 128-SM scheduling: background fold, GR norm, QSA split-K, BF16 and FP8 shapes | `src/model/step_graph.cpp`, `src/kernels/gr/gr.cu`, `src/kernels/qsa/attention.cu`, `src/kernels/linear/*` |
| **P1** | NVFP4 MoE decode occupancy and prefill slice limits | `src/kernels/moe/moe_decode.cu`, `src/kernels/moe/moe_prefill.cu`, `src/kernels/gdn/prefill.cu`, `src/kernels/common/nvfp4_codec.cuh` |
| **P1** | 72 MB L2-aware DFlash2 head choices and accepted-token throughput | `src/kernels/common/l2.cuh`, `src/model/runtime.cpp`, `src/kernels/linear/fp8/shapes/*.cu` |
| **P1** | PDL launch consistency and non-PDL overlap strategy | `src/kernels/moe/moe_decode.cu`, `src/kernels/common/pdl.cuh`, `src/model/step_graph.cpp` |
| **P1/P2 (additional)** | PLE host-mapped/mmap path and its impact on long-context/token throughput | `src/model/runtime.cpp`, `src/io/ple_store.cpp` |
| **P2** | Vision weight residency, attention, and scratch budget | `src/model/vision_weights.cpp`, `src/model/vision_runner.cpp`, `src/kernels/vision/vision_ops.cu` |
| **P2** | Speculation calibration, benchmark coverage, and 4090 launcher profile | `src/engine/speculation.*`, `apps/bench/*`, `scripts/qwengine` |
| **P3** | Hybrid expert placement and multi-request concurrency | `src/model/weights.cpp`, `src/model/step_graph.cpp`, `src/engine/engine.cpp` |

## 3. P0 — Make the 24 GB memory planner authoritative

### Existing findings from the attached review

`src/model/runtime.cpp` estimates state, workspace, draft head, DFlash, dense weights, and a safety margin before `ModelWeights::load()`; `src/model/weights.cpp` then chooses a contiguous prefix of GPU-resident experts. The existing values and gates remain tuned to 16 GB/32 GB profiles rather than a 24 GB 4090:

- Fixed estimates include `480 MiB` safety, `2,400 MiB` dense FP8, `68 MiB` draft, `512 MiB` DFlash, and an offload-pool assumption. These estimates can differ from actual allocations and leave too little room for a display-attached 4090.
- An explicit `--gpu-moe-layers 40` bypasses auto-fit and may fail later when state, workspace, optional weights, or the driver consume the remaining VRAM.
- `embed_tokens` is about 970 MiB, but residency requires `free_vram >= expect_bytes + 4 GiB`. The check also requires all main expert layers already be resident. This can leave useful VRAM idle in partial-residency or offload configurations, while repeated host-mapped embedding gathers remain on the decode path.
- `VisionWeights::load()` always stages roughly 852 MiB in registered host memory, as its log explicitly reports `0 MiB VRAM`.
- The draft-head estimate is fixed at 68 MiB even though supported 49,152-row configurations need substantially more. The 16K/24K alternatives suggested below also need correctly sized estimates.
- The planner calculates a loop-state estimate before adapter metadata is loaded, so actual loop depth/core layout and all optional allocations should be reconciled with the reservation rather than assumed from CLI defaults.

### Additional planner finding: allocation phases do not share one budget

The runtime first estimates and reserves VRAM, then loads `ModelWeights`, followed by vision weights, DFlash weights, loop-adapter weights, the draft head, state, workspace, cuBLASLt, and the expert cache. In particular, DFlash and loop adapter allocations occur after the expert-placement decision, and the draft head is built after the core weight placement. A single up-front estimate is therefore not a sufficient guarantee unless it includes the exact optional allocations and accounts for transient loading peaks. The current catch maps CUDA allocation failures to a general “lower ctx/prefill” message, which does not reveal which budget component caused the failure.

**Recommendation:** use a two-phase planner. First construct a complete allocation ledger from model metadata and resolved options (including actual loop adapter metadata, DFlash, draft vocabulary, vision, KV/indexer state, workspace, MTP, PLE policy, offload pool, and temporary staging). Then place weights using that ledger and verify after every allocation phase with fresh CUDA free-memory queries. Treat explicit layer counts as requests subject to a safe-budget check; if the user opts into unsafe placement, fail with a precise warning and allocation breakdown rather than an unexplained late OOM.

### Additional finding: PLE is necessarily a host/mmap workload on a 4090

The runtime only places the PLE table in VRAM when free memory exceeds the table size plus 2 GiB (`runtime.cpp`); its own comments identify the table as about 19.07 GiB and describe the 32 GB GPU path as mmap-backed. A 24 GB card cannot keep that table in VRAM together with the model, so the 4090 profile must treat PLE host access as a designed path, not as an exceptional fallback. `PleStore` uses random mmap reads, host prefetching, and parallel gathers; the code’s prewarm decision is based on `/proc/meminfo` and file access uses POSIX APIs.

**Recommendation:** preserve host/mmap PLE for the 4090, measure cold-cache and warm-cache behavior separately, and report PLE lookup/gather time and page faults in benchmarks. Make prewarm policy portable and configurable, avoid implying that a 4090 should load the full table into VRAM, and evaluate whether staging, batching, or a more memory-efficient cache materially helps before adding a second PLE representation.

### 24 GB target profiles

| Profile | Context target | Expert placement | KV format | Embeddings / vision |
| --- | --- | --- | --- | --- |
| **Maximum speed** | 32K | Try all 40 main expert layers in VRAM; include MTP only if ledger allows | K8V8 | Place embeddings in VRAM if the measured headroom target remains; vision optional |
| **Balanced** | 128K | Auto-fit; all 40 only if the ledger says safe | K8V8 | Prefer host-pinned when it protects KV/workspace and avoids allocation risk |
| **Long context** | 256K+ | Maximum safe prefix residency plus hybrid offload | K8V4 or K8V8, selected by measured quality/throughput | Host-pinned/mmap |

At 256K, the supplied review estimates K8V4 saves about 570 MiB versus K8V8, including MTP attention cache. Treat this as a useful planner input, not a promise that K8V4 is faster: validate quality and end-to-end throughput at realistic contexts. Do not hard-code a “4090 full 40 layers” guarantee without measuring the actual checkpoint, optional weights, prefill chunk, display use, and driver reservation.

## 4. P0 — Native Windows portability

The attached review’s portability findings remain open and are blockers for a native Windows deployment (not for Linux RTX 4090 performance):

| Component | Source issue | Recommendation |
| --- | --- | --- |
| `src/serve/media_loader.cpp` | Hardcoded `/srv/ssd-large/share/qwengine-ada/.tools/bin/...`; Whisper lookup lacks PATH fallback; POSIX spawn, `/dev/null`, `/tmp`, and slash-only local-path detection | Use PATH plus executable-relative tool discovery; use `CreateProcessW`; handle drive-letter/UNC paths and Unicode; keep a POSIX implementation behind platform guards |
| `CMakeLists.txt` | `QWENGINE_HOST_NATIVE` unconditionally adds `-march=native`, not valid for MSVC | Gate compiler-specific flags; use MSVC `/arch` options only when supported and provide runtime-safe dispatch |
| `src/kernels/moe/moe_cpu_avx512.cpp` | Linux-only CPU topology/affinity logic and Ryzen-specific assumptions | Use Windows topology APIs and affinity APIs; dispatch on runtime CPU features and avoid assuming AVX-512/BF16 on every host |
| `src/core/host_memory.cpp` | Linux mmap, hugepage, and mlock behavior | Add Windows allocation/registration implementation and RAII cleanup |
| `src/core/safetensors.cpp`, `src/io/ple_store.cpp` | POSIX file descriptors, mmap, madvise/pread, `/proc/meminfo`, and compiler prefetch intrinsics | Add Win32 mapping/read-ahead and memory-availability implementations; guard platform-specific prefetch |
| `README.md`, `get.sh`, installers | Upstream repository URLs / shell-only installation | Point to this fork and provide a PowerShell setup path with dependency checks |

Implement a small platform abstraction for mapped files, host-memory pinning, subprocess invocation, and CPU topology rather than scattering OS-specific conditionals throughout the engine. Build and test on Windows early; adding only the installer will not make the core compile.

## 5. P1 — Retune scheduling for 128 SMs

The attached review identified four target-sensitive schedules. The source comments themselves confirm that some values were selected for a 66-SM 4070 Ti Super or a 170-SM 5090.

1. **Background GDN/PLE fold (`bg_fold_ctas_`)** — `step_graph.cpp` uses `max(128, sms - 42)`. This deliberately leaves 42 SMs free on a 170-SM 5090, but launches 128 CTAs on a 128-SM 4090. Measure a proportional budget (for example 86–96 CTAs, or a policy based on main-kernel occupancy) so background work does not starve the critical stream.
2. **GR norm/down** — `gr.cu` sets non-SM120a `kWideRows=4`, which creates 64 CTAs. The source comment explicitly calls out 97% fill on the 66-SM card; on a 128-SM 4090 that is only half as many CTAs as SMs. Add and benchmark `FuseRows=2` (128 CTAs) for the applicable `T=1`, `T=2`, and `T=3..8` dispatches. Validate numerical parity, registers, shared memory, and latency; more CTAs are not automatically faster.
3. **QSA split-K** — the current split ceiling of 33 limits single-token decode with two KV heads to 66 CTAs. Benchmark a ceiling up to 64 and use context-/shape-aware selection to control partial-reduction cost. Confirm scratch sizing, graph capture, and correctness for short as well as long context.
4. **BF16 GEMV tail wave** — the `N=257, K=2048` schedule reportedly launches 129 CTAs for `T >= 2`, barely exceeding a 128-SM wave. Adjust row/CTA tiling only after benchmarking; compare total latency and occupancy rather than targeting exactly one wave at all costs.

In addition, sweep FP8 shape schedules identified in the attached review (including `n8192_k256.cu`, `n2048_k512.cu`, `n512_k2048.cu`, `n2048_k4096.cu`, and the vocabulary head). Record generated CTA counts, registers, shared memory, occupancy, and timings at 128 SMs. Do not assume the specialization file name or Blackwell tuning note alone proves that the 4090 path is poor; benchmark the actual launch path.

## 6. P1 — NVFP4 MoE and prefill slice tuning

- **MoE decode:** the current Blackwell-shaped NVFP4 decode configuration (including 512-thread CTAs in the cited path) should be retained as a correctness baseline, not presumed optimal on Ada. Sweep up/down warp counts, tile sizes, pipelined loads, and multi-token reuse for `T=1..8`; inspect SASS, registers, occupancy, and shared-memory use on SM89. Keep the software NVFP4 decoder initially; expanding experts to FP8 in VRAM would materially affect the 24 GB residency budget and requires a separate measured case.
- **Prefill slicing:** both GDN and MoE use 2048-token maximum slices despite launcher chunks of 4096/8192. Parameterize or increase those limits only after measuring peak workspace and VRAM use for the full transformer step. Acceptance must include no OOM at the target context and fewer total launches/memsets without quality or correctness regressions.
- **Pool semantics:** `ExpertOffloadManager` reuses the expert cache pool as full-layer prefill staging and marks the cache dirty, then rehydrates experts. Preserve this memory-saving design in planning, but include its staging/cache transition and PCIe traffic in both prefill and subsequent decode benchmarks; do not count the same bytes simultaneously as cache and double-buffer capacity.

## 7. P1 — 72 MB L2 and DFlash2 draft head

The 5090-oriented 32K draft vocabulary occupies about 64 MiB in FP8 codes alone, leaving little of the 4090’s 72 MB L2 for scales, activations, and competing requests. The 49,152-row option is about 96 MiB and cannot remain L2-resident. The runtime currently accepts 32K/49K vocabulary files and defaults to 32K; the `n32768_k2048.cu` specialization does not by itself establish the best 4090 vocabulary size.

**Recommendation:** add measured 16K (~32 MiB codes) and 24K (~48 MiB codes) draft vocab options using the existing per-sequence supplement mechanism. Verify vocabulary construction, output coverage, special-token inclusion, and the generic/specialized kernel dispatch. Benchmark DFlash2 by **accepted tokens per second** and end-to-end decode latency, not draft-head latency alone. Sweep L2 eviction/persistence behavior for the 72 MB cache and report cache hit rates where available. Keep 32K/49K available only when measurement justifies them.

## 8. P1/P2 — PDL and overlap on SM89

The shared PDL helper in `src/kernels/common/pdl.cuh` correctly omits the launch attribute when `QWENGINE_ENABLE_PDL=0`, which is the SM89 build. The attached review found a separate launcher in `moe_decode.cu` that can still set `cudaLaunchAttributeProgrammaticStreamSerialization` when its `pdl` argument is true. Consolidate launch setup through the shared helper and test the actual SM89 build path. Acceptance: no unsupported PDL attribute is submitted on SM89, and ordinary launches remain correct.

Since PDL is unavailable on the 4090, treat overlap as an independent design problem. Profile stream dependencies and critical-path gaps first. Then evaluate router/work-preparation fusion, shared/routed expert overlap, and small projection-plus-normalization fusion. CUDA graph capture alone is not evidence that useful overlap is occurring.

## 9. P2 — Vision, speculation, and launcher profile

- **Vision weights:** the vision encoder is currently always kept in pinned host memory and streamed by block. On a 4090, test optional residency or caching only through the unified planner; 852 MiB may be a worthwhile trade for repeated image requests but competes directly with experts, state, and workspace.
- **Vision compute:** the runner caps batches at 8192 patches, and the variable-length attention path uses scalar/warp-dot-product work rather than Tensor Core MMA according to the supplied review. Profile realistic image/video grids first, then decide whether a Tensor Core implementation or a larger patch batch is worth its added code and memory cost.
- **Speculation:** calibrate `T=1..8` priors separately for 4090 full-GPU vs hybrid offload, MTP vs DFlash2, and context/prefill state. Persist per-device priors only after repeatable measurements.
- **Launcher:** document a first-class RTX 4090 profile for context, KV format, prefill chunk, and expert placement. Explain that 32K/128K/256K are different memory/throughput trade-offs and give conservative fallbacks; do not present `--gpu-moe-layers 40` as universally safe.
- **Benchmarks:** report cold start separately from steady-state; include decode tokens/s, prefill tokens/s, accepted tokens/s, peak VRAM, GPU-resident expert count, PLE behavior, and offload PCIe bytes. Record exact driver, CUDA toolkit, clocks/power state, and other GPU processes.

## 10. P3 — Hybrid placement and concurrency

Keep the current prefix-contiguous expert placement and hybrid fallback while full-residency 32K/128K profiles are being characterized. Generalizing to frequency-aware/non-contiguous layer placement complicates segmented graphs and should require evidence from 256K+ profiling. The engine’s one-active-request FIFO remains a separate architecture limit: concurrent agents need independent sequence state, multi-sequence scheduling, and batched routing, not just larger VRAM placement.

## 11. Implementation roadmap and acceptance gates

| Turn | Scope | Acceptance criteria |
| --- | --- | --- |
| **01** | 4090 baseline and reproducibility | Record exact GPU/driver/toolkit, clocks, power, model and options; publish cold/warm prefill, decode, speculation, VRAM and PLE measurements. |
| **02** | Allocation ledger and failure diagnostics | Enumerate persistent, optional, and transient allocations; resolve adapter/draft metadata before placement; report predicted vs actual bytes by category. |
| **03** | Safe 24 GB profiles | Pass repeated startup/inference at 32K, 128K and 256K with display-driver headroom; test explicit layer-count requests and safe failures. |
| **04** | Embedding, vision, and PLE policies | Verify embedding/vision placement decisions against measured free memory; measure PLE warm/cold mmap path and avoid impossible PLE-in-VRAM expectations. |
| **05** | PDL consolidation | SM89 emits zero programmatic-stream-serialization launch attributes; Blackwell behavior remains separately tested. |
| **06** | Background fold and GR 128-SM variants | Benchmark CTA choices and `FuseRows=2`; confirm numerical parity and no critical-stream regression. |
| **07** | QSA split-K and BF16 schedule | Benchmark split ceiling through 64 and eliminate/justify the 129-CTA tail-wave schedule with correctness preserved. |
| **08** | NVFP4 decode tuning | Benchmark tile/warp/load choices at `T=1..8` on Ada; include register/shared-memory data and retain correctness tests. |
| **09** | Prefill slices and chunk profile | Safely test >2048 slice sizes and 4096/8192 chunks; compare launch overhead, workspace peak, and end-to-end prefill. |
| **10** | 72 MB L2 and DFlash2 vocabulary | Compare 16K/24K/32K/49K where supported; select by accepted tokens/s, quality, and memory use. |
| **11** | FP8/vision shape sweep | Re-sweep key 170-SM schedules for 128 SMs; profile image/video workloads and only then prototype Tensor Core attention. |
| **12** | Speculation calibration and docs | Persist validated 4090 priors and document safe 4090 launcher profiles and their trade-offs. |
| **13** | Windows portability | Port file mappings, host memory, PLE, CPU topology/dispatch, media subprocesses, paths, compiler flags, and installers. |
| **14** | Windows build/test and long-context hybrid | Build/test native Windows; pass all registered suites on supported platforms; improve 256K+ offload without full-GPU regression. |

## 12. Final assessment

The fork is at a useful integration point: the Ada merge establishes an SM89-compatible baseline and the Blackwell parent still provides the feature-rich engine. The remaining work is not an instruction-set port. It is to make the 24 GB placement decision reliable, remove 170-SM/96 MB/PDL assumptions from critical paths, and verify the resulting choices on actual Ada hardware.

**Highest leverage for the RTX 4090:**

1. Replace static reservations with a complete allocation ledger and safe placement, including the later DFlash/loop/draft/vision allocations; handle explicit GPU layer overrides safely.
2. Tune the 128-SM critical paths (background fold, GR norm, QSA split-K, BF16/FP8 schedules) with correctness and occupancy measurements.
3. Tune NVFP4 decode and prefill slicing while maintaining the memory advantage of the current expert format.
4. Optimize DFlash2/L2 choices by accepted tokens per second, with shorter draft heads as candidates rather than assumptions.
5. Consolidate PDL launch behavior and develop measured non-PDL overlap; treat PLE mmap access as a first-class 4090 performance path.
6. Address Windows portability as a distinct deployment milestone; it is not required to obtain Linux 4090 performance but requires more than installer changes.

Do **not** claim all 40 expert layers will fit at every context or that any proposed CTA/vocabulary change is faster until measurements include model options, display usage, workspaces, KV state, and optional features. The attached audit’s forecasted gains and this update’s additional hypotheses remain unverified. Validate the seven existing test suites (and any new 4090-specific tests) and benchmark on physical RTX 4090 hardware before promoting defaults.

## Audit scope and limitations

This is a read-only static source audit of [`2db75e3`](https://github.com/akashskypatel/qwengine-4090/commit/2db75e3576dfd1ca96a9a3e580b14c853a3fc8f5), with the supplied review treated as the initial finding set and targeted inspection of the fork’s runtime, weight placement, state, PLE, vision, build, and kernel sources. The repository was not compiled or profiled on a physical RTX 4090. Hardware-specific throughput, OOM margins, occupancy, L2 behavior, and quality impact must be established by tests and benchmarks.
