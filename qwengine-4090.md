# Qwengine-4090 — RTX 4090 Post-Merge Audit

**Updated: December 9, 2026. Audited fork: `d6bbfc889f06817074a512d6c706abfb8ef38c0e`.**

## 1. Final assessment

**The Ada merge supplies the basic RTX 4090 execution path, but the fork is not yet validated or tuned as a 4090 release. The most urgent remaining work is correctness at the intersection of looping, offload, and memory admission. Several mandatory-looking performance changes in the earlier review should instead be controlled experiments.**

The strongest new finding is a conditional silent correctness defect: double-buffered expert prefetch can select the wrong layer's weights during looped prefill. Other concrete findings include an expert-cache minimum that provides 63 slots where 64 are required, a vision workspace admission mismatch, incomplete optional-feature reservations, an experimental A8 path with missing activation widths, and a build-device selection mismatch on mixed Ada/Blackwell machines. The existing MoE PDL launch-policy inconsistency remains open. Each finding below states its triggering conditions; these are not claims that every ordinary text request fails.

The earlier statement that the fork is effectively capped at a 16 GB configuration is incorrect. Placement already queries free CUDA memory and can select all 40 main expert layers on a 4090. The remaining memory problem is that not all allocations and feature combinations share an exact admission decision. Native Windows is a separate deployment project: it is not a prerequisite for improving Linux RTX 4090 operation.

**Recommended order:** fix loop/offload correctness and cache capacity; reconcile optional allocations and multimodal capacity; make deployment select the intended fork and GPU; measure representative 4090 profiles; then tune the kernels and speculative policy that dominate those measurements. Preserve packed NVFP4 experts and the functioning SM89 compatibility paths.

## 2. Audit basis and what the merge already provides

| Item | Verified revision / result |
| --- | --- |
| Fork | [akashskypatel/qwengine-4090][repo-fork], branch `main`, head [`d6bbfc8`][commit-fork] |
| Ada merge | [`2db75e3`][commit-merge], parents `8123f93` and `3ea3f78` |
| Ada source | [kursadrrr/qwengine-ada][repo-ada], head [`3ea3f78`][commit-ada] |
| Original Blackwell source | [satellitedown/qwengine][repo-blackwell], head [`8123f93`][commit-blackwell] |
| Fork versus Ada | Only `README.md`, `runtime-manifest.json`, and the repository audit document differ. Inference code, tests, and build configuration match Ada. |
| Fork versus merge | `d6bbfc8` adds the repository audit document; it does not implement a 4090 source change. |
| Review inputs | The attached earlier report, the revised report already committed to the fork, the three Git histories, implementation source, and NVIDIA primary documentation. |
| Validation performed | Source/call-path review; host compilation and execution of the actual speculation controller; host simulations of staging bookkeeping and cache/layout arithmetic; NVFP4 lookup-table emulation. |
| Validation unavailable | No RTX 4090, CUDA compiler/runtime execution, model checkpoint, full CMake build, CTest run, sanitizer run, or GPU profile was available. No throughput or hardware allocation result is claimed. |

The fork was cloned and origin fetched before inspection. Neither `ORIENTATION.md` nor `AGENTS.md` exists in the inspected tree; the README, fixed model dimensions, runtime, forward composer, state/workspace layouts, and build files provided the architectural entry points. Repository source was not changed by this audit. The source links in this document are pinned to the audited commit, rather than search redirects.

### RTX 4090 constraints

| Property | RTX 4090 consequence |
| --- | --- |
| Compute capability 8.9 / `sm_89` | Already the default release/dev build target. A new architecture port is not required. |
| 128 SMs | Candidate schedules must be measured for this GPU; CTA count is not equivalent to an exclusive allocation of SMs. |
| 24 GB GDDR6X product; the arithmetic tables assume a nominal 24 GiB before reservations | Use `cudaMemGetInfo` and actual allocation plans. Available memory is lower and varies with other GPU use. |
| 72 MiB L2; 1,008 GB/s nominal bandwidth | Cache working sets and streaming traffic matter; nominal fit does not guarantee persistent cache residency. |
| 48 resident warps / SM, 64K 32-bit registers / SM, 100 KiB shared memory / SM, 99 KiB maximum per block | Occupancy and register/shared-memory limits must accompany launch-count tuning. Dynamic shared allocations above 48 KiB require opt-in. |
| No PDL overlapping execution on CC 8.9 | NVIDIA documents PDL overlap beginning at CC 9.0. Ordinary stream/event overlap remains available. |

Hardware sources: [RTX 4090 product specifications][nvidia-4090], [Ada architecture whitepaper, RTX 4090 tables][nvidia-whitepaper], [Ada tuning guide][nvidia-ada], and [PDL guide][nvidia-pdl]. The full AD102 chip's 96 MiB L2 figure must not be substituted for the RTX 4090 product's 72 MiB.

Existing support worth retaining includes SM89 build gates, software NVFP4 decoding, native Ada-compatible FP8/BF16 MMA paths, adaptive free-memory expert placement, prefix-contiguous hybrid offload, segmented graphs for non-looped offload, and shared/routed expert overlap through an auxiliary stream. `Auto` FP8 dispatch currently retains A16 activations. These are existing implementation capabilities, not new roadmap work. See [build gates][build-gates], [NVFP4 codec][codec], [FP8 MMA][mma], [placement][placement], [graph selection][graphs], [existing overlap][overlap], and [A8 policy][a8-policy].

## 3. Findings at a glance

Severity is conditional on the stated configuration. **P0** means a correctness blocker for that configuration; **P1** means a material admission, availability, or compatibility defect; **P2** means a performance policy, experimental path, or optional feature issue. GPU performance improvements remain hypotheses unless measured.

| ID | Priority | Finding | Change from earlier review |
| --- | --- | --- | --- |
| F01 | **P0: loop + offload** | Stale prefetch tags can cause a layer to execute with another layer's expert weights. | **New, independently traced and host-simulated.** |
| F02 | **P1: small cache** | The minimum cache allocation yields 63 slots, but width-8 verification can require 64 distinct experts. The constructor can also exceed the admitted pool budget. | **New.** |
| F03 | **P1: looping** | Adapter-default depth is planned as one pass; actual state may require several additional GiB. | Existing concern made precise and quantified. |
| F04 | **P1: optional memory modes** | The 49K draft-head reservation and BF16 DFlash weight reservation are inaccurate; loading peaks need lifetime-aware accounting. | Corrects the original attribution and adds BF16 case. |
| F05 | **P1: multimodal** | Reducing text prefill size can make otherwise valid images exceed unreserved vision scratch. | **New.** |
| F06 | **P1: launch policy** | The local MoE launcher still emits a PDL attribute in SM89 builds. | Retained, with a narrower claim about driver behavior. |
| F07 | **P1: deployment** | Installer URLs can select another repository; mixed-GPU detection can compile SM120a while serving on a 4090. | URLs retained; mixed-device mismatch is **new**. |
| F08 | **P2: speculation** | Full-GPU Auto DFlash excludes narrower draft widths even when its cost model prefers them. | **New mechanism**, beyond changing startup priors. |
| F09 | **P2: experimental A8** | Advertised A8 shapes reach a quantizer missing current model widths; draft heads also lack A8 implementations. | **New prerequisite** to the proposed A8 experiments. |
| F10 | **P1/P2: host-memory pressure** | Pinning failures have inconsistent fallback behavior and can surface after startup. | Expanded host/WSL finding. |
| F11 | **P2: optional audio/video** | The transcription helper is not supplied; absent/failing helpers silently omit audio. | Extends the known developer-path issue. |

### F01 — Looped offloaded prefill can use the wrong expert layer

**Trigger:** loop core `[12,28)`, depth 3, `gpu_moe_layers=27`, a long prefill call with `T > 96`, and an expert pool large enough for two layers. The default 900 MiB pool meets that condition. Layer numbers here are zero-based.

`Forward::all_layers()` repeats the core before entering the coda. Because layers 0–26 are resident, the offloaded calls are **27 → 27 → 27 → 28**. `Forward::moe()` nevertheless requests lookahead for `l+1` after each call. On a staging miss, the manager overwrites the chosen buffer without clearing its previous `prefetched_layer_` tag. It also waits for old compute completion without waiting for a pending prefetch writer to that same buffer. Evidence: [prefill successor choice][prefill-successor], [loop order][loop-order], and [double-buffer handling][prefill-staging].

The stale-tag failure is deterministic even under a schedule in which every transfer finishes before the next call:

| Operation | Buffer selected | Actual buffer contents after operation | Prefetch tags after operation |
| --- | ---: | --- | --- |
| Layer 27, pass 0 | 0 | `[27, 28]` | `[-1, 28]` |
| Layer 27, pass 1 | 1 | `[28, 27]` | `[28, 28]` |
| Layer 27, pass 2 | 0 | `[27, 28]` | `[28, 28]` |
| Layer 28, coda | **0, apparent hit** | **Buffer 0 still contains layer 27** | The old tag is consumed |

A host simulation of the actual branch logic reproduced `requested=28, actual=27`. Waiting for the earlier prefetch event does not restore overwritten data. The separate cross-stream writer-ordering gap can also produce a race. Graph disabling for looped hybrid decode does not protect this eager prefill path.

**Recommendation:** give each staging buffer a valid layer identity and producer/consumer completion state. Invalidate identity before replacement and order replacement after both prior compute and any pending DMA writer. Make lookahead follow the actual loop successor, or conservatively disable lookahead for nonsequential execution until that optimization is implemented. Clearing the tag alone does not resolve the writer-ordering problem.

**Acceptance:** a focused test with distinct layer-27/layer-28 expert weights, `T=97` or 128, Cache mode and a 900 MiB pool; replay `27 → 27 → 27 → 28` and compare every result with a single-buffer/direct reference. Then validate actual depth-3 looped generation, depth 2, ordinary sequential prefill, and repeated chunks. Treat looped double-buffered offload as unqualified until this is fixed and GPU-validated.

### F02 — Cache minimum and admitted pool budget disagree

The exact layout function computes `bytes_for_slots(64) = 113,246,976 bytes` (108.000732 MiB). The inverse capacity function subtracts another 2,048 bytes for alignment and reports **63 slots**. The constructor uses that exact minimum and then the conservative inverse. See [cache layout and constructor][cache-layout].

With an offloaded layer, Cache mode, and width 8, eight routes per token can require 64 distinct experts. Existing hits and loaded misses are pinned for that batch; the final miss can then reach `no unpinned cache slot available`. This can occur with an explicit cache budget of 0–108 MiB or a budget clamped to the minimum. This is a valid routing pattern, even if adjacent tokens commonly share experts. See [victim selection][cache-victim] and [cache decode][cache-decode].

There is a second contract issue: runtime clamps the pool against remaining free VRAM, but the cache constructor can silently increase it to its minimum afterward. The public option's description of zero as disabling cache also does not match Cache-mode construction. See [pool admission][pool-admission] and [public options][engine-options].

**Recommendation:** use one exact layout/capacity contract, include minimum viable cache capacity in admission, and reject or select a documented fallback before allocating when the budget is insufficient. Opportunistic Hybrid promotion should be allowed to decline a promotion when all slots are pinned.

**Acceptance:** pure host boundary checks for 0/63/64/65 slots and exact byte limits; a GPU width-8 case with 64 distinct experts; a small Hybrid cache with all slots pinned; no downstream allocation exceeding its admitted budget.

### F03 — Loop metadata must be resolved before placement

`loop_depth=0` means adapter default, but the preliminary plan uses one pass unless an explicit depth greater than one is supplied. The adapter is loaded later, and actual state is allocated using its resolved depth and core range. Explicit depth alone is also insufficient when the adapter changes the default core range. See [preliminary plan][runtime-plan], [loop metadata][loop-metadata], and [actual state allocation][runtime-allocate].

For a three-pass adapter with core `[12,28)` and K8V8, the one-pass estimate omits approximately **423.33 MiB at 32K, 1,245.33 MiB at 128K, and 2,341.33 MiB at 256K** of persistent state. These numbers come from [state layout][state-layout], not a GPU run. The small adapter weight file is not the dominant loop memory cost. Loop scratch rank and adapter weights also belong in the same plan.

**Recommendation:** parse and validate adapter metadata and weight layout first, then share the same resolved `StateOptions` and `WorkspaceOptions` between planning and allocation. Do not substitute a universal depth of three. Account separately for the performance fact that looping plus offload currently disables CUDA graphs; redesigning those graphs is a later task after correctness. See [graph selection][graphs].

**Acceptance:** adapter-default depth 3, explicit depths 2/3, supported nondefault core ranges and ranks all produce matching planned/allocated sizes; constrained budgets select fewer resident layers or fail before loading a nearly full model.

### F04 — Separate draft vocabulary, drafter weights, and loading peaks

The earlier report incorrectly attributed the 49K vocabulary underestimate to `dflash_est=512 MiB`. The vocabulary affects the **separate `draft_est=68 MiB`** reservation. Exact head storage is `rows × (2048 FP8 code bytes + 2 scale bytes + 4 ID-map bytes)`: **64.1875 MiB at 32,768 rows** and **96.28125 MiB at 49,152 rows**. See [runtime draft selection][draft-select] and [head allocation][draft-allocation].

DFlash2 weights themselves occupy approximately **498.90 MiB** in FP8 mode, so 512 MiB is reasonably close for that mode. With `dense_bf16`, the loader keeps FP8 data and adds BF16 matrix copies, reaching approximately **1,008.90 MiB**. The unchanged 512 MiB reserve is then short by about **496.90 MiB**. A temporary DFlash loading buffer adds about **121.25 MiB** during a different allocation phase. See [DFlash layout and loading][dflash-layout].

This disagreement can consume intended headroom, shrink the offload pool or its staging capability, or cause a later OOM; it does not imply every configuration fails. Add exact byte-plan functions for these existing layouts and account for peak lifetimes rather than summing all temporaries into steady-state use. Explicit `--gpu-moe-layers` requests should be checked against the same complete budget.

### F05 — Vision capacity is missing from workspace admission

The shared stage region is the maximum of text-model stages. Vision later reuses it, but its requirements are absent from that maximum. The runtime accepts small text chunks, constructs a vision runner when weights exist, and discovers the mismatch only when encoding. See [workspace stages][workspace-stages], [vision runtime handoff][vision-handoff], and [vision scratch calculation][vision-scratch].

Source-derived examples for `--ctx 32768`, no DFlash or loop, on the 128-SM schedule:

| Text prefill chunk | Allocated shared stage | Image accepted by default preprocessing | Encoder consequence |
| --- | ---: | --- | --- |
| 512 | 56.376 MiB | 256 × 256, 256 patches | Minimum vision scratch requires 62.380 MiB; encoding fails. |
| 1,024 | 112.752 MiB | 1,024 × 1,024, 4,096 patches | The chosen capacity is only 2,048 patches; this frame requires 120.311 MiB. |

The image defaults accept these sizes. Separately, raising `QWENGINE_MAX_IMAGE_PIXELS` to 4,194,304 can admit a 16,384-patch image while the encoder still caps batches at 8,192. See [image preprocessing][image-preprocess] and [frame admission][vision-admission]. These are allocation/control-flow proofs, not observed GPU failures.

**Recommendation:** put a declared maximum vision-frame requirement into the shared workspace maximum and planner, independently of text chunk size. Expose that capacity to preprocessing so it can resize or reject inputs consistently. Let explicit text-only profiles omit the reserve. Arbitrarily splitting a spatial frame would change full-frame attention semantics and is not an equivalent fix.

### F06 — The MoE PDL policy leak remains live

The local launcher in `moe_decode.cu` sets `cudaLaunchAttributeProgrammaticStreamSerialization` when its boolean argument is true, ignoring `QWENGINE_ENABLE_PDL`. The router and normal routed-expert paths reach it. The common launcher correctly omits the attribute on SM89. See [local MoE launcher][moe-pdl], [common launch helper][common-pdl], and [forward call sites][overlap].

**Recommendation:** consolidate the launch policy and preserve per-call false opt-outs on Blackwell. Verify eager and graph paths emit no PDL attribute for SM89. NVIDIA documents overlap only for CC 9.0 and later; this audit establishes inconsistent capability gating, not a particular driver's failure mode or universal 4090 startup failure. See [NVIDIA PDL specification][nvidia-pdl].

### F07 — Installation must target this fork and the selected device

The README Quick Start fetches Blackwell upstream, while `get.sh` clones the Ada repository. These are functional installation-routing errors for a user expecting this fork, not merely branding. Updating an already-cloned fork through its actual origin is a different path and is already appropriate. See [README installer][readme-install], [bootstrap repository][bootstrap], and [update path][update-path].

The installer also selects `120a` if **any** qualifying Blackwell GPU is present. The engine independently selects its configured CUDA device, defaulting to device 0. A host with device 0 = RTX 4090 and another Blackwell card can therefore build an SM120a-only executable and launch it on the 4090. See [installer GPU selection][install-gpu], [compile invocation][install-build], and [runtime device selection][engine-start].

**Recommendation:** fix repository routing in one small change; then make build architecture/device selection explicit and consistent, including CUDA visibility/ordinal handling, and reject an incompatible executable/device before large allocations. A single-4090 host already selects SM89. Do not suggest `89;120a` as an immediate fix: current CMake accepts one architecture and uses global target macros.

### F08 — Full-GPU Auto DFlash does not explore shorter widths

The controller already learns latency and acceptance; the 5090 constants are startup priors, not permanently fixed timings. However, `pin_full_dflash = dflash_mode && !hybrid_offload_` excludes shorter DFlash widths in Auto mode and suppresses adjacent-width probing while a speculative source remains selected. Warmup likewise initially captures only widths 1 and 8 for full-GPU DFlash. See [controller selection][spec-choice], [online learning][spec-learning], and [graph warmup][graph-warmup].

A host test compiled the repository's actual `speculation.cpp`. After 100 observations accepting two of seven offered drafts, a full-GPU Auto controller selected **7 drafts**, although its own `expected_value()` ranked **2 drafts** highest. The offload controller selected 2 in the corresponding test. This demonstrates a policy restriction; it is not a measured 4090 throughput gain.

**Recommendation:** allow a measured full-GPU Auto policy to compare shorter widths and account for warmed graph availability. Preserve the semantics of explicitly forced DFlash mode. Evaluate accepted target tokens per wall-clock second across code, prose, tool calls and multilingual prompts; changing `kBaseSeconds` alone does not remove this restriction.

### F09 — Selective A8 work needs an implementation repair first

`launch_fp8_a8_quantize()` supports only `K=384,640,2560,6144,10240`. Current registered model shapes also require `K=256,512,2048,4096,8192`. Setting the **C++ API** `RuntimeOptions::fp8_path=A8` bypasses fused GR and reaches the `(N=256,K=8192)` shape, whose A8 wrapper calls that quantizer and throws `unsupported K`. There is **no current `--fp8-path` CLI flag**. See [quantizer dispatch][a8-quantizer], [linear dispatch][linear-dispatch], [GR path][gr-forward], and [A8 shape wrapper][a8-wrapper].

Auto remains on A16 and avoids this defect. After adding widths, a global forced-A8 policy would still encounter A16-only draft heads; the full LM head has an explicit Auto override, but short draft heads do not. Repair quantizer/registry coverage and define per-shape behavior before any A8 quality/performance experiment. Keep A16 as the reference and enable no new precision default solely because Ada supports FP8 Tensor Cores.

### F10 — Host memory needs a declared fallback contract

Host registration can fail without throwing inside `HostRegion`. The embedding loader then rejects startup if its approximately 970 MiB table cannot be registered. Offloaded experts can remain pageable, but a pool smaller than one full expert layer uses UVA for long prefill and rejects null mapped pointers later. Vision ignores registration failure and still logs pinned storage, although asynchronous overlap may no longer hold. See [host registration][host-register], [embedding registration][embedding], [expert registration][expert-register], [UVA fallback][prefill-uva], and [vision loading][vision-load].

**Recommendation:** plan pinned/ordinary host RAM separately from VRAM, expose actual memory kinds, and either provide bounded pinned staging or reject unsupported combinations before accepting requests. Fault-inject registration failure and exercise long prefill, not just startup. This matters particularly when validating WSL: NVIDIA documents limited pinned-system-memory availability, but does not establish that every `cudaHostRegister` call is unsupported. See [WSL limitations][nvidia-wsl].

### F11 — The media-helper issue is more than path discovery

The repository does not supply or install `qwengine-transcribe`. Discovery checks an environment override and the Ada developer's absolute path; missing or failing transcription returns an empty transcript. Video can consequently proceed without its audio contribution. The installer also does not provision ffmpeg/ffprobe. See [helper discovery][media-discovery], [transcription failure handling][media-transcribe], and [video handling][media-video].

Provide/document the helper and dependency contract, capability reporting, and explicit unavailable/error behavior for requested audio. If a chosen helper uses GPU memory, include that in the deployment budget. This is an optional multimodal deployment issue, not a prerequisite for text-only 4090 tuning.

## 4. Corrected 24 GiB placement recommendations

### 4.1 A complete allocation ledger, using existing layout functions

Keep the existing exact state/workspace sizing and extend it to resolve every enabled feature before choosing resident expert layers. The ledger should distinguish persistent device weights, persistent state, aliased workspace, expert staging/cache, graph/runner overhead, temporary loading peaks, pinned host allocations, and ordinary host/page-cache working sets. Reuse the allocation layouts as the source of byte counts; avoid maintaining a second independent set of constants.

The current 480 MiB safety estimate and late free-memory queries do not make allocation phases share a contract. Explicit layer counts bypass auto-fit, the pool can be grown after admission, and the embedding decision uses a separate fixed gate. An admission result should show the requested configuration, actual/resolved feature sizes, chosen residency, peak phase, and remaining headroom. Reject infeasible explicit requests early with that breakdown. A configurable reserve must be validated on the target operating system and display workload; no fixed margin can guarantee immunity to other processes allocating VRAM concurrently. See [preplan][runtime-plan], [placement][placement], and [late pool sizing][pool-admission].

### 4.2 Source-derived resident subtotals

Assumptions: fixed model architecture; FP8 dense weights; all 40 main expert layers in VRAM; `prefill_chunk=4096`; 16 logit rows; K8V8; no loop; host embeddings, host vision weights and host PLE. MTP includes its additional expert layer and 32K short head. DFlash2 replaces MTP and includes a 32K short head.

**These are arithmetic subtotals, not measured CUDA or `nvidia-smi` usage and not a fit guarantee.** They exclude CUDA context/driver/graph allocation, allocator overhead, temporary load buffers and approximately 0.982 MiB of StepRunner device buffers. Vision reuses the existing stage scratch at these settings. Numbers use binary units and a nominal 24 GiB physical budget.

| Mode | Context | State MiB | Workspace MiB | Resident subtotal GiB | Subtotal if 970 MiB embeddings were added |
| --- | ---: | ---: | ---: | ---: | ---: |
| No speculation | 32K | 417.331 | 613.242 | 20.085 | 21.032 GiB |
| No speculation | 128K | 1,444.831 | 613.242 | 21.088 | 22.036 GiB |
| No speculation | 256K | 2,814.831 | 613.242 | 22.426 | 23.374 GiB |
| MTP | 32K | 451.585 | 741.289 | 20.780 | 21.727 GiB |
| MTP | 128K | 1,581.835 | 741.289 | 21.883 | 22.831 GiB |
| MTP | 256K | 3,088.835 | 741.289 | 23.355 | **24.302 GiB** |
| DFlash2 | 32K | 427.331 | 665.719 | 20.696 | 21.643 GiB |
| DFlash2 | 128K | 1,454.831 | 665.719 | 21.699 | 22.647 GiB |
| DFlash2 | 256K | 2,824.831 | 665.719 | 23.037 | **23.984 GiB** |

The underlying layouts are [dense weights][dense-layout], [expert layers][expert-layout], [state][state-layout], [workspace][workspace-all], [GDN storage][gdn-storage], [KV/indexer storage][kv-storage], [indexer sizes][indexer-size], [sampling scratch][sampling-layout], and [DFlash weights][dflash-layout]. Values were independently recalculated from these formulas. Actual target measurements must replace arithmetic when selecting shipped defaults.

At 256K, the MTP configuration exceeds physical capacity if embeddings are added. DFlash2 plus embeddings leaves only about 16 MiB before the excluded overhead and is unsuitable as a default. Conversely, 32K and some 128K configurations have a credible opportunity for optional embedding residency. Reducing context can preserve full expert residency and improve latency, but that benefit must be measured rather than assumed from byte counts alone.

### 4.3 The embedding gate is real; a blanket removal is unsafe

The 970 MiB embedding is allowed in VRAM only after all 40 main expert layers have been placed and when at least `970 MiB + 4 GiB = 5,066 MiB` remains. Without MTP, exact dense weights consume about 2,256.283 MiB and the 40 expert layers consume 17,280.117 MiB. The 128 MiB temporary device stage is still live at this decision. Even an initially empty nominal 24 GiB device therefore has at most **4,911.600 MiB** free there. With MTP or BF16 copies it has less; with offloaded main layers the separate all-40 condition fails. Thus the current path does keep embeddings on the host for this fixed architecture on a nominal 24 GiB card. See [dense layout and stage][dense-layout] and [embedding gate][embedding].

Replace the fixed gate with optional residency admitted by the complete budget. Prefer preserving resident routed experts over moving an embedding table without evidence: embedding gathers access selected rows, whereas offloading an expert layer changes a much larger compute/transfer path. Benchmark embedding residency independently at short contexts before making it default.

### 4.4 Correct K8V4 accounting

At 262,144 tokens, the pure attention KV planes occupy:

| Cache set | K8V8 | K8V4 | Saving |
| --- | ---: | ---: | ---: |
| Ten target QSA caches: no MTP, including DFlash2 mode | 2,580 MiB | 2,010 MiB | **570 MiB** |
| Eleven caches including MTP | 2,838 MiB | 2,211 MiB | **627 MiB** |

Indexer block keys add approximately 160 MiB or 176 MiB respectively, plus small rings; other GDN, PLE and DFlash state is separate. The earlier approximate 2.68/2.12 GiB figures describe ten caches plus indexers, not an MTP-inclusive cache set. See [state cache count][state-layout], [KV planes][kv-storage], and [indexer sizes][indexer-size].

K8V4 can free enough space for another approximately 432 MiB expert layer, but that is conditional on all other allocations and integer placement boundaries. Its quality and decode cost require validation; reduced capacity does not itself prove higher throughput on Ada's software FP4 path.

### 4.5 PLE, vision, and host RAM

Keeping all routed expert layers resident does **not** make the entire model GPU resident. The roughly 19 GiB PLE table remains a host/mmap workload for the normal 4090 profiles. The current design gathers about 2,048 bytes of PLE rows per input token; it does not transfer the whole table per step. Its important risks are random host access, page faults, page-cache availability, and cold versus warm behavior. See [PLE placement][ple-placement], [PLE gather][ple-gather], and [step gather timing][step-gather].

The roughly 851.8 MiB vision weight set is streamed through existing double buffering and shared stage scratch. Optional VRAM residency may benefit repeated multimodal workloads, but it competes with expert/KV residency and should follow a measured workload-specific choice. It is not a P0 requirement for text decoding. See [vision loading][vision-load] and [vision streaming][vision-streaming].

Session snapshots are host-pinned, not VRAM allocations. Six slots without loops require approximately 369.56 MiB with MTP or 429.53 MiB with DFlash2 and are allocated lazily. Include them in host-memory planning alongside PLE, embeddings, vision and overflow experts. See [snapshot allocation][snapshots] and [snapshot regions][snapshot-regions].

### 4.6 Profiles to validate, not promises to ship

| Candidate profile | Initial validation target | Admission and residency policy |
| --- | --- | --- |
| Low latency | 32K, K8V8, FP8 dense, compare no-spec/MTP/DFlash2 | Attempt all main experts; separately test embedding residency. Loop off initially. |
| General use | 128K, K8V8, compare MTP/DFlash2 | All main experts only when the complete ledger and measured reserve permit; vision capacity explicit. |
| Long context | 256K within checkpoint limits, compare K8V8/K8V4 | Auto-fit expert layers; retain host embeddings if needed; validate offload correctness and host bandwidth. |
| Looped reasoning | Depth 2 or 3, resolved adapter metadata | Separate budget and correctness gate; qualify full-resident and offloaded cases independently. |

Larger contexts should be considered only within `max_position_embeddings` and a validated memory/quality envelope. The indexer has a fallback above its bitmap fast-path limit, so that limit alone is not proof that larger contexts are unsupported. The old generic “256K+” recommendation was too broad for an unmeasured 24 GiB profile.

## 5. Corrections to performance and portability recommendations

### 5.1 Scheduling changes should be experiments with explicit hypotheses

| Earlier recommendation | Corrected assessment | Useful experiment |
| --- | --- | --- |
| 128 background fold CTAs occupy every 4090 SM and leave no room for foreground work. | A grid does not reserve SMs. The fold is a grid-stride, zero-shared-memory/zero-barrier kernel with `__launch_bounds__(128,4)`. Nor does 128 CTAs on 170 SMs guarantee exactly 42 reserved SMs. | Compare 86/96/128 CTAs using whole-step critical-path timing and actual concurrent residency. [Source][fold-kernel] |
| QSA `kMaxSplits=33` should simply become 64. | The cap reflects 32-key chunks of at most 2,051 selected keys, and runtime SM count is already consulted. With 65 chunks, both 33 and 64 splits use `ceil(chunks/splits)=2`, producing only 33 nonempty splits. A cap-only change creates 31 empty splits per KV head at those positions. | Evaluate balanced chunk ranges together with split policy and workspace sizing. Cover 2,048 versus 2,049–2,051 keys and short contexts. [Partition][qsa-partition], [policy][qsa-policy] |
| The BF16 router's 129 CTAs force a second wave with 127 idle SMs. | The 256-thread blocks may have multiple-block residency; the claim requires register/occupancy evidence. Changing `KS` affects threads per block, not grid count. | Benchmark row tiling and real occupancy, retaining the current schedule as a control. [Source][bf16-schedule] |
| GR needs `FuseRows=2` as a fix. | The current 64-CTA grid is confirmed. Doubling CTAs may help 128 SMs, but also duplicates normalization/input loads. T=1 and T=2 use explicit variants, so editing `kWideRows` alone misses them. | Add a selectable variant and check applicable T=1–16 paths, both injection modes, numerical parity, registers and latency. [Source][gr-schedule] |
| 2,048-token prefill slices underutilize a 4090 and should be increased. | GDN already launches 1,024 prepare CTAs and 256 scan CTAs at 2,048 tokens. Increasing the slice length does not enlarge the scan grid. Caps deliberately bound workspace. | Tune GDN and MoE separately after memory admission is reliable. [GDN][gdn-prefill], [MoE][moe-prefill] |
| Implement shared/routed expert overlap to compensate for absent PDL. | This overlap already exists through `aux_stream` with an event join before combination. | Profile and retune existing overlap; add fusions only for a demonstrated remaining dependency/launch bottleneck. [Source][overlap] |
| `l2.cuh` requires conversion from 96 MiB to 72 MiB. | It provides cache-policy hints, not a fixed-size cache allocation. The draft-head specialization uses default cache behavior. | Measure hit behavior and interference before changing hints. [Policy helper][l2-policy], [draft shape][draft-shape] |
| Add 16K/24K draft heads because they will fit L2. | Nominal fit is insufficient to guarantee residency; smaller vocabularies can reduce acceptance. | Preserve 32K/49K, add smaller options only if the head is a measured bottleneck, and judge accepted tokens/second plus language/token coverage. |

The QSA example is particularly important: for 2,051 keys there are `ceil(2051/32)=65` chunks. With either 33 or 64 splits, the current partition gives two chunks per split; only `ceil(65/2)=33` splits do useful work. At exactly 2,048 keys, the behavior differs. A position-dependent effect like this must be captured by the benchmark, not hidden in an average.

### 5.2 Prefill scratch growth must enter the same memory decision

Source-derived **individual kernel scratch** sizes are shown below. The 4,096- and 8,192-token rows are projected allocations **if the internal slice caps are increased**. The current workspace functions clamp to 2,048 even when the outer prefill chunk is larger.

| Internal slice | GDN scratch | MoE scratch |
| --- | ---: | ---: |
| 2,048 | 112.504 MiB | 80.257 MiB |
| 4,096 | 225.008 MiB | 160.509 MiB |
| 8,192 | 450.016 MiB | 321.013 MiB |

These are not amounts to add blindly: text stages share an aliased region, and the outer chunk also sizes live projection/activation buffers. A faster kernel that forces an extra expert layer into host memory can lose end-to-end throughput. Keep layout functions and execution slice caps synchronized. Validate boundary/tail cases around 2,048 and 4,096 before choosing a larger default. See [GDN layout and slicing][gdn-prefill], [MoE layout and slicing][moe-prefill], and [workspace aliasing][workspace-stages].

### 5.3 CPU and operating-system scope

AVX-512 is not a prerequisite for using a 4090. A scalar CPU implementation exists, and Auto chooses Cache when the build lacks AVX-512 BF16. The actual issue is that feature selection is compile-time and `-march=native` applies globally to C++ sources. A same-machine source build has a viable fallback; moving that binary to a weaker CPU can be unsafe. Portable binaries need isolated ISA-specific compilation and runtime dispatch or a clearly non-native build profile. An AVX2 backend is a separate performance option. See [CPU compile gates][cpu-gates], [CPU fallback][cpu-fallback], [feature reporting][cpu-topology], and [offload mode resolution][cache-layout].

Linux topology discovery reads physical core/package IDs. The `hardware_concurrency()/2` assumption is a fallback when discovery fails, not the normal Linux Intel behavior. Affinity/cpuset-aware enumeration remains useful for constrained hosts.

**Native Windows remains optional unless it is an intended deployment target.** A real port needs separate work on file access, host allocation/registration, CPU topology and intrinsics, subprocess/path handling, compiler flags, and installation. Correct the earlier API descriptions: `safetensors.cpp` uses `open`/`pread`/`posix_fadvise`, while PLE uses mmap; `host_memory.cpp` uses mmap/madvise/CUDA registration and does not call `mlock`. Windows large pages should be optional rather than a normal-operation privilege requirement. See [file I/O][file-io], [host memory][host-register], [CPU intrinsics][cpu-pause], and [PLE prefetch][ple-gather].

WSL should be tested as its own deployment target, especially for pinned-memory pressure and transfer overlap. It is neither a native Windows port nor an automatically proven substitute for native Linux. [NVIDIA WSL limitations][nvidia-wsl]

## 6. Implementation roadmap and handoff

The sequence below replaces the earlier broad turns. Each row is intended to be independently reviewable. Finish the relevant correctness work before accepting performance results from that configuration. Optional experiments are not unconditional requirements to complete a 4090 release.

### 6.1 Required remediation sequence

| Turn | Narrow scope | Required evidence / completion condition |
| --- | --- | --- |
| **T00** | Record a stock 4090 reference and preserve reproducers. | Commit, checkpoint/drafter/adapter revisions, GPU/driver/toolkit/CPU/OS, actual free VRAM, placement and enabled features; retain the F01/F02 host traces. Run a basic non-looped smoke test if target hardware is available. |
| **T01** | Repair double-buffer ownership and ordering for nonsequential prefill. | F01 sequence uses the correct weights at every call; both producer and consumer completion are respected. Add the narrow GPU comparison, with sequential and repeated-call controls. No scheduler tuning in this turn. |
| **T02** | Repair expert-cache layout/capacity and budget contract. | Exact slot round-trips, 64 distinct routed experts at width 8, all-pinned promotion behavior, and early rejection/fallback for insufficient budget. |
| **T03** | Centralize MoE PDL gating. | SM89 launches omit the attribute in eager/graph paths; Blackwell retains per-call true/false behavior and numerical parity. |
| **T04** | Resolve loop metadata before placement. | One resolved state/workspace description is used for estimate and allocation across default/explicit depths and nondefault core ranges. |
| **T05** | Expose exact optional-weight and draft-head byte plans. | 32K/49K heads and FP8/BF16 DFlash layouts match allocated bytes; temporary load buffers are identified by lifetime. |
| **T06** | Make existing placement/admission consume those resolved budgets. | Auto placement and explicit layer requests use one ledger; no later cache growth bypasses it; failed admission identifies the limiting component/phase. |
| **T07** | Add vision scratch capacity to admission and preprocessing. | The F05 low-chunk examples encode with a qualified reserve or are rejected/resized consistently before scheduling; no unsafe frame splitting. |
| **T08** | Make host registration state explicit and reject unsupported fallback combinations early. | Fault-injected failures produce accurate logs and no null-UVA request path. Implement bounded staging as a separate followup if required for the chosen platform. |
| **T09** | Correct bootstrap/Quick Start repository routing. | Fresh installation resolves this fork and its pinned manifest; existing-origin update behavior remains valid. |
| **T10** | Align selected CUDA device with the single-architecture build. | Both Ada/Blackwell inventory orders and explicit overrides select consistently; mismatch fails before model allocations. |

T01–T03 are independent bounded fixes after the initial reference is recorded. T04 and T05 feed T06; T07 and T08 must be reflected in the final admitted feature set. Deployment changes can proceed independently of kernel work. A GPU-unavailable environment can implement and host-test the pure layout/state contracts, but cannot mark the hardware acceptance criteria complete.

### 6.2 Conditional 4090 optimization queue

Start each experiment from the corrected baseline, change one policy/kernel family at a time, and keep it only if it improves the relevant workload without correctness or quality regression.

| Turn | Experiment | Decision criterion |
| --- | --- | --- |
| **E01** | Optional embedding residency at 32K, then 128K. | Better end-to-end latency while preserving the admitted reserve and resident expert count; retain host mode. |
| **E02** | Full-GPU Auto DFlash width selection and warmed graph coverage. | Compare width-appropriate cost/acceptance decisions against fixed-full-width behavior; preserve explicit forced mode. |
| **E03** | GR `FuseRows=2` selectable variant. | Parity and lower latency across relevant widths/injection variants, with register/spill data. |
| **E04** | QSA balanced chunk partition and split policy. | All sparse-list tails, short contexts, KV formats and graph replay remain correct; useful work and merge cost improve end-to-end. |
| **E05** | Background fold CTA sweep. | Reduced verify-step critical path, not merely a lower standalone fold time. |
| **E06** | One NVFP4 MoE decode kernel variant per turn: first up, then down/combine. | T=1–8 numerical/reference checks, register/shared-memory/occupancy evidence and improved whole-step timing; packed expert representation retained. |
| **E07** | GDN internal prefill slice policy. | Boundary/tail equivalence and improved prompt latency within the memory plan. |
| **E08** | MoE internal prefill slice policy. | Independent boundary/routing equivalence and prompt latency/peak-memory results; no unintended expert offload. |
| **E09** | One measured-hot BF16 or FP8 shape schedule per turn. | Shape-level improvement survives full-model benchmarks. Do not resweep every shape in one implementation turn. |
| **E10** | Repair A8 quantizer/registry coverage; evaluate selective A8 in a later turn. | All advertised widths execute, A16-only heads have explicit behavior, and quality gates pass before enabling any default. |
| **E11** | Smaller draft vocabulary or L2-policy experiment, if profiling justifies it. | Accepted tokens/second, special-token correctness and multilingual/tool-call coverage improve; retain existing vocabularies. |
| **E12** | Publish measured 4090 profiles and launcher defaults. | Report memory peaks, actual placement, quality, cold/warm prompt behavior and repeated-run throughput for the selected feature combinations. |

### 6.3 Separate optional projects

Vision weight residency and Tensor Core vision attention should be separate turns, after F05 is resolved and multimodal measurements establish the bottleneck. Audio/video dependency completion is another independent deployment task. A native Windows track should split file I/O, host memory, CPU portability, subprocess/path handling, and build/installer work into separately tested changes.

Frequency-aware non-prefix expert placement, graph support for looped hybrid execution, and multi-request continuous batching are architectural followups. They are not required to establish a sound single-request RTX 4090 profile. The current queue processes one active request and the offload graph split depends on a resident prefix. See [engine queue][engine-queue] and [graph structure][graphs].

## 7. Validation needed to qualify the result

The seven registered test executables are useful starting points, but passing them is not equivalent to complete model, feature-combination or 4090 validation. This is a limit on the evidence, not a procedural objection. See [test registration][tests-cmake].

| Area | Current evidence gap | Targeted acceptance evidence |
| --- | --- | --- |
| Looped offload | Existing isolated hybrid tests do not exercise the nonsequential repeated-layer staging sequence. | Distinct-weight F01 regression plus complete looped prefill/generation comparison. |
| Minimum cache | Default-size tests do not establish the 64-slot boundary contract. | Exact boundary arithmetic and width-8/64-distinct routing on a GPU. |
| Prefill slicing | NVFP4 MoE prefill tests stop at T=35; hybrid tests stop at T=128. | Direct and chunked comparisons around 2,048/4,096, including tails; GDN/QSA reference coverage for changed paths. |
| Decode variants | Existing direct MoE tests focus on widths 1, 4 and 8; GR equivalence uses T=4. | Exercise all affected width specializations, injection modes, and eager/graph execution. |
| Vision/MRoPE | The vision test returns success after skipping fixture-backed checks when a hardcoded fixture is missing; encoder parity also depends on a developer model path. | Parameterized real fixtures with explicit skip visibility; require actual execution before claiming vision parity. |
| Memory admission | No full model/runtime evidence establishes 24 GiB peak fit for every advertised combination. | Startup, first prefill, first request at each graph width, steady decode, optional features and display-attached reserve measurements. |
| Speculation quality | Reduced heads, K8V4, A8 and CPU/GPU arithmetic can affect outputs/acceptance differently. | Keep deterministic greedy/reference checks and sampled-distribution/quality checks appropriate to the changed path. |
| Deployment | Linux, WSL, native Windows and mixed-GPU hosts are not interchangeable. | Qualify each supported environment/device-selection path separately. |

Coverage sources: [MoE tests][test-moe], [hybrid tests][test-hybrid], [GR test][test-gr], [vision skips][test-vision], and [frontend fixture behavior][test-frontend].

For performance, report prompt processing and time to first token, accepted output tokens per wall-clock second, decode latency distribution, speculation acceptance, cache hit/miss and transfer volume, peak device/pinned-host usage, actual resident layers, and PLE cold/warm behavior. Use repeated runs with the same checkpoints, prompts, sampling settings and power/clock conditions. A microbenchmark win is insufficient if it changes residency or harms total request latency.

### Release qualification assessment

| Capability | Assessment at this audited commit |
| --- | --- |
| Basic SM89 implementation | Present in source; this audit did not compile or execute it on a 4090. |
| Non-looped text inference with sensible admitted memory | Credible baseline candidate, with PDL policy and boundary fixes still recommended. No measured performance claim. |
| Looped double-buffered expert offload | **Correctness blocker F01; do not qualify this combination until repaired and tested.** |
| Unrestricted feature/context combinations in 24 GiB | **Not established.** Loop, drafter, vision and cache admission need the corrections above. |
| RTX 4090 optimization | **Unmeasured.** Several useful candidates remain, but none of the suggested schedule changes is an established speedup. |
| Native Windows | Separate incomplete port, conditional on deployment requirements. |

The merge should be retained as the SM89 foundation. The next investment should establish correct execution and authoritative capacity decisions, then derive defaults from the target hardware. The earlier roadmap overprioritized blanket occupancy/cache changes and underidentified interactions between otherwise supported features.

<!-- Commit-pinned source references -->

[a8-policy]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/linear/fp8/fp8_shapes.h#L39-L43
[a8-quantizer]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/linear/fp8/fp8_a8.cu#L106-L115
[a8-wrapper]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/linear/fp8/fp8_launch.cuh#L173-L190
[bf16-schedule]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/linear/linear_bf16.cu#L70-L157
[bootstrap]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/get.sh#L1-L25
[build-gates]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/CMakeLists.txt#L1-L26
[cache-decode]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/expert_offload.cu#L471-L545
[cache-layout]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/expert_offload.cu#L67-L136
[cache-victim]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/expert_offload.cu#L253-L278
[codec]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/common/nvfp4_codec.cuh#L1-L115
[commit-ada]: https://github.com/kursadrrr/qwengine-ada/commit/3ea3f784ef815644e46843e65eef962b4d61ea79
[commit-blackwell]: https://github.com/satellitedown/qwengine/commit/8123f93386e5ad13493c40289d507a54f81858b5
[commit-fork]: https://github.com/akashskypatel/qwengine-4090/commit/d6bbfc889f06817074a512d6c706abfb8ef38c0e
[commit-merge]: https://github.com/akashskypatel/qwengine-4090/commit/2db75e3576dfd1ca96a9a3e580b14c853a3fc8f5
[common-pdl]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/common/pdl.cuh#L67-L89
[cpu-fallback]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/moe/moe_cpu_avx512.cpp#L319-L342
[cpu-gates]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/moe/moe_cpu_avx512.cpp#L21-L31
[cpu-pause]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/moe/moe_cpu_avx512.cpp#L475-L505
[cpu-topology]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/moe/moe_cpu_avx512.cpp#L344-L390
[dense-layout]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/weights.cpp#L125-L257
[dflash-layout]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/dflash_weights.cpp#L145-L227
[draft-allocation]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/weights.cpp#L759-L801
[draft-select]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/runtime.cpp#L105-L209
[draft-shape]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/linear/fp8/shapes/n32768_k2048.cu#L1-L25
[embedding]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/weights.cpp#L400-L440
[engine-options]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/include/qwengine/types.h#L103-L149
[engine-queue]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/engine/engine.cpp#L388-L407
[engine-start]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/engine/engine.cpp#L279-L348
[expert-layout]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/expert_offload.h#L45-L85
[expert-register]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/weights.cpp#L727-L744
[file-io]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/core/safetensors.cpp#L250-L267
[fold-kernel]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/gdn/recurrent.cuh#L439-L539
[gdn-prefill]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/gdn/prefill.cu#L468-L540
[gdn-storage]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/gdn/storage.cpp#L26-L75
[gr-forward]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/forward.cpp#L85-L126
[gr-schedule]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/gr/gr.cu#L788-L835
[graph-warmup]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/step_graph.cpp#L158-L219
[graphs]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/step_graph.cpp#L63-L87
[host-register]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/core/host_memory.cpp#L25-L92
[image-preprocess]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/serve/media_loader.cpp#L759-L774
[indexer-size]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/qsa/indexer.cu#L678-L712
[install-build]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/scripts/install.sh#L515-L535
[install-gpu]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/scripts/install.sh#L90-L109
[kv-storage]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/qsa/kv_append.cu#L273-L292
[l2-policy]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/common/l2.cuh#L1-L98
[linear-dispatch]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/linear/linear_fp8.cpp#L17-L126
[loop-metadata]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/loop_weights.cpp#L116-L179
[loop-order]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/forward.cpp#L463-L529
[media-discovery]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/serve/media_loader.cpp#L121-L151
[media-transcribe]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/serve/media_loader.cpp#L731-L750
[media-video]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/serve/media_loader.cpp#L790-L862
[mma]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/common/mma.cuh#L61-L115
[moe-pdl]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/moe/moe_decode.cu#L526-L596
[moe-prefill]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/moe/moe_prefill.cu#L503-L562
[nvidia-4090]: https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/
[nvidia-ada]: https://docs.nvidia.com/cuda/ada-tuning-guide/index.html
[nvidia-pdl]: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html
[nvidia-whitepaper]: https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf
[nvidia-wsl]: https://docs.nvidia.com/cuda/wsl-user-guide/index.html
[overlap]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/forward.cpp#L287-L357
[placement]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/weights.cpp#L350-L398
[ple-gather]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/io/ple_store.cpp#L300-L362
[ple-placement]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/runtime.cpp#L272-L333
[pool-admission]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/runtime.cpp#L244-L269
[prefill-staging]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/expert_offload.cu#L696-L757
[prefill-successor]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/forward.cpp#L315-L332
[prefill-uva]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/expert_offload.cu#L665-L694
[qsa-partition]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/qsa/attention.cu#L364-L390
[qsa-policy]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/qsa/attention.cu#L780-L817
[readme-install]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/README.md#L33-L59
[repo-ada]: https://github.com/kursadrrr/qwengine-ada
[repo-blackwell]: https://github.com/satellitedown/qwengine
[repo-fork]: https://github.com/akashskypatel/qwengine-4090
[runtime-allocate]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/runtime.cpp#L149-L242
[runtime-plan]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/runtime.cpp#L79-L147
[sampling-layout]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/kernels/head/sampling_workspace.h#L92-L113
[snapshot-regions]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/state.cpp#L196-L212
[snapshots]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/engine/session.cpp#L46-L82
[spec-choice]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/engine/speculation.cpp#L99-L172
[spec-learning]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/engine/speculation.cpp#L175-L242
[state-layout]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/state.cpp#L37-L95
[step-gather]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/step_graph.cpp#L552-L580
[test-frontend]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/tests/test_text_and_spec.cpp#L85-L100
[test-gr]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/tests/test_ple_and_kernels.cu#L305-L350
[test-hybrid]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/tests/test_hybrid_moe.cu#L219-L291
[test-moe]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/tests/test_nvfp4_moe.cu#L272-L300
[test-vision]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/tests/test_vision_mrope.cu#L310-L367
[tests-cmake]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/tests/CMakeLists.txt#L1-L68
[update-path]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/setup.sh#L183-L206
[vision-admission]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/vision_runner.cpp#L279-L340
[vision-handoff]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/runtime.cpp#L399-L407
[vision-load]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/vision_weights.cpp#L139-L198
[vision-scratch]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/vision_runner.cpp#L35-L86
[vision-streaming]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/vision_runner.cpp#L184-L249
[workspace-all]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/workspace.cpp#L99-L280
[workspace-stages]: https://github.com/akashskypatel/qwengine-4090/blob/d6bbfc889f06817074a512d6c706abfb8ef38c0e/src/model/workspace.cpp#L119-L194
