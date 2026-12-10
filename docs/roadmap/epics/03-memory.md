# Epic 03 — Unified memory and feature admission

[Roadmap](../README.md) | [Tests](../tests/03-memory.md) | [Execution](../execution.md)

**Scope:** [Functional-only test policy](../../reviews/FUNCTIONAL-TEST-SCOPE.md) supersedes all previous procedural handoffs. Baseline merged 0b9b3d4; preserve inherited architecture support and existing substantive fixes. All model loading/inference deferred until QA04; no separate procedural qualification or trust-chain implementation. See [current implementation handoff](../../reviews/FUNCTIONAL-TEST-next-handoff.md).

**Goal:** Use exact layout-derived peak and persistent byte budgets for 24 GiB instead of inconsistent fixed estimates; keep packed experts and host PLE.

Build normally and execute the applicable functional PRE-LIVE checks. FINAL-LIVE tests are deferred, not implementation prerequisites. A required functional failure blocks the affected change; optional candidates can be rejected. Reuse actual assertions/results, not repeated paperwork. No procedural test requirements.

### T04

**Resolve loop metadata before placement (F03)** · P1 · Required · NOT STARTED

- **Dependencies:** None.
- **Code/area:** src/model/loop_weights.cpp; src/model/runtime.cpp; src/model/state.cpp; src/model/workspace.cpp.
- **Implementation:** Parse adapter metadata without allocating its weights; resolve default depth=0, explicit depth, core range, ranks and validation exactly once. Pass identical StateOptions/WorkspaceOptions and weight plan to later allocation. No hardcoded universal depth.
- **Functional edge cases:** Default depth=0 resolves from metadata once; explicit 1/2/3 and invalid depth, empty/reversed/out-of-range core, incompatible rank, missing/duplicate/malformed sidecar, unknown version, inconsistent adapter shapes and overflow in pass/state products. Loop-disabled path ignores optional weights; unsupported configuration rejects before allocation. Verify resolved config equality across planner/state/workspace/loader; no silent default drift.
- **Acceptance:** Planner and allocator consume same immutable resolved config; malformed adapters rejected before large allocations.
- **PRE-LIVE tests:** [T04-V01](../tests/03-memory.md#t04-v01)
- **FINAL-LIVE tests:** [T04-V02](../tests/03-memory.md#t04-v02)

### T05

**Expose exact optional-weight and draft-head byte plans (F04)** · P1 · Required · NOT STARTED

- **Dependencies:** None.
- **Code/area:** src/model/dflash_weights.cpp; src/model/weights.cpp; src/model/runtime.cpp.
- **Implementation:** Resolve vocabulary/sidecar/env before placement; retain exact 32K/49K short head layout, MTP, dense/loop/vision and FP8/BF16 DFlash phase layouts. Derive codebook bytes from dimensions: two [248320,256] BF16 arrays = 254279680 bytes (242.5 MiB) plus any alignment. Host codebooks reduce device allocation but add host/pinned budget. Use actual inherited DFlash arena layout and load temporaries, not pre-merge fixed VRAM totals. Resolve selector placement and requested override before large allocation; plan and allocator share decision.
- **Functional edge cases:** 32K/49K and selected smaller vocabularies, missing/incompatible sidecar or drafter, FP8/BF16, MTP/DFlash exclusivity, exact codebook alignment/bytes and auto/host/device placement; QWENGINE_DFLASH_CODEBOOK_VRAM unset/0/1/invalid including inherited embed=0 fallback; force=1 insufficient budget must reject early, no fallback double allocation, partial-load cleanup, phase peak exact. Actual weights remain deferred.
- **Acceptance:** No duplicated approximate optional-weight reserve; actual layout matches planned bytes.
- **PRE-LIVE tests:** [T05-V01](../tests/03-memory.md#t05-v01)
- **FINAL-LIVE tests:** [T05-V02](../tests/03-memory.md#t05-v02)

### T06

**Unify device admission and placement (F02/F03/F04)** · P1 · Required · NOT STARTED

- **Dependencies:** [T02](02-correctness.md#t02), [T04](03-memory.md#t04), [T05](03-memory.md#t05).
- **Code/area:** src/model/runtime.cpp; src/model/weights.cpp; src/model/expert_offload.cu; src/model/workspace.cpp; include/qwengine/types.h.
- **Implementation:** One exact allocation ledger covering weights/experts incl MTP, exact state, aliased workspace, cache/staging minimum, runner/graphs, embedding and DFlash selector-codebook placement, PLE, simultaneous load peaks and configurable driver/display reserve. Choose max feasible resident prefix; explicit impossible layer counts or residency requests reject before large allocation. Replace separate late 4 GiB embedding/codebook gates and fixed 480 MiB estimate with shared resolved decisions; never force placement past budget. Preserve 0/1/auto selectors and host fallback policy. Report limiting item and handle external VRAM changes cleanly. Upstream 64K/2048, 128K k8v4/2048 and 256K k8v8/512 profiles are candidates, not proof.
- **Functional edge cases:** Free-byte boundary ±1 for reserve, expert layer, cache, embedding and selector codebooks separately and combined; 0/40/auto/excess explicit layers; force 0/1/auto/invalid placement, insufficient device or pinned-host budget; 32K/64K/128K/256K and chunk512/2048/4096; optional DFlash/MTP/loop/vision, first graph capture; arithmetic overflow, aliases and competing allocation; partial load and cleanup, no silent downgrade or expert eviction by optional residency. Mock or standalone synthetic CUDA only pre-live.
- **Acceptance:** Admitted allocations obey ledger across load and steady phases. No silent config downgrade; explicit impossible request fails before large weights.
- **PRE-LIVE tests:** [T06-V01](../tests/03-memory.md#t06-v01)
- **FINAL-LIVE tests:** [T06-V02](../tests/03-memory.md#t06-v02)

### T07

**Admit vision scratch independent of text chunk (F05)** · P1 · Required · NOT STARTED

- **Dependencies:** [T06](03-memory.md#t06).
- **Code/area:** src/model/workspace.cpp; src/model/vision_runner.cpp; src/model/runtime.cpp; src/serve/media_loader.cpp; tests/test_vision_mrope.cu.
- **Implementation:** Resolve explicit vision capability and max frame patches before placement. Add required vision layout to aliased maximum, communicate capacity to preprocessing; resize per declared policy or reject before scheduling. Allow explicit text-only profile omit reserve; never split a spatial frame into independent attention batches.
- **Functional edge cases:** Check zero/negative/overflowing dimensions, 256/4096/8192/16384 patches, odd/unaligned spatial grid, cap±1, text chunk 512/1024, multiple frames and text-only. Preprocessor and workspace share one admitted cap; reject unsupported oversize before scheduling or documented resize; never split spatial attention. Assert alias max and all buffer lengths; malformed fixture and NaN reject host-side. Integrate R01B model-free MRoPE oracle; real encoder comparison remains final. Review carry-forward: validate actual patch buffer length against checked grid-derived count before scheduling/copy, merge-aligned dimensions and total bytes; reject mismatch. For synthetic MRoPE parity also assert nonzero K, multiple Q/indexer heads, nonrotary components and untouched sentinel/noninjected rows; real vision golden parser safety belongs to QA01.
- **Acceptance:** No admitted image exceeds encoder workspace/cap; admission and preprocess share capacity.
- **PRE-LIVE tests:** [T07-V01](../tests/03-memory.md#t07-v01)
- **FINAL-LIVE tests:** [T07-V02](../tests/03-memory.md#t07-v02)

### T08

**Declare host memory and registration failure contract (F10)** · P1 · Required · NOT STARTED

- **Dependencies:** [T06](03-memory.md#t06).
- **Code/area:** src/core/host_memory.cpp; src/model/weights.cpp; src/model/expert_offload.cu; src/model/vision_weights.cpp; src/engine/session.cpp; src/io/ple_store.cpp.
- **Implementation:** Track actual pageable/mapped/pinned bytes and registration for embedding, DFlash selector codebooks, experts, vision, PLE and lazy snapshots. Validate nonnull mapped pointer for successful registration before use, include both selector buffers and their lifetime; on pin failure deterministic supported fallback or early explicit rejection, cleanup exactly once. No null-UVA long prefill, false pinned claims or unbounded RAM. Bounded staging only if implemented and qualified.
- **Functional edge cases:** Inject failure on each allocate/register/map/DMA call, partial registration, null UVA, unaligned sizes, zero pinned budget, oversized T>96 prefill, DFlash codebook host registration/null mapping and both buffers, lazy snapshot allocation at six slots, PLE read errors and cleanup after partial startup. Distinguish actual pageable/mapped/pinned and prohibit double unregister. Safe fallback only if bounded and tested; otherwise reject before scheduling. No fallback that accesses null device pointer or unbounded pinned RAM.
- **Acceptance:** No unchecked null UVA, false pinned claim or unexplained late failure; pressure and lazy snapshot behavior visible.
- **PRE-LIVE tests:** [T08-V01](../tests/03-memory.md#t08-v01)
- **FINAL-LIVE tests:** [T08-V02](../tests/03-memory.md#t08-v02)

### E01

**Qualify existing embedding residency under unified admission** · P2 · Experiment · REBASELINED — NOT VERIFIED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/model/weights.cpp; src/model/runtime.cpp; src/kernels/head/embed_gather.cu.
- **Implementation:** Reuse existing QWENGINE_EMBED_VRAM=auto/0/1 and actual host/device gather; do not introduce another residency selector. After T06 replaces late headroom gates, compare forced host/device within exact model-derived embedding allocation and shared ledger; preserve identical expert count, codebook placement and host control. 32K/64K then 128K if admitted; no-spec/MTP/DFlash explicitly selected. Build no new variant merely to recreate inherited host/device switch.
- **Functional edge cases:** Auto, forced host/device and invalid override, exact embedding budget ±1 and interaction with DFlash selector codebooks, partial/full experts, context/vision/graph peaks, repeated/first/last/invalid token IDs and media injection. Host/device gather exact rows, no expert eviction, early rejection and cleanup. Compare same selector-codebook placement; preserve control if no benefit.
- **Acceptance:** Promote only with C-PERF, identical expert count and C-MEM; otherwise reject candidate and retain host default.
- **PRE-LIVE tests:** [E01-V01](../tests/03-memory.md#e01-v01)
- **FINAL-LIVE tests:** [E01-V02](../tests/03-memory.md#e01-v02)

### E13

**K8V4 long-context profile and quality** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/kernels/qsa/kv_append.cu; src/kernels/qsa/attention.cu; src/model/state.cpp.
- **Implementation:** Measure K8V8 vs K8V4 at 128K/256K for 10 target or 11 MTP caches; preserve K8V8 default until evidence, no context beyond checkpoint limit.
- **Functional edge cases:** K8V8/K8V4 block-aligned and tail context lengths, first/last cache index, zero/invalid length, MTP vs DFlash cache count, quantization saturation and finite scales, loop pass multiplicity and allocation overflow. Check exact bytes/roundtrip on synthetic tensors; long-context quality/retrieval/accepted tok/s final only. No default promotion from theoretical savings.
- **Acceptance:** Promote K8V4 only with C-QUALITY, C-MEM and demonstrated feasible capacity or performance benefit.
- **PRE-LIVE tests:** [E13-V01](../tests/03-memory.md#e13-v01)
- **FINAL-LIVE tests:** [E13-V02](../tests/03-memory.md#e13-v02)
