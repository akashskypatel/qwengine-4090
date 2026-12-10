# Epic 03 — Unified memory and feature admission

[Roadmap](../README.md) | [Execution and dependencies](../execution.md) | [Validation rules](../validation.md) | [Domain test specifications](../tests/03-memory.md)

**Active baseline:** merged fork `0b9b3d4322f37c30a1ed979563d4670958eb2c56` (upstream `683d4fbe6715b3053f495cac34aac71e48eeb11a`). [Rebaseline decisions](../../reviews/UPSTREAM-4090-rebaseline.md) and [integration handoff](../../reviews/UPSTREAM-4090-next-handoff.md). Source presence is not build or runtime qualification. Historical T00 and review evidence are immutable, not current candidate evidence. QA01-MERGE must pass before further implementation turns; all real model loading/inference remains FINAL-LIVE after QA04. Do not reimplement inherited features; repair only demonstrated residual defects.

**Rebaseline:** Upstream adds embedding controls and host/device DFlash2 selector-codebook placement; the fork's planner remains unchanged. Count both memory domains and actual load peaks. The 24g installer tier is a starting configuration, not admission proof.

**Goal:** Use exact layout-derived peak and persistent byte budgets for 24 GiB instead of inconsistent fixed estimates; keep packed experts and host PLE.

**Suggested owner role:** Runtime / memory (unassigned). Live story status is authoritative in [backlog](../backlog.md); inherited source is not automatically BUILD VERIFIED. **Implementation dependencies are BUILD VERIFIED gates, not live qualification decisions.** All model loading, actual inference, full-model benchmarks and model-backed tests are FINAL-LIVE only, after [QA04](01-foundation.md#qa04). PRE-LIVE work uses source review, host/build checks and synthetic/model-free GPU kernels. Any profiling used to choose candidate implementations before freeze must be synthetic or pre-existing evidence. See [execution rules](../execution.md) and [live qualification](../live-qualification.md).

**Epic acceptance:** first complete all in-scope implementation and PRE-LIVE tests; mark BUILD VERIFIED, not DONE/ACCEPTED. Only after QA04 opens FINAL-LIVE may the associated model-backed tests determine DONE/ACCEPTED/REJECTED. No new substantive implementation may occur inside the live window; failure requiring code changes closes the window and returns to build verification. Synthetic GPU results do not establish model qualification.


**Mandatory edge-case implementation contract:** The task-specific edge cases below are acceptance requirements, not suggestions. Implement them against the actual production interfaces (or a real shared contract with injected dependencies), add independently named assertions and negative cases to the linked test IDs or explicit child tests, and record expected vs actual results. For PRE-LIVE use synthetic/mock inputs; do not load actual models. Model-backed cases remain FINAL-LIVE after QA04. Check [review carry-forward register](../../reviews/carry-forward.md) and [review workflow](../../reviews/README.md); unresolved applicable findings block BUILD VERIFIED. No test may pass on missing assertions, intermittent failure, or a different artifact. Do not weaken thresholds or label a correctness failure environmental without causal evidence.

### T04

**Resolve loop metadata before placement (F03)** · P1 · Required · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00).
- **Code/area:** src/model/loop_weights.cpp; src/model/runtime.cpp; src/model/state.cpp; src/model/workspace.cpp.
- **Implementation:** Parse adapter metadata without allocating its weights; resolve default depth=0, explicit depth, core range, ranks and validation exactly once. Pass identical StateOptions/WorkspaceOptions and weight plan to later allocation. No hardcoded universal depth.
- **Required edge cases and failure behavior:** Default depth=0 resolves from metadata once; explicit 1/2/3 and invalid depth, empty/reversed/out-of-range core, incompatible rank, missing/duplicate/malformed sidecar, unknown version, inconsistent adapter shapes and overflow in pass/state products. Loop-disabled path ignores optional weights; unsupported configuration rejects before allocation. Verify resolved config equality across planner/state/workspace/loader; no silent default drift.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Planner and allocator consume same immutable resolved config; malformed adapters rejected before large allocations.
- **PRE-LIVE test IDs:** [T04-V00](../tests/03-memory.md#t04-v00), [T04-V01](../tests/03-memory.md#t04-v01). 
- **FINAL-LIVE test IDs:** [T04-V02](../tests/03-memory.md#t04-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### T05

**Expose exact optional-weight and draft-head byte plans (F04)** · P1 · Required · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00).
- **Code/area:** src/model/dflash_weights.cpp; src/model/weights.cpp; src/model/runtime.cpp.
- **Implementation:** Resolve vocabulary/sidecar/env before placement; retain exact 32K/49K short head layout, MTP, dense/loop/vision and FP8/BF16 DFlash phase layouts. Derive codebook bytes from dimensions: two [248320,256] BF16 arrays = 254279680 bytes (242.5 MiB) plus any alignment. Host codebooks reduce device allocation but add host/pinned budget. Use actual inherited DFlash arena layout and load temporaries, not pre-merge fixed VRAM totals. Resolve selector placement and requested override before large allocation; plan and allocator share decision.
- **Required edge cases and failure behavior:** 32K/49K and selected smaller vocabularies, missing/incompatible sidecar or drafter, FP8/BF16, MTP/DFlash exclusivity, exact codebook alignment/bytes and auto/host/device placement; QWENGINE_DFLASH_CODEBOOK_VRAM unset/0/1/invalid including inherited embed=0 fallback; force=1 insufficient budget must reject early, no fallback double allocation, partial-load cleanup, phase peak exact. Metadata pin is known for new DFlash2; actual weights remain deferred.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** No duplicated approximate optional-weight reserve; actual layout matches planned bytes.
- **PRE-LIVE test IDs:** [T05-V00](../tests/03-memory.md#t05-v00), [T05-V01](../tests/03-memory.md#t05-v01). 
- **FINAL-LIVE test IDs:** [T05-V02](../tests/03-memory.md#t05-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### T06

**Unify device admission and placement (F02/F03/F04)** · P1 · Required · NOT STARTED

- **Dependencies:** [T02](02-correctness.md#t02), [T04](03-memory.md#t04), [T05](03-memory.md#t05).
- **Code/area:** src/model/runtime.cpp; src/model/weights.cpp; src/model/expert_offload.cu; src/model/workspace.cpp; include/qwengine/types.h.
- **Implementation:** One exact allocation ledger covering weights/experts incl MTP, exact state, aliased workspace, cache/staging minimum, runner/graphs, embedding and DFlash selector-codebook placement, PLE, simultaneous load peaks and configurable driver/display reserve. Choose max feasible resident prefix; explicit impossible layer counts or residency requests reject before large allocation. Replace separate late 4 GiB embedding/codebook gates and fixed 480 MiB estimate with shared resolved decisions; never force placement past budget. Preserve 0/1/auto selectors and host fallback policy. Report limiting item and handle external VRAM changes cleanly. Upstream 64K/2048, 128K k8v4/2048 and 256K k8v8/512 profiles are candidates, not proof.
- **Required edge cases and failure behavior:** Free-byte boundary ±1 for reserve, expert layer, cache, embedding and selector codebooks separately and combined; 0/40/auto/excess explicit layers; force 0/1/auto/invalid placement, insufficient device or pinned-host budget; 32K/64K/128K/256K and chunk512/2048/4096; optional DFlash/MTP/loop/vision, first graph capture; arithmetic overflow, aliases and competing allocation; partial load and cleanup, no silent downgrade or expert eviction by optional residency. Mock or standalone synthetic CUDA only pre-live.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Admitted allocations obey ledger across load and steady phases. No silent config downgrade; explicit impossible request fails before large weights.
- **PRE-LIVE test IDs:** [T06-V00](../tests/03-memory.md#t06-v00), [T06-V01](../tests/03-memory.md#t06-v01). 
- **FINAL-LIVE test IDs:** [T06-V02](../tests/03-memory.md#t06-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### T07

**Admit vision scratch independent of text chunk (F05)** · P1 · Required · NOT STARTED

- **Dependencies:** [T06](03-memory.md#t06).
- **Code/area:** src/model/workspace.cpp; src/model/vision_runner.cpp; src/model/runtime.cpp; src/serve/media_loader.cpp; tests/test_vision_mrope.cu.
- **Implementation:** Resolve explicit vision capability and max frame patches before placement. Add required vision layout to aliased maximum, communicate capacity to preprocessing; resize per declared policy or reject before scheduling. Allow explicit text-only profile omit reserve; never split a spatial frame into independent attention batches.
- **Required edge cases and failure behavior:** Check zero/negative/overflowing dimensions, 256/4096/8192/16384 patches, odd/unaligned spatial grid, cap±1, text chunk 512/1024, multiple frames and text-only. Preprocessor and workspace share one admitted cap; reject unsupported oversize before scheduling or documented resize; never split spatial attention. Assert alias max and all buffer lengths; malformed fixture and NaN reject host-side. Integrate R01B model-free MRoPE oracle; real encoder comparison remains final. Review carry-forward: validate actual patch buffer length against checked grid-derived count before scheduling/copy, merge-aligned dimensions and total bytes; reject mismatch. For synthetic MRoPE parity also assert nonzero K, multiple Q/indexer heads, nonrotary components and untouched sentinel/noninjected rows; real vision golden parser safety belongs to QA01-R01B-R02.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** No admitted image exceeds encoder workspace/cap; admission and preprocess share capacity.
- **PRE-LIVE test IDs:** [T07-V00](../tests/03-memory.md#t07-v00), [T07-V01](../tests/03-memory.md#t07-v01). 
- **FINAL-LIVE test IDs:** [T07-V02](../tests/03-memory.md#t07-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### T08

**Declare host memory and registration failure contract (F10)** · P1 · Required · NOT STARTED

- **Dependencies:** [T06](03-memory.md#t06).
- **Code/area:** src/core/host_memory.cpp; src/model/weights.cpp; src/model/expert_offload.cu; src/model/vision_weights.cpp; src/engine/session.cpp; src/io/ple_store.cpp.
- **Implementation:** Track actual pageable/mapped/pinned bytes and registration for embedding, DFlash selector codebooks, experts, vision, PLE and lazy snapshots. Validate nonnull mapped pointer for successful registration before use, include both selector buffers and their lifetime; on pin failure deterministic supported fallback or early explicit rejection, cleanup exactly once. No null-UVA long prefill, false pinned claims or unbounded RAM. Bounded staging only if implemented and qualified.
- **Required edge cases and failure behavior:** Inject failure on each allocate/register/map/DMA call, partial registration, null UVA, unaligned sizes, zero pinned budget, oversized T>96 prefill, DFlash codebook host registration/null mapping and both buffers, lazy snapshot allocation at six slots, PLE read errors and cleanup after partial startup. Distinguish actual pageable/mapped/pinned and prohibit double unregister. Safe fallback only if bounded and tested; otherwise reject before scheduling. No fallback that accesses null device pointer or unbounded pinned RAM.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** No unchecked null UVA, false pinned claim or unexplained late failure; pressure and lazy snapshot behavior visible.
- **PRE-LIVE test IDs:** [T08-V00](../tests/03-memory.md#t08-v00), [T08-V01](../tests/03-memory.md#t08-v01). 
- **FINAL-LIVE test IDs:** [T08-V02](../tests/03-memory.md#t08-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E01

**Qualify existing embedding residency under unified admission** · P2 · Experiment · REBASELINED — NOT VERIFIED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/model/weights.cpp; src/model/runtime.cpp; src/kernels/head/embed_gather.cu.
- **Implementation:** Reuse existing QWENGINE_EMBED_VRAM=auto/0/1 and actual host/device gather; do not introduce another residency selector. After T06 replaces late headroom gates, compare forced host/device within exact model-derived embedding allocation and shared ledger; preserve identical expert count, codebook placement and host control. 32K/64K then 128K if admitted; no-spec/MTP/DFlash explicitly selected. Build no new variant merely to recreate inherited host/device switch.
- **Required edge cases and failure behavior:** Auto, forced host/device and invalid override, exact embedding budget ±1 and interaction with DFlash selector codebooks, partial/full experts, context/vision/graph peaks, repeated/first/last/invalid token IDs and media injection. Host/device gather exact rows, no expert eviction, early rejection and cleanup. Compare same selector-codebook placement; preserve control if no benefit.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Promote only with C-PERF, identical expert count and C-MEM; otherwise reject candidate and retain host default.
- **PRE-LIVE test IDs:** [E01-V01](../tests/03-memory.md#e01-v01). 
- **FINAL-LIVE test IDs:** [E01-V02](../tests/03-memory.md#e01-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E13

**K8V4 long-context profile and quality** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/kernels/qsa/kv_append.cu; src/kernels/qsa/attention.cu; src/model/state.cpp.
- **Implementation:** Measure K8V8 vs K8V4 at 128K/256K for 10 target or 11 MTP caches; preserve K8V8 default until evidence, no context beyond checkpoint limit.
- **Required edge cases and failure behavior:** K8V8/K8V4 block-aligned and tail context lengths, first/last cache index, zero/invalid length, MTP vs DFlash cache count, quantization saturation and finite scales, loop pass multiplicity and allocation overflow. Check exact bytes/roundtrip on synthetic tensors; long-context quality/retrieval/accepted tok/s final only. No default promotion from theoretical savings.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Promote K8V4 only with C-QUALITY, C-MEM and demonstrated feasible capacity or performance benefit.
- **PRE-LIVE test IDs:** [E13-V01](../tests/03-memory.md#e13-v01). 
- **FINAL-LIVE test IDs:** [E13-V02](../tests/03-memory.md#e13-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

