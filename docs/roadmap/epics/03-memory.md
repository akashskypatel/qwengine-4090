# Epic 03 — Unified memory and feature admission

[Roadmap](../README.md) | [Execution and dependencies](../execution.md) | [Validation rules](../validation.md) | [Domain test specifications](../tests/03-memory.md)

**Goal:** Use exact layout-derived peak and persistent byte budgets for 24 GiB instead of inconsistent fixed estimates; keep packed experts and host PLE.

**Suggested owner role:** Runtime / memory (unassigned). All stories initially NOT STARTED; dependencies are completion/decision gates, not calendar commitments. For optional experiments a rejected candidate may satisfy a decision dependency only with the baseline retained and evidence recorded. See execution.md for status rules.

**Epic acceptance:** required stories pass their applicable tests and shared gates; optional/experimental stories have an explicit evidence-backed disposition or remain deferred; never infer hardware qualification from host tests.

### T04

**Resolve loop metadata before placement (F03)** · P1 · Required · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00).
- **Code/area:** src/model/loop_weights.cpp; src/model/runtime.cpp; src/model/state.cpp; src/model/workspace.cpp.
- **Implementation:** Parse adapter metadata without allocating its weights; resolve default depth=0, explicit depth, core range, ranks and validation exactly once. Pass identical StateOptions/WorkspaceOptions and weight plan to later allocation. No hardcoded universal depth.
- **Acceptance:** Planner and allocator consume same immutable resolved config; malformed adapters rejected before large allocations.
- **Test IDs:** [T04-V01](../tests/03-memory.md#t04-v01), [T04-V02](../tests/03-memory.md#t04-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### T05

**Expose exact optional-weight and draft-head byte plans (F04)** · P1 · Required · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00).
- **Code/area:** src/model/dflash_weights.cpp; src/model/weights.cpp; src/model/runtime.cpp.
- **Implementation:** Resolve vocabulary from sidecar/env/default before placement. Expose reusable layout functions for 32K/49K draft heads, FP8/BF16 DFlash, MTP, dense/loop/vision weights and loading staging lifetimes. Count simultaneous phases, not sum all temporaries into steady state.
- **Acceptance:** No duplicated approximate optional-weight reserve; actual layout matches planned bytes.
- **Test IDs:** [T05-V01](../tests/03-memory.md#t05-v01), [T05-V02](../tests/03-memory.md#t05-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### T06

**Unify device admission and placement (F02/F03/F04)** · P1 · Required · NOT STARTED

- **Dependencies:** [T02](02-correctness.md#t02), [T04](03-memory.md#t04), [T05](03-memory.md#t05).
- **Code/area:** src/model/runtime.cpp; src/model/weights.cpp; src/model/expert_offload.cu; src/model/workspace.cpp; include/qwengine/types.h.
- **Implementation:** Build one allocation ledger covering weights, expert count (including MTP), exact state, aliased workspace, cache/staging minimum, runner/graphs, embedding and PLE decisions, load peaks, configurable driver/display reserve. Choose max feasible auto resident prefix; explicit layer counts reject if impossible. No hidden constructor growth, late fixed embedding gate or fixed 480 MiB promise. Expose requested vs resolved config/phase/limiting item, catch external VRAM changes cleanly. Keep host embedding/PLE baseline; optional residency E01.
- **Acceptance:** Admitted allocations obey ledger across load and steady phases. No silent config downgrade; explicit impossible request fails before large weights.
- **Test IDs:** [T06-V01](../tests/03-memory.md#t06-v01), [T06-V02](../tests/03-memory.md#t06-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### T07

**Admit vision scratch independent of text chunk (F05)** · P1 · Required · NOT STARTED

- **Dependencies:** [T06](03-memory.md#t06).
- **Code/area:** src/model/workspace.cpp; src/model/vision_runner.cpp; src/model/runtime.cpp; src/serve/media_loader.cpp; tests/test_vision_mrope.cu.
- **Implementation:** Resolve explicit vision capability and max frame patches before placement. Add required vision layout to aliased maximum, communicate capacity to preprocessing; resize per declared policy or reject before scheduling. Allow explicit text-only profile omit reserve; never split a spatial frame into independent attention batches.
- **Acceptance:** No admitted image exceeds encoder workspace/cap; admission and preprocess share capacity.
- **Test IDs:** [T07-V01](../tests/03-memory.md#t07-v01), [T07-V02](../tests/03-memory.md#t07-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### T08

**Declare host memory and registration failure contract (F10)** · P1 · Required · NOT STARTED

- **Dependencies:** [T06](03-memory.md#t06).
- **Code/area:** src/core/host_memory.cpp; src/model/weights.cpp; src/model/expert_offload.cu; src/model/vision_weights.cpp; src/engine/session.cpp; src/io/ple_store.cpp.
- **Implementation:** Track pageable/mapped/pinned bytes and actual registration status; resolve fallback for embedding, experts, vision, PLE and lazy snapshots. Explicitly reject unsupported null-UVA long prefill before accepting requests; allow bounded staging only when implemented and qualified. Log pinning accurately and report host budget separately; release resources on failed startup.
- **Acceptance:** No unchecked null UVA, false pinned claim or unexplained late failure; pressure and lazy snapshot behavior visible.
- **Test IDs:** [T08-V01](../tests/03-memory.md#t08-v01), [T08-V02](../tests/03-memory.md#t08-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E01

**Optional embedding residency at short context** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA03](01-foundation.md#qa03), [T06](03-memory.md#t06).
- **Code/area:** src/model/weights.cpp; src/model/runtime.cpp; src/kernels/head/embed_gather.cu.
- **Implementation:** Add opt-in host/device placement using exact 970 MiB (model-derived bytes) and complete ledger. Benchmark 32K then 128K, no-spec/MTP/DFlash as admitted; retain all expert layers and host option.
- **Acceptance:** Promote only with C-PERF, identical expert count and C-MEM; otherwise reject candidate and retain host default.
- **Test IDs:** [E01-V01](../tests/03-memory.md#e01-v01), [E01-V02](../tests/03-memory.md#e01-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E13

**K8V4 long-context profile and quality** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA03](01-foundation.md#qa03), [T06](03-memory.md#t06).
- **Code/area:** src/kernels/qsa/kv_append.cu; src/kernels/qsa/attention.cu; src/model/state.cpp.
- **Implementation:** Measure K8V8 vs K8V4 at 128K/256K for 10 target or 11 MTP caches; preserve K8V8 default until evidence, no context beyond checkpoint limit.
- **Acceptance:** Promote K8V4 only with C-QUALITY, C-MEM and demonstrated feasible capacity or performance benefit.
- **Test IDs:** [E13-V01](../tests/03-memory.md#e13-v01), [E13-V02](../tests/03-memory.md#e13-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

