# Epic 02 — MoE staging, cache and launch correctness

[Roadmap](../README.md) | [Execution and dependencies](../execution.md) | [Validation rules](../validation.md) | [Domain test specifications](../tests/02-correctness.md)

**Goal:** Eliminate conditional wrong-weight execution and admission/launch defects without scheduling changes.

**Suggested owner role:** CUDA / runtime (unassigned). All stories initially NOT STARTED. **Implementation dependencies are BUILD VERIFIED gates, not live qualification decisions.** All model loading, actual inference, full-model benchmarks and model-backed tests are FINAL-LIVE only, after [QA04](01-foundation.md#qa04). PRE-LIVE work uses source review, host/build checks and synthetic/model-free GPU kernels. Any profiling used to choose candidate implementations before freeze must be synthetic or pre-existing evidence. See [execution rules](../execution.md) and [live qualification](../live-qualification.md).

**Epic acceptance:** first complete all in-scope implementation and PRE-LIVE tests; mark BUILD VERIFIED, not DONE/ACCEPTED. Only after QA04 opens FINAL-LIVE may the associated model-backed tests determine DONE/ACCEPTED/REJECTED. No new substantive implementation may occur inside the live window; failure requiring code changes closes the window and returns to build verification. Synthetic GPU results do not establish model qualification.

### T01

**Repair double-buffer ownership and ordering (F01)** · P0 · Required · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00).
- **Code/area:** src/model/expert_offload.cu; src/model/expert_offload.h; src/model/forward.cpp; tests/test_hybrid_moe.cu; tests/test_loop.cu.
- **Implementation:** Model each buffer as invalid/producing/ready/consuming with actual layer identity and completion events. Invalidate before overwrite, wait for previous DMA producer and compute consumer, then publish new tag; prevent duplicate/stale hits. Disable lookahead for nonsequential loop order until real successor support is proven. Do not change scheduling or precision.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Correct weights for every requested layer under all permitted schedules; loop+offload remains disabled/unqualified until GPU tests pass.
- **PRE-LIVE test IDs:** [T01-V01](../tests/02-correctness.md#t01-v01), [T01-V02](../tests/02-correctness.md#t01-v02). 
- **FINAL-LIVE test IDs:** [T01-V03](../tests/02-correctness.md#t01-v03).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### T02

**Unify expert-cache capacity and minimum admission (F02)** · P1 · Required · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00).
- **Code/area:** src/model/expert_offload.cu; src/model/expert_offload.h; src/model/runtime.cpp; include/qwengine/types.h; tests/test_hybrid_moe.cu.
- **Implementation:** Replace conservative inverse with exact aligned layout round-trip; compute minimum width-8 capacity from 8x8 distinct routes. Constructor must never increase admitted bytes. Explicit cache zero/small budget must be rejected or documented deterministic fallback; opportunistic Hybrid promotion declines when all slots pinned. Feed exact minimum to T06.
- **Requirements recorded from the T00 independent review (T00-R01; recorded, not implemented in T00-R01):** expert-layer layout comment discrepancy — `src/model/expert_offload.h` L42 states a contiguous 256-expert NVFP4 layer is "432.00 MiB = 452,988,928 B", but the constants in the same struct compute kTotal = 452,987,904 B (delta 1,024 B; observed by the F02 host reproducer `tests/test_t00_repro.cpp`). Reconcile the comment with the computed layout as part of the T02 capacity/layout unification.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** No self-eviction for legal verify width; every cache allocation fits budget; documented zero semantics.
- **PRE-LIVE test IDs:** [T02-V01](../tests/02-correctness.md#t02-v01), [T02-V02](../tests/02-correctness.md#t02-v02). 
- **FINAL-LIVE test IDs:** None; no model-backed test in this story.
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### T03

**Centralize PDL gating (F06)** · P1 · Required · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00).
- **Code/area:** src/kernels/moe/moe_decode.cu; src/kernels/common/pdl.cuh; src/core/pdl.cuh; CMakeLists.txt.
- **Implementation:** Route local MoE launch through a single capability-aware policy. SM89 emits neither PDL launch attributes nor unsupported device instructions. Preserve Blackwell call-level opt-out and existing aux stream ordering; do not claim any specific old driver failure.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** One consistent launch contract and no unrelated fusion changes.
- **PRE-LIVE test IDs:** [T03-V01](../tests/02-correctness.md#t03-v01), [T03-V02](../tests/02-correctness.md#t03-v02). 
- **FINAL-LIVE test IDs:** None; no model-backed test in this story.
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

