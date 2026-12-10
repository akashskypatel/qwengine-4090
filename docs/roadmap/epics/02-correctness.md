# Epic 02 — MoE staging, cache and launch correctness

[Roadmap](../README.md) | [Execution and dependencies](../execution.md) | [Validation rules](../validation.md) | [Domain test specifications](../tests/02-correctness.md)

**Active baseline:** merged fork `0b9b3d4322f37c30a1ed979563d4670958eb2c56` (upstream `683d4fbe6715b3053f495cac34aac71e48eeb11a`). [Rebaseline decisions](../../reviews/UPSTREAM-4090-rebaseline.md) and [integration handoff](../../reviews/UPSTREAM-4090-next-handoff.md). Source presence is not build or runtime qualification. Historical T00 and review evidence are immutable, not current candidate evidence. QA01-MERGE must pass before further implementation turns; all real model loading/inference remains FINAL-LIVE after QA04. Do not reimplement inherited features; repair only demonstrated residual defects.

**Rebaseline:** F01/F02 are not fixed by native Ada support; expert_offload.cu and runtime.cpp are unchanged. F06's original ungated local launch is corrected in source; T03 is now a required regression/capability check, not a compulsory PDL abstraction rewrite.

**Goal:** Eliminate conditional wrong-weight execution and admission/launch defects without scheduling changes.

**Suggested owner role:** CUDA / runtime (unassigned). Live story status is authoritative in [backlog](../backlog.md); inherited source is not automatically BUILD VERIFIED. **Implementation dependencies are BUILD VERIFIED gates, not live qualification decisions.** All model loading, actual inference, full-model benchmarks and model-backed tests are FINAL-LIVE only, after [QA04](01-foundation.md#qa04). PRE-LIVE work uses source review, host/build checks and synthetic/model-free GPU kernels. Any profiling used to choose candidate implementations before freeze must be synthetic or pre-existing evidence. See [execution rules](../execution.md) and [live qualification](../live-qualification.md).

**Epic acceptance:** first complete all in-scope implementation and PRE-LIVE tests; mark BUILD VERIFIED, not DONE/ACCEPTED. Only after QA04 opens FINAL-LIVE may the associated model-backed tests determine DONE/ACCEPTED/REJECTED. No new substantive implementation may occur inside the live window; failure requiring code changes closes the window and returns to build verification. Synthetic GPU results do not establish model qualification.


**Mandatory edge-case implementation contract:** The task-specific edge cases below are acceptance requirements, not suggestions. Implement them against the actual production interfaces (or a real shared contract with injected dependencies), add independently named assertions and negative cases to the linked test IDs or explicit child tests, and record expected vs actual results. For PRE-LIVE use synthetic/mock inputs; do not load actual models. Model-backed cases remain FINAL-LIVE after QA04. Check [review carry-forward register](../../reviews/carry-forward.md) and [review workflow](../../reviews/README.md); unresolved applicable findings block BUILD VERIFIED. No test may pass on missing assertions, intermittent failure, or a different artifact. Do not weaken thresholds or label a correctness failure environmental without causal evidence.

### T01

**Repair double-buffer ownership and ordering (F01)** · P0 · Required · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00).
- **Code/area:** src/model/expert_offload.cu; src/model/expert_offload.h; src/model/forward.cpp; tests/test_hybrid_moe.cu; tests/test_loop.cu.
- **Implementation:** Model each buffer as invalid/producing/ready/consuming with actual layer identity and completion events. Invalidate before overwrite, wait for previous DMA producer and compute consumer, then publish new tag; prevent duplicate/stale hits. Disable lookahead for nonsequential loop order until real successor support is proven. Do not change scheduling or precision.
- **Required edge cases and failure behavior:** Use actual production staging and two events per buffer (writer complete and last consumer complete), not copied stock simulation. Test sequential, repeated same layer, nonsequential backtrack/jump, 27→27→27→28 with explicit successor/no-lookahead, both buffers invalid/ready/producing/consuming, stale/duplicate tags, delayed producer and delayed consumer, reset and exception cleanup. Check T=0/1/96/97/128 plus multi-chunk, 0/27/40 residency where applicable; distinct sentinel expert layer weights and actual output identity; every load and reuse is exact. No overwrite or event reuse before both dependencies, no incorrect fallback. Use deterministic synthetic tests and sanitizer; cross-stream DMA ordering requires explicit trace/invariant, not racecheck alone.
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
- **Required edge cases and failure behavior:** One shared production byte-layout/capacity calculation; exact roundtrip including 0,1,63,64,65 slots, ±1 byte, alignment, huge/overflow requests. At 113246976 bytes admit 64, never grow allocation in ctor; below minimum deterministic documented reject/fallback by mode. Width 8 × 8 distinct experts, repeated routes, cache hits/misses, all slots pinned, zero-size CPU pool, promotion decline, eviction generation and cleanup. Reconcile 452987904-byte layer layout/comment. Preserve historical T00 reproduction separately and test real allocator/cache implementation.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** No self-eviction for legal verify width; every cache allocation fits budget; documented zero semantics.
- **PRE-LIVE test IDs:** [T02-V01](../tests/02-correctness.md#t02-v01), [T02-V02](../tests/02-correctness.md#t02-v02). 
- **FINAL-LIVE test IDs:** None; no model-backed test in this story.
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### T03

**Verify inherited capability-aware PDL and launch ordering (F06)** · P1 · Required · REBASELINED — NOT VERIFIED

- **Dependencies:** [T00](01-foundation.md#t00).
- **Code/area:** src/core/device.h; src/core/device.cu; src/core/pdl.cuh; src/kernels/common/pdl.cuh; src/kernels/moe/moe_decode.cu; src/kernels/gr/gr.cu; CMakeLists.txt.
- **Implementation:** Use inherited capability-aware launch helpers and local MoE pdl && current_device_supports_pdl() condition. Verify all applicable call sites, per-device capability and per-call opt-out, and Ada ordinary-stream ordering. Do not add a redundant PDL API or emulate PDL on Ada. Make minimal corrections only if tests find a bypass or target-specific compile/ordering failure.
- **Required edge cases and failure behavior:** PDL requested true/false, SM89 and retained SM120a, SM86 if selected; unavailable capability query => safe policy, invalid/masked or switched device, mixed-target binaries only when selected. Inspect actual launch attributes and generated instructions; eager/captured MoE T1–8, GR cluster-vs-CTA choice, aux joins and repeated launches. SM89 emits no PDL attributes/instructions; preserve Blackwell opt-out. Distinct build vs hardware evidence; no driver-failure claim.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** T03-V01/V02 pass on applicable targets; inherited source verified with no unguarded alternative or ordering regression. No unnecessary launch-helper rewrite.
- **PRE-LIVE test IDs:** [T03-V01](../tests/02-correctness.md#t03-v01), [T03-V02](../tests/02-correctness.md#t03-v02). 
- **FINAL-LIVE test IDs:** None; no model-backed test in this story.
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

