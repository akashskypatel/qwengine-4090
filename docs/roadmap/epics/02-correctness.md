# Epic 02 — MoE staging, cache and launch correctness

[Roadmap](../README.md) | [Execution and dependencies](../execution.md) | [Validation rules](../validation.md) | [Domain test specifications](../tests/02-correctness.md)

**Goal:** Eliminate conditional wrong-weight execution and admission/launch defects without scheduling changes.

**Suggested owner role:** CUDA / runtime (unassigned). All stories initially NOT STARTED; dependencies are completion/decision gates, not calendar commitments. For optional experiments a rejected candidate may satisfy a decision dependency only with the baseline retained and evidence recorded. See execution.md for status rules.

**Epic acceptance:** required stories pass their applicable tests and shared gates; optional/experimental stories have an explicit evidence-backed disposition or remain deferred; never infer hardware qualification from host tests.

### T01

**Repair double-buffer ownership and ordering (F01)** · P0 · Required · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00).
- **Code/area:** src/model/expert_offload.cu; src/model/expert_offload.h; src/model/forward.cpp; tests/test_hybrid_moe.cu; tests/test_loop.cu.
- **Implementation:** Model each buffer as invalid/producing/ready/consuming with actual layer identity and completion events. Invalidate before overwrite, wait for previous DMA producer and compute consumer, then publish new tag; prevent duplicate/stale hits. Disable lookahead for nonsequential loop order until real successor support is proven. Do not change scheduling or precision.
- **Acceptance:** Correct weights for every requested layer under all permitted schedules; loop+offload remains disabled/unqualified until GPU tests pass.
- **Test IDs:** [T01-V01](../tests/02-correctness.md#t01-v01), [T01-V02](../tests/02-correctness.md#t01-v02), [T01-V03](../tests/02-correctness.md#t01-v03).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### T02

**Unify expert-cache capacity and minimum admission (F02)** · P1 · Required · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00).
- **Code/area:** src/model/expert_offload.cu; src/model/expert_offload.h; src/model/runtime.cpp; include/qwengine/types.h; tests/test_hybrid_moe.cu.
- **Implementation:** Replace conservative inverse with exact aligned layout round-trip; compute minimum width-8 capacity from 8x8 distinct routes. Constructor must never increase admitted bytes. Explicit cache zero/small budget must be rejected or documented deterministic fallback; opportunistic Hybrid promotion declines when all slots pinned. Feed exact minimum to T06.
- **Acceptance:** No self-eviction for legal verify width; every cache allocation fits budget; documented zero semantics.
- **Test IDs:** [T02-V01](../tests/02-correctness.md#t02-v01), [T02-V02](../tests/02-correctness.md#t02-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### T03

**Centralize PDL gating (F06)** · P1 · Required · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00).
- **Code/area:** src/kernels/moe/moe_decode.cu; src/kernels/common/pdl.cuh; src/core/pdl.cuh; CMakeLists.txt.
- **Implementation:** Route local MoE launch through a single capability-aware policy. SM89 emits neither PDL launch attributes nor unsupported device instructions. Preserve Blackwell call-level opt-out and existing aux stream ordering; do not claim any specific old driver failure.
- **Acceptance:** One consistent launch contract and no unrelated fusion changes.
- **Test IDs:** [T03-V01](../tests/02-correctness.md#t03-v01), [T03-V02](../tests/02-correctness.md#t03-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

