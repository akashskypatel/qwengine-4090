# Epic 09 — Qualification and deferred architecture

[Roadmap](../README.md) | [Execution and dependencies](../execution.md) | [Validation rules](../validation.md) | [Domain test specifications](../tests/09-release.md)

**Goal:** Publish only measured profiles; optional architectural work remains separate from single-session release.

**Suggested owner role:** Release / architecture (unassigned). All stories initially NOT STARTED; dependencies are completion/decision gates, not calendar commitments. For optional experiments a rejected candidate may satisfy a decision dependency only with the baseline retained and evidence recorded. See execution.md for status rules.

**Epic acceptance:** required stories pass their applicable tests and shared gates; optional/experimental stories have an explicit evidence-backed disposition or remain deferred; never infer hardware qualification from host tests.

### E12

**Publish qualified 4090 profiles and defaults** · P0 · Required release gate · NOT STARTED

- **Dependencies:** [QA03](01-foundation.md#qa03).
- **Code/area:** README.md; runtime-manifest.json; scripts/qwengine; scripts/install.sh; benchmark evidence.
- **Implementation:** Choose defaults based on corrected baseline plus accepted experiments only. Report 32K low-latency, 128K general, 256K long (within checkpoint limit), loop separate; actual placement/reserves/feature flags, cold/warm, quality and exact environment. Windows claim requires W06; multimedia/audio requires applicable MM tasks. No promised tok/s, no unsupported defaults. E tasks not mandatory to ship; record ACCEPTED/REJECTED/DEFERRED decisions.
- **Acceptance:** Every advertised profile has a real evidence record and exact reproducible flags; rejected/blocked features not silently enabled.
- **Test IDs:** [E12-V01](../tests/09-release.md#e12-v01), [E12-V02](../tests/09-release.md#e12-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### A01

**Bounded host staging fallback** · P3 · Deferred · NOT STARTED

- **Dependencies:** [T08](03-memory.md#t08).
- **Code/area:** src/model/expert_offload.cu; src/core/host_memory.cpp.
- **Implementation:** If platform requires it, implement limited pinned DMA staging from pageable experts/embeddings with explicit lifetime/order, instead of rejecting; preserve F01 ownership.
- **Acceptance:** Only supported combinations exposed; bounded staging and no wrong-layer data.
- **Test IDs:** [A01-V01](../tests/09-release.md#a01-v01), [A01-V02](../tests/09-release.md#a01-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### A02

**Looped hybrid CUDA graph support** · P3 · Deferred · NOT STARTED

- **Dependencies:** [T01](02-correctness.md#t01), [T06](03-memory.md#t06), [QA03](01-foundation.md#qa03).
- **Code/area:** src/model/step_graph.cpp; src/model/forward.cpp; src/model/expert_offload.cu.
- **Implementation:** Design graph segments keyed by actual loop successor/pass/state and legal offload events; current eager loop fallback remains. Gate by measured bottleneck.
- **Acceptance:** No graph reuse across incompatible pass/range; C-PERF vs looped eager.
- **Test IDs:** [A02-V01](../tests/09-release.md#a02-v01), [A02-V02](../tests/09-release.md#a02-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### A03

**Frequency/cost-aware non-prefix expert placement** · P3 · Deferred · NOT STARTED

- **Dependencies:** [T01](02-correctness.md#t01), [T02](02-correctness.md#t02), [T06](03-memory.md#t06), [QA03](01-foundation.md#qa03).
- **Code/area:** src/model/weights.cpp; src/model/expert_offload.cu; src/model/step_graph.cpp.
- **Implementation:** Design per-layer identity and arbitrary graph segments; measure routing/hit/miss costs and compare contiguous prefix placement under same VRAM. Do not break prefix assumption without graph changes.
- **Acceptance:** Only promote if validated across prompts and real placement budget.
- **Test IDs:** [A03-V01](../tests/09-release.md#a03-v01), [A03-V02](../tests/09-release.md#a03-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### A04

**Continuous multi-sequence batching discovery** · P3 · Deferred · NOT STARTED

- **Dependencies:** [QA03](01-foundation.md#qa03).
- **Code/area:** src/engine/engine.cpp; src/engine/session.cpp; src/model/state.cpp; src/model/step_graph.cpp.
- **Implementation:** Design RFC first: independent recurrent/KV/PLE state, per-request RNG, cancellation, admission, batching/routing and verify semantics, fairness; one active request today. Implementation must be split into child stories for state isolation, scheduler, batched kernels, cancellation, throughput; no speculative width confused with concurrency.
- **Acceptance:** RFC reviewed with memory model and explicit tests; no concurrency claim until child implementation qualifies.
- **Test IDs:** [A04-V01](../tests/09-release.md#a04-v01), [A04-V02](../tests/09-release.md#a04-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

