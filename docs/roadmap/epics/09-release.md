# Epic 09 — Qualification and deferred architecture

[Roadmap](../README.md) | [Execution and dependencies](../execution.md) | [Validation rules](../validation.md) | [Domain test specifications](../tests/09-release.md)

**Active baseline:** merged fork `0b9b3d4322f37c30a1ed979563d4670958eb2c56` (upstream `683d4fbe6715b3053f495cac34aac71e48eeb11a`). [Rebaseline decisions](../../reviews/UPSTREAM-4090-rebaseline.md) and [integration handoff](../../reviews/UPSTREAM-4090-next-handoff.md). Source presence is not build or runtime qualification. Historical T00 and review evidence are immutable, not current candidate evidence. QA01-MERGE must pass before further implementation turns; all real model loading/inference remains FINAL-LIVE after QA04. Do not reimplement inherited features; repair only demonstrated residual defects.

**Rebaseline:** Upstream benchmark claims are external reference data, not this merged fork's qualification. Retain release gates, optional architecture RFCs, evidence-based defaults and no live-before-freeze.

**Goal:** Publish only measured profiles; optional architectural work remains separate from single-session release.

**Suggested owner role:** Release / architecture (unassigned). Live story status is authoritative in [backlog](../backlog.md); inherited source is not automatically BUILD VERIFIED. **Implementation dependencies are BUILD VERIFIED gates, not live qualification decisions.** All model loading, actual inference, full-model benchmarks and model-backed tests are FINAL-LIVE only, after [QA04](01-foundation.md#qa04). PRE-LIVE work uses source review, host/build checks and synthetic/model-free GPU kernels. Any profiling used to choose candidate implementations before freeze must be synthetic or pre-existing evidence. See [execution rules](../execution.md) and [live qualification](../live-qualification.md).

**Epic acceptance:** first complete all in-scope implementation and PRE-LIVE tests; mark BUILD VERIFIED, not DONE/ACCEPTED. Only after QA04 opens FINAL-LIVE may the associated model-backed tests determine DONE/ACCEPTED/REJECTED. No new substantive implementation may occur inside the live window; failure requiring code changes closes the window and returns to build verification. Synthetic GPU results do not establish model qualification.


**Mandatory edge-case implementation contract:** The task-specific edge cases below are acceptance requirements, not suggestions. Implement them against the actual production interfaces (or a real shared contract with injected dependencies), add independently named assertions and negative cases to the linked test IDs or explicit child tests, and record expected vs actual results. For PRE-LIVE use synthetic/mock inputs; do not load actual models. Model-backed cases remain FINAL-LIVE after QA04. Check [review carry-forward register](../../reviews/carry-forward.md) and [review workflow](../../reviews/README.md); unresolved applicable findings block BUILD VERIFIED. No test may pass on missing assertions, intermittent failure, or a different artifact. Do not weaken thresholds or label a correctness failure environmental without causal evidence.

### E12

**Publish qualified 4090 profiles and defaults** · P0 · Required release gate · NOT STARTED

- **Dependencies:** [QA04](01-foundation.md#qa04), [QA03](01-foundation.md#qa03), [W06](08-windows.md#w06). W06 required for the intended native Windows release; any Linux-only release requires an explicitly approved scope exclusion. Also requires final disposition of every selected test/candidate in the QA04 scope manifest.
- **Code/area:** README.md; runtime-manifest.json; scripts/qwengine; scripts/install.sh; benchmark evidence.
- **Implementation:** FINAL-LIVE only after all selected tests recorded. Choose among frozen build-verified options using corrected merged control and accepted experiments. Record upstream 64K/2048, 128K k8v4/2048 and 256K k8v8/512 as comparison candidates, not guaranteed profiles; publish admitted/measured 32K/64K/128K/256K or explicit rejection, loop separate. Upstream 843 tok/s and memory figures external only, never copied as fork results. Explicit spec/drafter/embedding/codebook placement and reserves, actual platform/flags/quality/cold/warm. W06 for native claim, MM scope for media. No substantive code after freeze; unselected optional optimization work not mandatory, no unsupported defaults.
- **Required edge cases and failure behavior:** Require all applicable selected tests/candidates and review findings disposition, exact frozen artifact hashes, final integrated selected defaults rerun. Check stale manifest/driver/flags/changed build, unsupported profile, missing model/fixture, failed/blocked/skipped required case and optional rejected variant disabled. No extrapolating 5090 or WSL results; re-freeze if substantive changes required.
- **Final acceptance:** Every advertised profile has a real evidence record and exact reproducible flags; rejected/blocked features not silently enabled.
- **PRE-LIVE test IDs:** None (final qualification only). 
- **FINAL-LIVE test IDs:** [E12-V01](../tests/09-release.md#e12-v01), [E12-V02](../tests/09-release.md#e12-v02).
- **Fail/stop:** QA04 must PASS before this story runs; applicable live FAIL blocks qualification, missing eligible hardware/fixture is BLOCKED. If a failure needs substantive changes, stop live testing, reopen implementation and build gates, then freeze again.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### A01

**Bounded host staging fallback** · P3 · Deferred · NOT STARTED

- **Dependencies:** [T08](03-memory.md#t08).
- **Code/area:** src/model/expert_offload.cu; src/core/host_memory.cpp.
- **Implementation:** If platform requires it, implement limited pinned DMA staging from pageable experts/embeddings with explicit lifetime/order, instead of rejecting; preserve F01 ownership.
- **Required edge cases and failure behavior:** Pageable/registered failures, zero/undersized staging pool, partial DMA, T96/97 and multi-chunk, repeated/nonsequential layers, producer/consumer delays and cancellation. Bounded pinned bytes, exact ownership/identity and no null UVA; unsupported cases rejected before execution. Preserve T01 event invariants.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Only supported combinations exposed; bounded staging and no wrong-layer data.
- **PRE-LIVE test IDs:** [A01-V01](../tests/09-release.md#a01-v01). 
- **FINAL-LIVE test IDs:** [A01-V02](../tests/09-release.md#a01-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### A02

**Looped hybrid CUDA graph support** · P3 · Deferred · NOT STARTED

- **Dependencies:** [T01](02-correctness.md#t01), [T06](03-memory.md#t06), [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03).
- **Code/area:** src/model/step_graph.cpp; src/model/forward.cpp; src/model/expert_offload.cu.
- **Implementation:** Design graph segments keyed by actual loop successor/pass/state and legal offload events; current eager loop fallback remains. Use synthetic state/graph measurements or existing evidence to select a candidate before freeze if this deferred track is in scope.
- **Required edge cases and failure behavior:** Loop pass/core/depth/rank and graph key invalidation, repeated/nonsequential successor, mixed offload, graph width tails, rollback/cancel/reset and failed capture; no stale graph reuse, exact per-pass state, F01 staging and loop reduction race regression; eager fallback safe. Candidate only before final.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** No graph reuse across incompatible pass/range; C-PERF vs looped eager.
- **PRE-LIVE test IDs:** [A02-V00](../tests/09-release.md#a02-v00). 
- **FINAL-LIVE test IDs:** [A02-V01](../tests/09-release.md#a02-v01), [A02-V02](../tests/09-release.md#a02-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### A03

**Frequency/cost-aware non-prefix expert placement** · P3 · Deferred · NOT STARTED

- **Dependencies:** [T01](02-correctness.md#t01), [T02](02-correctness.md#t02), [T06](03-memory.md#t06), [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03).
- **Code/area:** src/model/weights.cpp; src/model/expert_offload.cu; src/model/step_graph.cpp.
- **Implementation:** Design per-layer identity and arbitrary graph segments; use synthetic routing/hit/miss traces to stage selectable placement variants under the same budget; perform actual-model comparison only in FINAL-LIVE. Do not break prefix assumption without graph changes.
- **Required edge cases and failure behavior:** Noncontiguous layer sets incl all/none/single and boundaries, logical→physical mapping, repeated/duplicate/invalid layer, cache reuse, graph segmentation, same exact budget, CPU fallbacks and stale tag generation. Compare actual distinct layer sentinels; no invalid prefix assumption or hidden extra residency.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Only promote if validated across prompts and real placement budget.
- **PRE-LIVE test IDs:** [A03-V01](../tests/09-release.md#a03-v01). 
- **FINAL-LIVE test IDs:** [A03-V02](../tests/09-release.md#a03-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### A04

**Continuous multi-sequence batching discovery** · P3 · Deferred · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/engine/engine.cpp; src/engine/session.cpp; src/model/state.cpp; src/model/step_graph.cpp.
- **Implementation:** Design RFC first: independent recurrent/KV/PLE state, per-request RNG, cancellation, admission, batching/routing and verify semantics, fairness; one active request today. If implementation is selected for this release, all child stories must be split and BUILD VERIFIED before QA04; implementation must be split into child stories for state isolation, scheduler, batched kernels, cancellation, throughput; no speculative width confused with concurrency.
- **Required edge cases and failure behavior:** RFC only unless separately selected child scope: 1/2/4 sequences, differing lengths/seed/stop/cancel, empty queue, full queue, fairness, shared prefix copy-on-write, eviction and independent KV/GDN/PLE/RNG, OOM admission and rollback. Prove no cross-sequence state/graph/cache alias, no starvation, per-sequence distribution vs serial; separate child test gates before any live multi-sequence testing.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** RFC reviewed with memory model and explicit tests; no concurrency claim until child implementation qualifies.
- **PRE-LIVE test IDs:** [A04-V01](../tests/09-release.md#a04-v01). 
- **FINAL-LIVE test IDs:** [A04-V02](../tests/09-release.md#a04-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

