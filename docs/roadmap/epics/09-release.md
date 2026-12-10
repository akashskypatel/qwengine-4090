# Epic 09 — Qualification and deferred architecture

[Roadmap](../README.md) | [Tests](../tests/09-release.md) | [Execution](../execution.md)

**Scope:** [Functional-only test policy](../../reviews/FUNCTIONAL-TEST-SCOPE.md) supersedes all previous procedural handoffs. Baseline merged 0b9b3d4; preserve inherited architecture support and existing substantive fixes. All model loading/inference deferred until QA04; no separate procedural qualification or trust-chain implementation. See [current implementation handoff](../../reviews/FUNCTIONAL-TEST-next-handoff.md).

**Goal:** Publish only measured profiles; optional architectural work remains separate from single-session release.

Build normally and execute the applicable functional PRE-LIVE checks. FINAL-LIVE tests are deferred, not implementation prerequisites. A required functional failure blocks the affected change; optional candidates can be rejected. Reuse actual assertions/results, not repeated paperwork. No procedural test requirements.

### E12

**Publish qualified 4090 profiles and defaults** · P0 · Required release gate · NOT STARTED

- **Dependencies:** [QA04](01-foundation.md#qa04), [QA03](01-foundation.md#qa03), [W06](08-windows.md#w06). W06 required for the intended native Windows release; any Linux-only release requires an explicitly approved scope exclusion. Also requires final disposition of every selected test/candidate in the QA04 scope manifest.
- **Code/area:** README.md; runtime-manifest.json; scripts/qwengine; scripts/install.sh; benchmark evidence.
- **Implementation:** FINAL-LIVE closeout: choose measured supported defaults among existing built variants, run integrated final functional workloads on intended platforms and publish measured limits/results. No separate documentation/claim-traceability test. Only substantive fixes require return to implementation and re-freeze.
- **Functional edge cases:** Final actual selected defaults startup/first capture/repeated workload on intended OS, correct outputs, accepted tokens, memory/quality/performance and rejected variants disabled. No separate documentation/release evidence audit test.
- **Acceptance:** Actual integrated selected defaults pass functional/quality/memory/performance gates; publish only supported measured profiles.
- **PRE-LIVE tests:** None.
- **FINAL-LIVE tests:** [E12-V02](../tests/09-release.md#e12-v02)

### A01

**Bounded host staging fallback** · P3 · Deferred · NOT STARTED

- **Dependencies:** [T08](03-memory.md#t08).
- **Code/area:** src/model/expert_offload.cu; src/core/host_memory.cpp.
- **Implementation:** If platform requires it, implement limited pinned DMA staging from pageable experts/embeddings with explicit lifetime/order, instead of rejecting; preserve F01 ownership.
- **Functional edge cases:** Pageable/registered failures, zero/undersized staging pool, partial DMA, T96/97 and multi-chunk, repeated/nonsequential layers, producer/consumer delays and cancellation. Bounded pinned bytes, exact ownership/identity and no null UVA; unsupported cases rejected before execution. Preserve T01 event invariants.
- **Acceptance:** Only supported combinations exposed; bounded staging and no wrong-layer data.
- **PRE-LIVE tests:** [A01-V01](../tests/09-release.md#a01-v01)
- **FINAL-LIVE tests:** [A01-V02](../tests/09-release.md#a01-v02)

### A02

**Looped hybrid CUDA graph support** · P3 · Deferred · NOT STARTED

- **Dependencies:** [T01](02-correctness.md#t01), [T06](03-memory.md#t06), [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03).
- **Code/area:** src/model/step_graph.cpp; src/model/forward.cpp; src/model/expert_offload.cu.
- **Implementation:** Design graph segments keyed by actual loop successor/pass/state and legal offload events; current eager loop fallback remains. Use synthetic state/graph measurements or existing evidence to select a candidate before freeze if this deferred track is in scope.
- **Functional edge cases:** Loop pass/core/depth/rank and graph key invalidation, repeated/nonsequential successor, mixed offload, graph width tails, rollback/cancel/reset and failed capture; no stale graph reuse, exact per-pass state, F01 staging and loop reduction race regression; eager fallback safe. Candidate only before final.
- **Acceptance:** No graph reuse across incompatible pass/range; C-PERF vs looped eager.
- **PRE-LIVE tests:** [A02-V00](../tests/09-release.md#a02-v00)
- **FINAL-LIVE tests:** [A02-V01](../tests/09-release.md#a02-v01), [A02-V02](../tests/09-release.md#a02-v02)

### A03

**Frequency/cost-aware non-prefix expert placement** · P3 · Deferred · NOT STARTED

- **Dependencies:** [T01](02-correctness.md#t01), [T02](02-correctness.md#t02), [T06](03-memory.md#t06), [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03).
- **Code/area:** src/model/weights.cpp; src/model/expert_offload.cu; src/model/step_graph.cpp.
- **Implementation:** Design per-layer identity and arbitrary graph segments; use synthetic routing/hit/miss traces to stage selectable placement variants under the same budget; perform actual-model comparison only in FINAL-LIVE. Do not break prefix assumption without graph changes.
- **Functional edge cases:** Noncontiguous layer sets incl all/none/single and boundaries, logical→physical mapping, repeated/duplicate/invalid layer, cache reuse, graph segmentation, same exact budget, CPU fallbacks and stale tag generation. Compare actual distinct layer sentinels; no invalid prefix assumption or hidden extra residency.
- **Acceptance:** Only promote if validated across prompts and real placement budget.
- **PRE-LIVE tests:** [A03-V01](../tests/09-release.md#a03-v01)
- **FINAL-LIVE tests:** [A03-V02](../tests/09-release.md#a03-v02)

### A04

**Deferred multi-sequence batching RFC** · P3 · Deferred design only

- **Dependencies:** None for current delivery.
- **Code/area:** src/engine/engine.cpp; src/engine/session.cpp; src/model/state.cpp; src/model/step_graph.cpp.
- **Implementation:** Deferred architecture RFC only; no current implementation, test, build or freeze dependency. If selected in a later scope, split actual concurrency implementation into independently functional children and specify relevant tests then. Do not confuse speculative width with concurrency.
- **Functional edge cases:** Deferred RFC only. If later implemented, test independent KV/GDN/PLE/RNG and graph/cache state, 1/2/4 requests, differing lengths/seeds, cancellation, fairness, prefix copy-on-write, OOM admission/rollback and serial parity. No current RFC review test or future live placeholder.
- **Acceptance:** No current test or delivery gate; any future implementation gets its own functional tests.
- **PRE-LIVE tests:** None.
- **FINAL-LIVE tests:** None.
