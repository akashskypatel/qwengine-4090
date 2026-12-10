# Epic 06 — Speculation, draft heads and L2

[Roadmap](../README.md) | [Tests](../tests/06-speculation.md) | [Execution](../execution.md)

**Scope:** [Functional-only test policy](../../reviews/FUNCTIONAL-TEST-SCOPE.md) supersedes all previous procedural handoffs. Baseline merged 0b9b3d4; preserve inherited architecture support and existing substantive fixes. All model loading/inference deferred until QA04; no separate procedural qualification or trust-chain implementation. See [current implementation handoff](../../reviews/FUNCTIONAL-TEST-next-handoff.md).

**Goal:** Improve accepted output per wall-clock second while preserving target distribution and explicit mode semantics.

Build normally and execute the applicable functional PRE-LIVE checks. FINAL-LIVE tests are deferred, not implementation prerequisites. A required functional failure blocks the affected change; optional candidates can be rejected. Reuse actual assertions/results, not repeated paperwork. No procedural test requirements.

### E02A

**Allow narrower Auto DFlash widths (F08)** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/engine/speculation.cpp; src/engine/speculation.h; tests/test_text_and_spec.cpp.
- **Implementation:** Use existing DFlash2 Auto controller with pinned newly distributed drafter (metadata only before QA04), explicit none/MTP/DFlash and selector residency kept fixed in comparisons. Full-GPU Auto pin remains unchanged; remove width pin only for controlled candidate, preserve forced DFlash semantics and lookup/none. Reproduce 100 observations 2-of-7 vs old choice 7; couple promotion to E02B.
- **Functional edge cases:** 100 observations 2-of-7 vs full width, widths 1–8 and invalid values, zero acceptance/full acceptance, all rejected, lookup and forced DFlash/MTP/none, early stop/EOS, no draft, near-zero probability and residual normalization. Exact emitted vs proposed count and independent seeded distribution tests; Auto candidate opt-in until E02B/final results.
- **Acceptance:** Host policy correct and experiment opt-in until graph coverage and E02B validated.
- **PRE-LIVE tests:** [E02A-V01](../tests/06-speculation.md#e02a-v01)
- **FINAL-LIVE tests:** [E02A-V02](../tests/06-speculation.md#e02a-v02)

### E02B

**Warm graph widths and calibrate speculation** · P2 · Experiment · NOT STARTED

- **Dependencies:** [E02A](06-speculation.md#e02a), [T06](03-memory.md#t06), [QA02](01-foundation.md#qa02).
- **Code/area:** src/model/step_graph.cpp; src/engine/speculation.cpp; src/engine/engine.cpp.
- **Implementation:** Warm/capture relevant widths under exact budget and record graph bytes/cost and per-width accepted output. Include new upstream 64K k8v8/2048 plus 32K/128K/256K, 128K k8v4 and 256K/chunk512 when admitted, explicit full/hybrid and selector residency. Persist only with exact device/model/drafter/config/artifact identity; invalidate on change.
- **Functional edge cases:** Cold/first capture and warm widths 1–8, missing graph/budget insufficient, invalidation on device/flags/model/adapter/context change, failed capture, graph eviction/reuse, forced modes and rollback. No stale graph use, exact phase allocation and same target distribution, synthetic replay pre-live; end-to-end calibration after freeze.
- **Acceptance:** Promote Auto width selection only with measured total accepted tokens/sec, preserved explicit modes; if no win keep old default.
- **PRE-LIVE tests:** [E02B-V00](../tests/06-speculation.md#e02b-v00)
- **FINAL-LIVE tests:** [E02B-V01](../tests/06-speculation.md#e02b-v01), [E02B-V02](../tests/06-speculation.md#e02b-v02)

### E11A

**Smaller draft vocabulary only if head is hot** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06), [T05](03-memory.md#t05).
- **Code/area:** src/model/runtime.cpp; src/model/weights.cpp; src/kernels/linear/fp8/shapes/n32768_k2048.cu; src/kernels/dflash/dflash.cu.
- **Implementation:** Use model-free synthetic head profiling or pre-existing evidence for 32K/49K (64/96 MiB codes); stage opt-in 16K/24K shapes, exact vocab map/bytes, special tokens and sequence supplement. Keep full target head unchanged; do not infer L2 residency from nominal size.
- **Functional edge cases:** Vocab size/map boundary 16K/24K/32K/49K, missing/duplicate/out-of-range IDs, special/control tokens, 512 supplement overlap/duplicate/overflow and empty shortlist, low acceptance, unknown sidecar, target verification unchanged. Reject incompatible maps before load; synthetic exact probability/IDs and layout; real quality final only.
- **Acceptance:** Promote only if acceptance-adjusted performance plus quality/coverage gates pass.
- **PRE-LIVE tests:** [E11A-V01](../tests/06-speculation.md#e11a-v01)
- **FINAL-LIVE tests:** [E11A-V02](../tests/06-speculation.md#e11a-v02)

### E11B

**L2 cache hint and interference study** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/kernels/common/l2.cuh; src/kernels/linear/fp8/shapes/; src/kernels/moe/moe_decode.cu.
- **Implementation:** Reuse inherited architecture-guarded L2 prefetch and QWENGINE_L2_HINTS=0 fallback; compare default/hints off and at most one justified policy on 72 MiB 4090 with exact same weights and selector placement. No duplicate pre-SM90 prefetch guard, fixed 96->72 rewrite or forced new policy.
- **Functional edge cases:** Compare hints off/default/one selectable hint, inherited pre-SM90 prefetch fallback, unsupported PTX/toolkit, short/long contexts and graph replay, interference from simultaneous head/expert/state accesses; no reliance on nominal L2 fit or cache for correctness. Synthetic counters and parity before QA04; actual wall-clock choice final.
- **Acceptance:** Only retain policy with reduced effective traffic and C-PERF.
- **PRE-LIVE tests:** [E11B-V01](../tests/06-speculation.md#e11b-v01)
- **FINAL-LIVE tests:** [E11B-V02](../tests/06-speculation.md#e11b-v02)
