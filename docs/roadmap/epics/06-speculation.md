# Epic 06 — Speculation, draft heads and L2

[Roadmap](../README.md) | [Execution and dependencies](../execution.md) | [Validation rules](../validation.md) | [Domain test specifications](../tests/06-speculation.md)

**Active baseline:** merged fork `0b9b3d4322f37c30a1ed979563d4670958eb2c56` (upstream `683d4fbe6715b3053f495cac34aac71e48eeb11a`). [Rebaseline decisions](../../reviews/UPSTREAM-4090-rebaseline.md) and [integration handoff](../../reviews/UPSTREAM-4090-next-handoff.md). Source presence is not build or runtime qualification. Historical T00 and review evidence are immutable, not current candidate evidence. QA01-MERGE must pass before further implementation turns; all real model loading/inference remains FINAL-LIVE after QA04. Do not reimplement inherited features; repair only demonstrated residual defects.

**Rebaseline:** Upstream adds pinned DFlash2 download/auto-discovery and selector residency, not a fix to the fork's width controller. Compare explicit no-spec/MTP/DFlash configurations with placement pinned and no implicit installed-drafter substitution.

**Goal:** Improve accepted output per wall-clock second while preserving target distribution and explicit mode semantics.

**Suggested owner role:** Inference / performance (unassigned). Live story status is authoritative in [backlog](../backlog.md); inherited source is not automatically BUILD VERIFIED. **Implementation dependencies are BUILD VERIFIED gates, not live qualification decisions.** All model loading, actual inference, full-model benchmarks and model-backed tests are FINAL-LIVE only, after [QA04](01-foundation.md#qa04). PRE-LIVE work uses source review, host/build checks and synthetic/model-free GPU kernels. Any profiling used to choose candidate implementations before freeze must be synthetic or pre-existing evidence. See [execution rules](../execution.md) and [live qualification](../live-qualification.md).

**Epic acceptance:** first complete all in-scope implementation and PRE-LIVE tests; mark BUILD VERIFIED, not DONE/ACCEPTED. Only after QA04 opens FINAL-LIVE may the associated model-backed tests determine DONE/ACCEPTED/REJECTED. No new substantive implementation may occur inside the live window; failure requiring code changes closes the window and returns to build verification. Synthetic GPU results do not establish model qualification.


**Mandatory edge-case implementation contract:** The task-specific edge cases below are acceptance requirements, not suggestions. Implement them against the actual production interfaces (or a real shared contract with injected dependencies), add independently named assertions and negative cases to the linked test IDs or explicit child tests, and record expected vs actual results. For PRE-LIVE use synthetic/mock inputs; do not load actual models. Model-backed cases remain FINAL-LIVE after QA04. Check [review carry-forward register](../../reviews/carry-forward.md) and [review workflow](../../reviews/README.md); unresolved applicable findings block BUILD VERIFIED. No test may pass on missing assertions, intermittent failure, or a different artifact. Do not weaken thresholds or label a correctness failure environmental without causal evidence.

### E02A

**Allow narrower Auto DFlash widths (F08)** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/engine/speculation.cpp; src/engine/speculation.h; tests/test_text_and_spec.cpp.
- **Implementation:** Use existing DFlash2 Auto controller with pinned newly distributed drafter (metadata only before QA04), explicit none/MTP/DFlash and selector residency kept fixed in comparisons. Full-GPU Auto pin remains unchanged; remove width pin only for controlled candidate, preserve forced DFlash semantics and lookup/none. Reproduce 100 observations 2-of-7 vs old choice 7; couple promotion to E02B.
- **Required edge cases and failure behavior:** 100 observations 2-of-7 vs full width, widths 1–8 and invalid values, zero acceptance/full acceptance, all rejected, lookup and forced DFlash/MTP/none, early stop/EOS, no draft, near-zero probability and residual normalization. Exact emitted vs proposed count and independent seeded distribution tests; Auto candidate opt-in until E02B/final results.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Host policy correct and experiment opt-in until graph coverage and E02B validated.
- **PRE-LIVE test IDs:** [E02A-V00](../tests/06-speculation.md#e02a-v00), [E02A-V01](../tests/06-speculation.md#e02a-v01). 
- **FINAL-LIVE test IDs:** [E02A-V02](../tests/06-speculation.md#e02a-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E02B

**Warm graph widths and calibrate speculation** · P2 · Experiment · NOT STARTED

- **Dependencies:** [E02A](06-speculation.md#e02a), [T06](03-memory.md#t06), [QA02](01-foundation.md#qa02).
- **Code/area:** src/model/step_graph.cpp; src/engine/speculation.cpp; src/engine/engine.cpp.
- **Implementation:** Warm/capture relevant widths under exact budget and record graph bytes/cost and per-width accepted output. Include new upstream 64K k8v8/2048 plus 32K/128K/256K, 128K k8v4 and 256K/chunk512 when admitted, explicit full/hybrid and selector residency. Persist only with exact device/model/drafter/config/artifact identity; invalidate on change.
- **Required edge cases and failure behavior:** Cold/first capture and warm widths 1–8, missing graph/budget insufficient, invalidation on device/flags/model/adapter/context change, failed capture, graph eviction/reuse, forced modes and rollback. No stale graph use, exact phase allocation and same target distribution, synthetic replay pre-live; end-to-end calibration after freeze.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Promote Auto width selection only with measured total accepted tokens/sec, preserved explicit modes; if no win keep old default.
- **PRE-LIVE test IDs:** [E02B-V00](../tests/06-speculation.md#e02b-v00). 
- **FINAL-LIVE test IDs:** [E02B-V01](../tests/06-speculation.md#e02b-v01), [E02B-V02](../tests/06-speculation.md#e02b-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E11A

**Smaller draft vocabulary only if head is hot** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06), [T05](03-memory.md#t05).
- **Code/area:** src/model/runtime.cpp; src/model/weights.cpp; src/kernels/linear/fp8/shapes/n32768_k2048.cu; src/kernels/dflash/dflash.cu.
- **Implementation:** Use model-free synthetic head profiling or pre-existing evidence for 32K/49K (64/96 MiB codes); stage opt-in 16K/24K shapes, exact vocab map/bytes, special tokens and sequence supplement. Keep full target head unchanged; do not infer L2 residency from nominal size.
- **Required edge cases and failure behavior:** Vocab size/map boundary 16K/24K/32K/49K, missing/duplicate/out-of-range IDs, special/control tokens, 512 supplement overlap/duplicate/overflow and empty shortlist, low acceptance, unknown sidecar, target verification unchanged. Reject incompatible maps before load; synthetic exact probability/IDs and layout; real quality final only.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Promote only if acceptance-adjusted performance plus quality/coverage gates pass.
- **PRE-LIVE test IDs:** [E11A-V01](../tests/06-speculation.md#e11a-v01). 
- **FINAL-LIVE test IDs:** [E11A-V02](../tests/06-speculation.md#e11a-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E11B

**L2 cache hint and interference study** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/kernels/common/l2.cuh; src/kernels/linear/fp8/shapes/; src/kernels/moe/moe_decode.cu.
- **Implementation:** Reuse inherited architecture-guarded L2 prefetch and QWENGINE_L2_HINTS=0 fallback; compare default/hints off and at most one justified policy on 72 MiB 4090 with exact same weights and selector placement. No duplicate pre-SM90 prefetch guard, fixed 96->72 rewrite or forced new policy.
- **Required edge cases and failure behavior:** Compare hints off/default/one selectable hint, inherited pre-SM90 prefetch fallback, unsupported PTX/toolkit, short/long contexts and graph replay, interference from simultaneous head/expert/state accesses; no reliance on nominal L2 fit or cache for correctness. Synthetic counters and parity before QA04; actual wall-clock choice final.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Only retain policy with reduced effective traffic and C-PERF.
- **PRE-LIVE test IDs:** [E11B-V01](../tests/06-speculation.md#e11b-v01). 
- **FINAL-LIVE test IDs:** [E11B-V02](../tests/06-speculation.md#e11b-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

