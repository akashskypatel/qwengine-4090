# Epic 06 — Speculation, draft heads and L2

[Roadmap](../README.md) | [Execution and dependencies](../execution.md) | [Validation rules](../validation.md) | [Domain test specifications](../tests/06-speculation.md)

**Goal:** Improve accepted output per wall-clock second while preserving target distribution and explicit mode semantics.

**Suggested owner role:** Inference / performance (unassigned). All stories initially NOT STARTED; dependencies are completion/decision gates, not calendar commitments. For optional experiments a rejected candidate may satisfy a decision dependency only with the baseline retained and evidence recorded. See execution.md for status rules.

**Epic acceptance:** required stories pass their applicable tests and shared gates; optional/experimental stories have an explicit evidence-backed disposition or remain deferred; never infer hardware qualification from host tests.

### E02A

**Allow narrower Auto DFlash widths (F08)** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA03](01-foundation.md#qa03).
- **Code/area:** src/engine/speculation.cpp; src/engine/speculation.h; tests/test_text_and_spec.cpp.
- **Implementation:** Remove full-GPU Auto width pin only for controlled candidate; preserve forced DFlash behavior and lookup/none modes. Use existing online model; reproduce 100 observations accepting 2/7 vs old choice 7. Couple promotion to graph task E02B.
- **Acceptance:** Host policy correct and experiment opt-in until graph coverage and E02B validated.
- **Test IDs:** [E02A-V01](../tests/06-speculation.md#e02a-v01), [E02A-V02](../tests/06-speculation.md#e02a-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E02B

**Warm graph widths and calibrate speculation** · P2 · Experiment · NOT STARTED

- **Dependencies:** [E02A](06-speculation.md#e02a), [T06](03-memory.md#t06), [QA02](01-foundation.md#qa02).
- **Code/area:** src/model/step_graph.cpp; src/engine/speculation.cpp; src/engine/engine.cpp.
- **Implementation:** Capture/warm relevant widths under budget, account capture cost and graph bytes, compare per-width costs and acceptance at 32K/128K/256K and full/hybrid paths. Persist profile only if tied to device/model/config; invalidation on revision or settings change.
- **Acceptance:** Promote Auto width selection only with measured total accepted tokens/sec, preserved explicit modes; if no win keep old default.
- **Test IDs:** [E02B-V01](../tests/06-speculation.md#e02b-v01), [E02B-V02](../tests/06-speculation.md#e02b-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E11A

**Smaller draft vocabulary only if head is hot** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA03](01-foundation.md#qa03), [T05](03-memory.md#t05).
- **Code/area:** src/model/runtime.cpp; src/model/weights.cpp; src/kernels/linear/fp8/shapes/n32768_k2048.cu; src/kernels/dflash/dflash.cu.
- **Implementation:** Profile default 32K/49K head (64/96 MiB codes); if hot, add opt-in 16K/24K shapes, exact vocab map/bytes, special tokens and sequence supplement. Keep full target head unchanged; do not infer L2 residency from nominal size.
- **Acceptance:** Promote only if acceptance-adjusted performance plus quality/coverage gates pass.
- **Test IDs:** [E11A-V01](../tests/06-speculation.md#e11a-v01), [E11A-V02](../tests/06-speculation.md#e11a-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E11B

**L2 cache hint and interference study** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA03](01-foundation.md#qa03).
- **Code/area:** src/kernels/common/l2.cuh; src/kernels/linear/fp8/shapes/; src/kernels/moe/moe_decode.cu.
- **Implementation:** Measure default/hints off and one selective hint policy at a time on 72 MiB 4090; keep existing policy as control, separate from vocabulary experiment. Use same CUDA version; no fixed 96->72 constant rewrite.
- **Acceptance:** Only retain policy with reduced effective traffic and C-PERF.
- **Test IDs:** [E11B-V01](../tests/06-speculation.md#e11b-v01), [E11B-V02](../tests/06-speculation.md#e11b-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

