# Epic 01 — Baseline, harness and evidence

[Roadmap](../README.md) | [Execution and dependencies](../execution.md) | [Validation rules](../validation.md) | [Domain test specifications](../tests/01-foundation.md)

**Goal:** Establish reproducible reference measurements, executable tests and evidence contracts before modifying hot paths.

**Suggested owner role:** QA / performance engineering (unassigned). All stories initially NOT STARTED; dependencies are completion/decision gates, not calendar commitments. For optional experiments a rejected candidate may satisfy a decision dependency only with the baseline retained and evidence recorded. See execution.md for status rules.

**Epic acceptance:** required stories pass their applicable tests and shared gates; optional/experimental stories have an explicit evidence-backed disposition or remain deferred; never infer hardware qualification from host tests.

### T00

**Capture reference and preserve defect reproducers** · P0 · Required · NOT STARTED

- **Dependencies:** None.
- **Code/area:** qwengine-4090.md; CMakePresets.json; apps/bench; apps/profile; tests/.
- **Implementation:** Pin source, model/drafter/adapter hashes, compiler, driver, GPU UUID/SM count, CPU, OS, power/clocks, free VRAM, requested/resolved flags, placement and seeds. Preserve F01 stale-tag trace and F02 byte arithmetic; do not mark either GPU defect reproduced from host-only evidence. Save baseline manifests and logs under an evidence directory.
- **Acceptance:** Reference manifest and executable host reproducers committed; hardware availability recorded, existing Linux/SM89 build attempted only where available.
- **Test IDs:** [T00-V01](../tests/01-foundation.md#t00-v01), [T00-V02](../tests/01-foundation.md#t00-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### QA01

**Make host/GPU/fixture test outcomes explicit** · P0 · Required · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00).
- **Code/area:** tests/CMakeLists.txt; tests/test_vision_mrope.cu; tests/test_text_and_spec.cpp; tests/test_loop.cu.
- **Implementation:** Add deterministic host test target for pure contracts and parameterized fixture/model/adapter paths; eliminate developer absolute paths in qualification. Preserve existing seven suites. Register explicit SKIP/BLOCKED versus FAIL; add test listing by label and per-platform capability checks. Document exact fixture versions/hashes and commands.
- **Acceptance:** Host tests can run without a CUDA device; fixture-backed qualification reports actual executed assertions, never a green skipped test.
- **Test IDs:** [QA01-V01](../tests/01-foundation.md#qa01-v01), [QA01-V02](../tests/01-foundation.md#qa01-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### QA02

**Build repeatable benchmark and allocation telemetry** · P0 · Required · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00).
- **Code/area:** apps/bench/qwengine_bench.cpp; apps/bench/qwengine_bench_support.cpp; apps/profile/qwengine_profile.cpp; src/engine/engine.cpp; src/model/runtime.cpp.
- **Implementation:** Add machine-readable raw samples, stage timing, graph width/capture costs, accepted output count, TTFT, prefill, decode, resident layers, per-phase device/pinned/ordinary RAM, cache/transfer counters and cold/warm PLE. Capture Nsight Systems and Compute metadata without requiring profiler for normal execution. Implement comparison script and evidence schema from validation.md.
- **Acceptance:** A/B reports generated from raw runs with fixed configuration and confidence intervals; telemetry overhead separately measured.
- **Test IDs:** [QA02-V01](../tests/01-foundation.md#qa02-v01), [QA02-V02](../tests/01-foundation.md#qa02-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### QA03

**Qualify corrected 4090 reference before experiments** · P0 · Required · NOT STARTED

- **Dependencies:** [T01](02-correctness.md#t01), [T02](02-correctness.md#t02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06), [T07](03-memory.md#t07), [T08](03-memory.md#t08), [T09](04-deployment.md#t09), [T10](04-deployment.md#t10), [QA01](01-foundation.md#qa01), [QA02](01-foundation.md#qa02).
- **Code/area:** tests/; apps/bench/; runtime-manifest.json.
- **Implementation:** Run the corrected reference matrix on the intended available 4090 OS; retain pre-fix and corrected results separately. Establish measured headroom, baseline tolerances and primary metrics before E tasks. Windows hardware qualification is independently gated by W06; Linux baseline is not proof of Windows. Host-only work may proceed without this gate, performance promotion may not.
- **Acceptance:** At least low-latency text profile qualified on a real 4090; additional profiles explicitly admitted or rejected, no unsupported configuration advertised.
- **Test IDs:** [QA03-V01](../tests/01-foundation.md#qa03-v01), [QA03-V02](../tests/01-foundation.md#qa03-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

