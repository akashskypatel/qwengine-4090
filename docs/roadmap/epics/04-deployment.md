# Epic 04 — Linux deployment, GPU selection and CPU portability

[Roadmap](../README.md) | [Execution and dependencies](../execution.md) | [Validation rules](../validation.md) | [Domain test specifications](../tests/04-deployment.md)

**Goal:** Install the intended fork, select consistent build/runtime device, preserve portable deployment behavior.

**Suggested owner role:** Build / platform (unassigned). All stories initially NOT STARTED; dependencies are completion/decision gates, not calendar commitments. For optional experiments a rejected candidate may satisfy a decision dependency only with the baseline retained and evidence recorded. See execution.md for status rules.

**Epic acceptance:** required stories pass their applicable tests and shared gates; optional/experimental stories have an explicit evidence-backed disposition or remain deferred; never infer hardware qualification from host tests.

### T09

**Correct bootstrap and Quick Start routing (F07)** · P1 · Required · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00).
- **Code/area:** README.md; get.sh; setup.sh; scripts/install.sh; runtime-manifest.json.
- **Implementation:** Use fork URLs and verify existing checkout origin; preserve update from actual origin and pinned manifest, do not automatically rewrite model revision. Audit documentation/CLI branding and avoid claiming measured speed.
- **Acceptance:** Fresh install builds this repo, not Ada/Blackwell upstream; explicit mismatched checkout behavior.
- **Test IDs:** [T09-V01](../tests/04-deployment.md#t09-v01), [T09-V02](../tests/04-deployment.md#t09-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### T10

**Align selected CUDA device and architecture (F07)** · P1 · Required · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00), [T09](04-deployment.md#t09).
- **Code/area:** scripts/install.sh; CMakeLists.txt; CMakePresets.json; src/engine/engine.cpp; scripts/qwengine.
- **Implementation:** Select explicit visible CUDA device/UUID (respect CUDA_VISIBLE_DEVICES remapping); pass selected architecture and device consistently through build and launch. Runtime checks compiled target vs selected capability before large allocation. Keep single-architecture CMake, no naive 89;120a list.
- **Acceptance:** Both inventory orders and explicit overrides work; fail early on mismatch.
- **Test IDs:** [T10-V01](../tests/04-deployment.md#t10-v01), [T10-V02](../tests/04-deployment.md#t10-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### DEP01

**Portable host CPU ISA and topology contract** · P2 · Optional · NOT STARTED

- **Dependencies:** [T08](03-memory.md#t08), [QA01](01-foundation.md#qa01).
- **Code/area:** CMakeLists.txt; src/kernels/moe/moe_cpu_avx512.cpp; src/model/expert_offload.cu.
- **Implementation:** Isolate scalar/AVX512 BF16 compilation with runtime CPUID/OS support or offer a non-native build profile; handle cpuset/affinity topology; select Cache when unsupported. AVX2 performance backend is separate DEP02.
- **Acceptance:** No illegal instruction on supported weaker CPU and correct capability reporting.
- **Test IDs:** [DEP01-V01](../tests/04-deployment.md#dep01-v01), [DEP01-V02](../tests/04-deployment.md#dep01-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### DEP02

**Optional AVX2 CPU MoE backend** · P3 · Experiment · NOT STARTED

- **Dependencies:** [DEP01](04-deployment.md#dep01), [QA03](01-foundation.md#qa03).
- **Code/area:** src/kernels/moe/moe_cpu_avx512.cpp; CPU dispatch; tests/test_hybrid_moe.cu.
- **Implementation:** Implement only if measured offload CPU is bottleneck on target host. Preserve scalar and AVX512 reference; isolate ISA compilation/runtime guard.
- **Acceptance:** Promote only with C-PERF on hybrid/offload workload and C-NUM.
- **Test IDs:** [DEP02-V01](../tests/04-deployment.md#dep02-v01), [DEP02-V02](../tests/04-deployment.md#dep02-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### DEP03

**Qualify WSL separately (not native Windows)** · P3 · Optional · NOT STARTED

- **Dependencies:** [T08](03-memory.md#t08), [T10](04-deployment.md#t10), [QA01](01-foundation.md#qa01), [QA02](01-foundation.md#qa02).
- **Code/area:** Linux installer; host memory; PLE; GPU/driver detection.
- **Implementation:** Document WSL CUDA driver/host pinned limits, filesystem location and capability restrictions. Test under actual WSL with selected 4090; no native Windows claim.
- **Acceptance:** Only advertise WSL after explicit qualification; unsupported combos rejected.
- **Test IDs:** [DEP03-V01](../tests/04-deployment.md#dep03-v01), [DEP03-V02](../tests/04-deployment.md#dep03-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

