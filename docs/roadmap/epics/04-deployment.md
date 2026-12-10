# Epic 04 — Linux deployment, GPU selection and CPU portability

[Roadmap](../README.md) | [Execution and dependencies](../execution.md) | [Validation rules](../validation.md) | [Domain test specifications](../tests/04-deployment.md)

**Goal:** Install the intended fork, select consistent build/runtime device, preserve portable deployment behavior.

**Suggested owner role:** Build / platform (unassigned). All stories initially NOT STARTED. **Implementation dependencies are BUILD VERIFIED gates, not live qualification decisions.** All model loading, actual inference, full-model benchmarks and model-backed tests are FINAL-LIVE only, after [QA04](01-foundation.md#qa04). PRE-LIVE work uses source review, host/build checks and synthetic/model-free GPU kernels. Any profiling used to choose candidate implementations before freeze must be synthetic or pre-existing evidence. See [execution rules](../execution.md) and [live qualification](../live-qualification.md).

**Epic acceptance:** first complete all in-scope implementation and PRE-LIVE tests; mark BUILD VERIFIED, not DONE/ACCEPTED. Only after QA04 opens FINAL-LIVE may the associated model-backed tests determine DONE/ACCEPTED/REJECTED. No new substantive implementation may occur inside the live window; failure requiring code changes closes the window and returns to build verification. Synthetic GPU results do not establish model qualification.


**Mandatory edge-case implementation contract:** The task-specific edge cases below are acceptance requirements, not suggestions. Implement them against the actual production interfaces (or a real shared contract with injected dependencies), add independently named assertions and negative cases to the linked test IDs or explicit child tests, and record expected vs actual results. For PRE-LIVE use synthetic/mock inputs; do not load actual models. Model-backed cases remain FINAL-LIVE after QA04. Check [review carry-forward register](../../reviews/carry-forward.md) and [review workflow](../../reviews/README.md); unresolved applicable findings block BUILD VERIFIED. No test may pass on missing assertions, intermittent failure, or a different artifact. Do not weaken thresholds or label a correctness failure environmental without causal evidence.

### T09

**Correct bootstrap and Quick Start routing (F07)** · P1 · Required · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00).
- **Code/area:** README.md; get.sh; setup.sh; scripts/install.sh; runtime-manifest.json.
- **Implementation:** Use fork URLs and verify existing checkout origin; preserve update from actual origin and pinned manifest, do not automatically rewrite model revision. Audit documentation/CLI branding and avoid claiming measured speed.
- **Requirements recorded from the T00 independent review (T00-R01; recorded, not implemented in T00-R01):** the private-toolkit bootstrap is incomplete — `scripts/install.sh`'s `ensure_link` list (L480-482) omits `libcublas.so -> libcublas.so.13`, and the pinned nvidia-cublas wheel ships only the versioned `libcublas.so.13`, so `find_library(NAMES cublas)` fails on a clean host with no system CUDA and `CUDA::cublas` (linked by `qwengine-ablate`, `apps/CMakeLists.txt` L31) is unfindable; observed as a hard configure failure and worked around by an extra symlink (deviation D4) in `evidence/T00/linux-x86_64-wsl2/e9089fd/20261209T201344Z/` and the T00-R01 reconstruction. Fix the installer's symlink list and add a toolkit completeness check covering every unversioned library CMake actually resolves.
- **Requirements recorded from the T00-R01 independent-review follow-ups (recorded, not implemented in QA01):** R01-03 — Windows-safe path handling (reserved device names, trailing-dot/space normalization, case-insensitive collisions) applies to installer/manifest path validation on Windows; full scope recorded under [W01](08-windows.md#w01), cross-referenced here per review disposition.
- **Required edge cases and failure behavior:** Mandatory carried R00 installer libcublas.so→libcublas.so.13 and completeness of every actual CMake-resolved unversioned library. Clean private toolkit with no system CUDA, missing/broken/wrong-version links, partial/corrupt downloads, checksum mismatch, wrong repo origin, update with dirty tree, path with spaces, repeat installer, failure midway and rollback. Windows W01 path rules incl reserved devices, trailing dot/space, case collisions. Mock/dry-run no model startup; fail closed without silently overwriting checkout.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Fresh install builds this repo, not Ada/Blackwell upstream; explicit mismatched checkout behavior.
- **PRE-LIVE test IDs:** [T09-V00](../tests/04-deployment.md#t09-v00), [T09-V01](../tests/04-deployment.md#t09-v01). 
- **FINAL-LIVE test IDs:** [T09-V02](../tests/04-deployment.md#t09-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### T10

**Align selected CUDA device and architecture (F07)** · P1 · Required · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00), [T09](04-deployment.md#t09).
- **Code/area:** scripts/install.sh; CMakeLists.txt; CMakePresets.json; src/engine/engine.cpp; scripts/qwengine.
- **Implementation:** Select explicit visible CUDA device/UUID (respect CUDA_VISIBLE_DEVICES remapping); pass selected architecture and device consistently through build and launch. Runtime checks compiled target vs selected capability before large allocation. Keep single-architecture CMake, no naive 89;120a list.
- **Required edge cases and failure behavior:** Mixed Ada/Blackwell plus 4090/3080, reversed enumeration and CUDA_VISIBLE_DEVICES reorder/mask/UUID (physical vs visible ordinal), empty/invalid index, multiple matching devices, driver/toolkit unsupported, selected device changes between build/serve. Compile SM89 vs SM120a separately, reject mismatch before loader and verify actual runtime UUID, not nvidia-smi ordinal assumption. Native Windows and WSL inventory differ.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Both inventory orders and explicit overrides work; fail early on mismatch.
- **PRE-LIVE test IDs:** [T10-V00](../tests/04-deployment.md#t10-v00), [T10-V01](../tests/04-deployment.md#t10-v01). 
- **FINAL-LIVE test IDs:** [T10-V02](../tests/04-deployment.md#t10-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### DEP01

**Portable host CPU ISA and topology contract** · P2 · Optional · NOT STARTED

- **Dependencies:** [T08](03-memory.md#t08), [QA01](01-foundation.md#qa01).
- **Code/area:** CMakeLists.txt; src/kernels/moe/moe_cpu_avx512.cpp; src/model/expert_offload.cu.
- **Implementation:** Isolate scalar/AVX512 BF16 compilation with runtime CPUID/OS support or offer a non-native build profile; handle cpuset/affinity topology; select Cache when unsupported. AVX2 performance backend is separate DEP02.
- **Required edge cases and failure behavior:** CPUID plus OS-enabled state (not hardware bit alone), missing AVX512 BF16, AVX2-only/scalar, heterogeneous/restricted cpuset, one allowed CPU, affinity failure and multiple processor groups on Windows. Unsupported ISA must never execute (including initialization); safe Auto fallback, finite parity and bounded thread count.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** No illegal instruction on supported weaker CPU and correct capability reporting.
- **PRE-LIVE test IDs:** [DEP01-V01](../tests/04-deployment.md#dep01-v01), [DEP01-V02](../tests/04-deployment.md#dep01-v02). 
- **FINAL-LIVE test IDs:** None; no model-backed test in this story.
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### DEP02

**Optional AVX2 CPU MoE backend** · P3 · Experiment · NOT STARTED

- **Dependencies:** [DEP01](04-deployment.md#dep01), [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/kernels/moe/moe_cpu_avx512.cpp; CPU dispatch; tests/test_hybrid_moe.cu.
- **Implementation:** Use model-free CPU expert microbenchmarks or pre-existing evidence to justify a candidate before freeze. Preserve scalar and AVX512 reference; isolate ISA compilation/runtime guard.
- **Required edge cases and failure behavior:** Use independent scalar reference for E2M1 all codes/scales, zero/saturation, T1–8, repeated/distinct routes, tails, unaligned inputs and missing AVX2/OS support. Reject unsafe dispatch; no unsupported instructions or accumulation mismatch. Compare same offload budget only in final live phase; no global promotion.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Promote only with C-PERF on hybrid/offload workload and C-NUM.
- **PRE-LIVE test IDs:** [DEP02-V01](../tests/04-deployment.md#dep02-v01). 
- **FINAL-LIVE test IDs:** [DEP02-V02](../tests/04-deployment.md#dep02-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### DEP03

**Qualify WSL separately (not native Windows)** · P3 · Optional · NOT STARTED

- **Dependencies:** [T08](03-memory.md#t08), [T10](04-deployment.md#t10), [QA01](01-foundation.md#qa01), [QA02](01-foundation.md#qa02).
- **Code/area:** Linux installer; host memory; PLE; GPU/driver detection.
- **Implementation:** Document WSL CUDA driver/host pinned limits, filesystem location and capability restrictions. Test under actual WSL with selected 4090; no native Windows claim.
- **Required edge cases and failure behavior:** WSL driver/host toolkit mismatch, GPU remap, missing CUDA/NVML interfaces, RAM/pin cap and Windows-mounted vs Linux filesystem paths, short reads and cold/warm cache. Report WSL capability accurately, fail early on unsupported configuration and never infer native Windows qualification. Actual model tests after QA04.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Only advertise WSL after explicit qualification; unsupported combos rejected.
- **PRE-LIVE test IDs:** [DEP03-V01](../tests/04-deployment.md#dep03-v01). 
- **FINAL-LIVE test IDs:** [DEP03-V02](../tests/04-deployment.md#dep03-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

