# Epic 04 — Linux deployment, GPU selection and CPU portability

[Roadmap](../README.md) | [Execution and dependencies](../execution.md) | [Validation rules](../validation.md) | [Domain test specifications](../tests/04-deployment.md)

**Active baseline:** merged fork `0b9b3d4322f37c30a1ed979563d4670958eb2c56` (upstream `683d4fbe6715b3053f495cac34aac71e48eeb11a`). [Rebaseline decisions](../../reviews/UPSTREAM-4090-rebaseline.md) and [integration handoff](../../reviews/UPSTREAM-4090-next-handoff.md). Source presence is not build or runtime qualification. Historical T00 and review evidence are immutable, not current candidate evidence. QA01-MERGE must pass before further implementation turns; all real model loading/inference remains FINAL-LIVE after QA04. Do not reimplement inherited features; repair only demonstrated residual defects.

**Rebaseline:** Upstream supplies architecture detection, SM86/89 presets and 24g profiles, and the merge corrects fork bootstrap and cuBLAS symlink. Verify these paths rather than rebuilding them. Residual UUID/mask/device consistency, admission and platform contracts remain.

**Goal:** Install the intended fork, select consistent build/runtime device, preserve portable deployment behavior.

**Suggested owner role:** Build / platform (unassigned). Live story status is authoritative in [backlog](../backlog.md); inherited source is not automatically BUILD VERIFIED. **Implementation dependencies are BUILD VERIFIED gates, not live qualification decisions.** All model loading, actual inference, full-model benchmarks and model-backed tests are FINAL-LIVE only, after [QA04](01-foundation.md#qa04). PRE-LIVE work uses source review, host/build checks and synthetic/model-free GPU kernels. Any profiling used to choose candidate implementations before freeze must be synthetic or pre-existing evidence. See [execution rules](../execution.md) and [live qualification](../live-qualification.md).

**Epic acceptance:** first complete all in-scope implementation and PRE-LIVE tests; mark BUILD VERIFIED, not DONE/ACCEPTED. Only after QA04 opens FINAL-LIVE may the associated model-backed tests determine DONE/ACCEPTED/REJECTED. No new substantive implementation may occur inside the live window; failure requiring code changes closes the window and returns to build verification. Synthetic GPU results do not establish model qualification.


**Mandatory edge-case implementation contract:** The task-specific edge cases below are acceptance requirements, not suggestions. Implement them against the actual production interfaces (or a real shared contract with injected dependencies), add independently named assertions and negative cases to the linked test IDs or explicit child tests, and record expected vs actual results. For PRE-LIVE use synthetic/mock inputs; do not load actual models. Model-backed cases remain FINAL-LIVE after QA04. Check [review carry-forward register](../../reviews/carry-forward.md) and [review workflow](../../reviews/README.md); unresolved applicable findings block BUILD VERIFIED. No test may pass on missing assertions, intermittent failure, or a different artifact. Do not weaken thresholds or label a correctness failure environmental without causal evidence.

### T09

**Verify fork bootstrap, private toolkit and pinned downloads (F07)** · P1 · Required · REBASELINED — NOT VERIFIED

- **Dependencies:** [T00](01-foundation.md#t00).
- **Code/area:** README.md; get.sh; setup.sh; scripts/install.sh; runtime-manifest.json.
- **Implementation:** Verify existing merged fork URL/branch bootstrap, exact accepted origin formats, existing wrong repo/branch rejection, actual-origin update and private toolkit cuBLAS symlinks (already implemented). Retain upstream pinned target and DFlash2 download metadata/opt-out; test dummy manifest/checksum/delta updates and safe no-download/no-start path. Correct only demonstrated residual failures; avoid rewriting installers or changing checkpoint revision. Label upstream README metrics as external; no fork speed claim.
- **Requirements recorded from the T00 independent review (T00-R01; recorded, not implemented in T00-R01):** the private-toolkit bootstrap is incomplete — `scripts/install.sh`'s `ensure_link` list (L480-482) omits `libcublas.so -> libcublas.so.13`, and the pinned nvidia-cublas wheel ships only the versioned `libcublas.so.13`, so `find_library(NAMES cublas)` fails on a clean host with no system CUDA and `CUDA::cublas` (linked by `qwengine-ablate`, `apps/CMakeLists.txt` L31) is unfindable; observed as a hard configure failure and worked around by an extra symlink (deviation D4) in `evidence/T00/linux-x86_64-wsl2/e9089fd/20261209T201344Z/` and the T00-R01 reconstruction. Fix the installer's symlink list and add a toolkit completeness check covering every unversioned library CMake actually resolves.
- **Requirements recorded from the T00-R01 independent-review follow-ups (recorded, not implemented in QA01):** R01-03 — Windows-safe path handling (reserved device names, trailing-dot/space normalization, case-insensitive collisions) applies to installer/manifest path validation on Windows; full scope recorded under [W01](08-windows.md#w01), cross-referenced here per review disposition.
- **Required edge cases and failure behavior:** Fresh/mock clone to intended branch, HTTPS/SSH origins and similar-name impostor, wrong branch/detached/dirty checkout, paths with spaces, repeated update, corrupt/partial/missing files and checksum mismatch; clean private toolkit without system CUDA, unversioned libcublas.so -> libcublas.so.13 already present, verify actual CMake-resolved library completeness and broken/wrong links. DFlash auto-download vs none/off/custom path (no real download), pin revision and two file metadata, config/env precedence, preserve existing data on failure. Windows path edge cases in W01; no model startup.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Existing source fixes verified under mocked/offline install/update and actual clean build; final smoke on supported device only after QA04. No incorrect origin/branch, unpinned data or missing library.
- **PRE-LIVE test IDs:** [T09-V00](../tests/04-deployment.md#t09-v00), [T09-V01](../tests/04-deployment.md#t09-v01). 
- **FINAL-LIVE test IDs:** [T09-V02](../tests/04-deployment.md#t09-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### T10

**Complete selected-device identity and architecture consistency (F07)** · P1 · Required · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00), [T09](04-deployment.md#t09).
- **Code/area:** scripts/install.sh; CMakeLists.txt; CMakePresets.json; src/engine/engine.cpp; scripts/qwengine.
- **Implementation:** Build on inherited arch validation/presets, device capability helper and installer detection. Complete UUID/visible ordinal/physical GPU mapping (including CUDA_VISIBLE_DEVICES UUID/list/remap, PCI bus order), propagate selection through build/profile/launcher/runtime, check compiled compatible target set vs actual selected capability before loader. Use explicit SM89 single-target control; upstream supports architecture lists, so do not ban or reinvent fatbins; any retained multiarch build must pass compile/actual selected-device dispatch checks, otherwise unqualified. Reject incompatible saved arch/tier or ambiguous selection early.
- **Required edge cases and failure behavior:** 4090/3080 and Ada/Blackwell mixed order, numeric index vs UUID/list/reorder/mask and invalid/empty/no-visible device; saved profile/update, explicit arch/tier mismatch, driver/toolkit unavailable, device switch. Existing detector only special-cases a single numeric mask; test actual selected UUID/visible ordinal vs compiled supported arch. Build SM89 and retained targets separately; selected fatbin list if in scope (not required for 4090). No unsupported PDL/cluster/FP8 path or loader access on mismatch. WSL/native inventory distinct.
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

