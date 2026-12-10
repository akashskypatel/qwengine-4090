# Epic 04 — Linux deployment, GPU selection and CPU portability

[Roadmap](../README.md) | [Tests](../tests/04-deployment.md) | [Execution](../execution.md)

**Scope:** [Functional-only test policy](../../reviews/FUNCTIONAL-TEST-SCOPE.md) supersedes all previous procedural handoffs. Baseline merged 0b9b3d4; preserve inherited architecture support and existing substantive fixes. All model loading/inference deferred until QA04; no separate procedural qualification or trust-chain implementation. See [current implementation handoff](../../reviews/FUNCTIONAL-TEST-next-handoff.md).

**Goal:** Install the intended fork, select consistent build/runtime device, preserve portable deployment behavior.

Build normally and execute the applicable functional PRE-LIVE checks. FINAL-LIVE tests are deferred, not implementation prerequisites. A required functional failure blocks the affected change; optional candidates can be rejected. Reuse actual assertions/results, not repeated paperwork. No procedural test requirements.

### T09

**Verify fork bootstrap, private toolkit and pinned downloads (F07)** · P1 · Required · REBASELINED — NOT VERIFIED

- **Dependencies:** None.
- **Code/area:** README.md; get.sh; setup.sh; scripts/install.sh; runtime-manifest.json.
- **Implementation:** Verify existing merged fork URL/branch bootstrap, exact accepted origin formats, existing wrong repo/branch rejection, actual-origin update and private toolkit cuBLAS symlinks (already implemented). Retain upstream pinned target and DFlash2 download metadata/opt-out; test dummy manifest/checksum/delta updates and safe no-download/no-start path. Correct actual installation/dependency failures only; avoid duplicate installer implementation or checkpoint changes.
- **Functional edge cases:** Fresh/mock clone to intended branch, HTTPS/SSH origins and similar-name impostor, wrong branch/detached/dirty checkout, paths with spaces, repeated update, corrupt/partial/missing files and checksum mismatch; clean private toolkit without system CUDA, unversioned libcublas.so -> libcublas.so.13 already present, verify actual CMake-resolved library completeness and broken/wrong links. DFlash auto-download vs none/off/custom path (no real download), pin revision and two file metadata, config/env precedence, preserve existing data on failure. Windows path edge cases in W01; no model startup.
- **Acceptance:** Existing source fixes verified under mocked/offline install/update and actual clean build; final smoke on supported device only after QA04. No incorrect origin/branch, unpinned data or missing library.
- **PRE-LIVE tests:** [T09-V01](../tests/04-deployment.md#t09-v01)
- **FINAL-LIVE tests:** [T09-V02](../tests/04-deployment.md#t09-v02)

### T10

**Complete selected-device identity and architecture consistency (F07)** · P1 · Required · NOT STARTED

- **Dependencies:** [T09](04-deployment.md#t09).
- **Code/area:** scripts/install.sh; CMakeLists.txt; CMakePresets.json; src/engine/engine.cpp; scripts/qwengine.
- **Implementation:** Build on inherited arch validation/presets, device capability helper and installer detection. Complete UUID/visible ordinal/physical GPU mapping (including CUDA_VISIBLE_DEVICES UUID/list/remap, PCI bus order), propagate selection through build/profile/launcher/runtime, check compiled compatible target set vs actual selected capability before loader. Use explicit SM89 single-target control; upstream supports architecture lists, so do not ban or reinvent fatbins; any retained multiarch build must pass compile/actual selected-device dispatch checks, otherwise unqualified. Reject incompatible saved arch/tier or ambiguous selection early.
- **Functional edge cases:** 4090/3080 and Ada/Blackwell mixed order, numeric index vs UUID/list/reorder/mask and invalid/empty/no-visible device; saved profile/update, explicit arch/tier mismatch, driver/toolkit unavailable, device switch. Existing detector only special-cases a single numeric mask; test actual selected UUID/visible ordinal vs compiled supported arch. Build SM89 and retained targets separately; selected fatbin list if in scope (not required for 4090). No unsupported PDL/cluster/FP8 path or loader access on mismatch. WSL/native inventory distinct.
- **Acceptance:** Both inventory orders and explicit overrides work; fail early on mismatch.
- **PRE-LIVE tests:** [T10-V01](../tests/04-deployment.md#t10-v01)
- **FINAL-LIVE tests:** [T10-V02](../tests/04-deployment.md#t10-v02)

### DEP01

**Portable host CPU ISA and topology contract** · P2 · Optional · NOT STARTED

- **Dependencies:** [T08](03-memory.md#t08), [QA01](01-foundation.md#qa01).
- **Code/area:** CMakeLists.txt; src/kernels/moe/moe_cpu_avx512.cpp; src/model/expert_offload.cu.
- **Implementation:** Isolate scalar/AVX512 BF16 compilation with runtime CPUID/OS support or offer a non-native build profile; handle cpuset/affinity topology; select Cache when unsupported. AVX2 performance backend is separate DEP02.
- **Functional edge cases:** CPUID plus OS-enabled state (not hardware bit alone), missing AVX512 BF16, AVX2-only/scalar, heterogeneous/restricted cpuset, one allowed CPU, affinity failure and multiple processor groups on Windows. Unsupported ISA must never execute (including initialization); safe Auto fallback, finite parity and bounded thread count.
- **Acceptance:** No illegal instruction on supported weaker CPU and correct capability reporting.
- **PRE-LIVE tests:** [DEP01-V01](../tests/04-deployment.md#dep01-v01), [DEP01-V02](../tests/04-deployment.md#dep01-v02)
- **FINAL-LIVE tests:** None.

### DEP02

**Optional AVX2 CPU MoE backend** · P3 · Experiment · NOT STARTED

- **Dependencies:** [DEP01](04-deployment.md#dep01), [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/kernels/moe/moe_cpu_avx512.cpp; CPU dispatch; tests/test_hybrid_moe.cu.
- **Implementation:** Use model-free CPU expert microbenchmarks or pre-existing evidence to justify a candidate before freeze. Preserve scalar and AVX512 reference; isolate ISA compilation/runtime guard.
- **Functional edge cases:** Use independent scalar reference for E2M1 all codes/scales, zero/saturation, T1–8, repeated/distinct routes, tails, unaligned inputs and missing AVX2/OS support. Reject unsafe dispatch; no unsupported instructions or accumulation mismatch. Compare same offload budget only in final live phase; no global promotion.
- **Acceptance:** Promote only with C-PERF on hybrid/offload workload and C-NUM.
- **PRE-LIVE tests:** [DEP02-V01](../tests/04-deployment.md#dep02-v01)
- **FINAL-LIVE tests:** [DEP02-V02](../tests/04-deployment.md#dep02-v02)

### DEP03

**Qualify WSL separately (not native Windows)** · P3 · Optional · NOT STARTED

- **Dependencies:** [T08](03-memory.md#t08), [T10](04-deployment.md#t10), [QA01](01-foundation.md#qa01), [QA02](01-foundation.md#qa02).
- **Code/area:** Linux installer; host memory; PLE; GPU/driver detection.
- **Implementation:** Document WSL CUDA driver/host pinned limits, filesystem location and capability restrictions. Test under actual WSL with selected 4090; no native Windows claim.
- **Functional edge cases:** WSL driver/host toolkit mismatch, GPU remap, missing CUDA/NVML interfaces, RAM/pin cap and Windows-mounted vs Linux filesystem paths, short reads and cold/warm cache. Report WSL capability accurately, fail early on unsupported configuration and never infer native Windows qualification. Actual model tests after QA04.
- **Acceptance:** Only advertise WSL after explicit qualification; unsupported combos rejected.
- **PRE-LIVE tests:** [DEP03-V01](../tests/04-deployment.md#dep03-v01)
- **FINAL-LIVE tests:** [DEP03-V02](../tests/04-deployment.md#dep03-v02)
