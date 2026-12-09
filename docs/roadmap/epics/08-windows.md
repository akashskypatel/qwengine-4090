# Epic 08 — Native Windows 4090 deployment

[Roadmap](../README.md) | [Execution and dependencies](../execution.md) | [Validation rules](../validation.md) | [Domain test specifications](../tests/08-windows.md)

**Goal:** Native Windows is an intended user deployment target, independently gated from Linux tuning. WSL does not satisfy it.

**Suggested owner role:** Windows / build / runtime (unassigned). All stories initially NOT STARTED; dependencies are completion/decision gates, not calendar commitments. For optional experiments a rejected candidate may satisfy a decision dependency only with the baseline retained and evidence recorded. See execution.md for status rules.

**Epic acceptance:** required stories pass their applicable tests and shared gates; optional/experimental stories have an explicit evidence-backed disposition or remain deferred; never infer hardware qualification from host tests.

### W01

**Portable checkpoint and PLE file I/O** · P0 · Windows required · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00).
- **Code/area:** src/core/safetensors.cpp; src/io/ple_store.cpp; platform file abstraction.
- **Implementation:** Replace POSIX open/pread/posix_fadvise and PLE mmap usage with isolated Win32 file/mapping APIs and portable offset-safe reads. Preserve Linux backend, lifetime and 64-bit offsets; Unicode/long paths and error cleanup.
- **Acceptance:** Exact bytes from same checkpoint/PLE, no POSIX dependency in Windows backend.
- **Test IDs:** [W01-V01](../tests/08-windows.md#w01-v01), [W01-V02](../tests/08-windows.md#w01-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### W02

**Win32 host allocation and CUDA registration** · P0 · Windows required · NOT STARTED

- **Dependencies:** [T08](03-memory.md#t08).
- **Code/area:** src/core/host_memory.cpp; src/model/weights.cpp; src/model/expert_offload.cu.
- **Implementation:** Implement RAII VirtualAlloc/VirtualFree or suitable mapping, alignment, CUDA registration/unregistration; optional large pages with ordinary fallback (no privilege required). Integrate host ledger and failure policy; WDDM display budget configurable.
- **Acceptance:** Native host memory works without Linux hugepage assumptions, correct mapped pointer lifetimes.
- **Test IDs:** [W02-V01](../tests/08-windows.md#w02-v01), [W02-V02](../tests/08-windows.md#w02-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### W03

**Portable CPU dispatch, intrinsics and affinity** · P0 · Windows required · NOT STARTED

- **Dependencies:** [T08](03-memory.md#t08).
- **Code/area:** src/kernels/moe/moe_cpu_avx512.cpp; CMakeLists.txt; platform topology.
- **Implementation:** Guard Linux pthread/sysfs/sched and compiler-specific intrinsics; implement Windows topology/affinity processor groups, runtime ISA selection or safe non-native baseline. Share DEP01 design if implemented, but Windows must not depend on experimental AVX2.
- **Acceptance:** Native binary safe on CPU with/without AVX512 BF16.
- **Test IDs:** [W03-V01](../tests/08-windows.md#w03-v01), [W03-V02](../tests/08-windows.md#w03-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### W04

**Portable subprocess, server and filesystem paths** · P0 · Windows required · NOT STARTED

- **Dependencies:** [W01](08-windows.md#w01).
- **Code/area:** src/serve/media_loader.cpp; src/serve/; scripts/; platform abstractions.
- **Implementation:** Inventory POSIX subprocess/exit status/temp files/signals/sockets/env/path APIs. Replace Windows-required paths with safe argument-vector process launch, timeout/cleanup, Winsock where needed, portable path discovery; media optional remains explicit.
- **Acceptance:** CLI/server builds and runs without shell/POSIX-only behavior; no silent media omission.
- **Test IDs:** [W04-V01](../tests/08-windows.md#w04-v01), [W04-V02](../tests/08-windows.md#w04-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### W05

**Native Windows build, dependency and installer** · P0 · Windows required · NOT STARTED

- **Dependencies:** [W01](08-windows.md#w01), [W02](08-windows.md#w02), [W03](08-windows.md#w03), [W04](08-windows.md#w04), [T09](04-deployment.md#t09), [T10](04-deployment.md#t10), [T03](02-correctness.md#t03).
- **Code/area:** CMakeLists.txt; CMakePresets.json; cmake/; scripts/; runtime-manifest.json.
- **Implementation:** Add native CMake/Ninja+supported MSVC CUDA toolchain configuration, per-language flags, dependency discovery, PowerShell install/start/stop/update; use explicit SM89 selected device; verify manifest checksums and fork origin. No Linux/WSL assumption. Keep Linux build unchanged.
- **Acceptance:** Reproducible clean native build and package, correct selected GPU.
- **Test IDs:** [W05-V01](../tests/08-windows.md#w05-v01), [W05-V02](../tests/08-windows.md#w05-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### W06

**Qualify native Windows release profile** · P0 · Windows required · NOT STARTED

- **Dependencies:** [W05](08-windows.md#w05), [QA01](01-foundation.md#qa01), [QA02](01-foundation.md#qa02), [T01](02-correctness.md#t01), [T02](02-correctness.md#t02), [T06](03-memory.md#t06), [T07](03-memory.md#t07), [T08](03-memory.md#t08).
- **Code/area:** tests/; apps/bench/; docs; Windows launcher.
- **Implementation:** Run corrected profile matrix natively on 4090 with WDDM display-attached pressure and host budgets; choose validated reserve, test cold/warm PLE and repeated agent requests; separate Windows report. Do not wait for Linux-only performance tuning to port host APIs.
- **Acceptance:** Native Windows release gated by actual hardware and model, not cross-compile success. Performance experiments can use qualified Windows baseline via QA03.
- **Test IDs:** [W06-V01](../tests/08-windows.md#w06-v01), [W06-V02](../tests/08-windows.md#w06-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

