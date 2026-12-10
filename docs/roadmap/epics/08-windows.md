# Epic 08 — Native Windows 4090 deployment

[Roadmap](../README.md) | [Tests](../tests/08-windows.md) | [Execution](../execution.md)

**Scope:** [Functional-only test policy](../../reviews/FUNCTIONAL-TEST-SCOPE.md) supersedes all previous procedural handoffs. Baseline merged 0b9b3d4; preserve inherited architecture support and existing substantive fixes. All model loading/inference deferred until QA04; no separate procedural qualification or trust-chain implementation. See [current implementation handoff](../../reviews/FUNCTIONAL-TEST-next-handoff.md).

**Goal:** Native Windows is an intended user deployment target, independently gated from Linux tuning. WSL does not satisfy it.

Build normally and execute the applicable functional PRE-LIVE checks. FINAL-LIVE tests are deferred, not implementation prerequisites. A required functional failure blocks the affected change; optional candidates can be rejected. Reuse actual assertions/results, not repeated paperwork. No procedural test requirements.

### W01

**Portable checkpoint and PLE file I/O** · P0 · Windows required · NOT STARTED

- **Dependencies:** None.
- **Code/area:** src/core/safetensors.cpp; src/io/ple_store.cpp; platform file abstraction.
- **Implementation:** Replace POSIX open/pread/posix_fadvise and PLE mmap usage with isolated Win32 file/mapping APIs and portable offset-safe reads. Preserve Linux backend, lifetime and 64-bit offsets; Unicode/long paths and error cleanup.
- **Functional edge cases:** Reject absolute/traversal paths, device names CON/PRN/AUX/NUL/COM1–9/LPT1–9 including extensions, trailing dots/spaces, case-insensitive collisions and alternate streams/drive-relative paths; Unicode and long paths handled safely. >4GiB offsets, overflow, short/partial/EOF/concurrent reads, truncated/malformed headers, permission denied/mapping failure, cleanup once; Linux byte parity. Apply these path checks in actual installer/loader and coordinate T09; not a T00 manifest-checker selftest. For actual Windows file/fixture reads, reject invalid/nonregular/oversized/truncated files, use safe bounded handle reads and correct cleanup. No cryptographic consumed-byte/provenance test requirement.
- **Acceptance:** Exact bytes from same checkpoint/PLE, no POSIX dependency in Windows backend.
- **PRE-LIVE tests:** [W01-V01](../tests/08-windows.md#w01-v01)
- **FINAL-LIVE tests:** [W01-V02](../tests/08-windows.md#w01-v02)

### W02

**Win32 host allocation and CUDA registration** · P0 · Windows required · NOT STARTED

- **Dependencies:** [T08](03-memory.md#t08).
- **Code/area:** src/core/host_memory.cpp; src/model/weights.cpp; src/model/expert_offload.cu.
- **Implementation:** Implement RAII VirtualAlloc/VirtualFree or suitable mapping, alignment, CUDA registration/unregistration; optional large pages with ordinary fallback (no privilege required). Integrate host ledger and failure policy; WDDM display budget configurable.
- **Functional edge cases:** Zero/unaligned/overflow allocations, large-page privilege absent, ordinary fallback, VirtualAlloc/registration/mapping partial failures, null device pointer, move/destructor/reload, double-free/registration ordering and WDDM budget under contention. Actual memory kinds and exact bytes; safe rejection/fallback; synthetic buffers before QA04.
- **Acceptance:** Native host memory works without Linux hugepage assumptions, correct mapped pointer lifetimes.
- **PRE-LIVE tests:** [W02-V01](../tests/08-windows.md#w02-v01)
- **FINAL-LIVE tests:** [W02-V02](../tests/08-windows.md#w02-v02)

### W03

**Portable CPU dispatch, intrinsics and affinity** · P0 · Windows required · NOT STARTED

- **Dependencies:** [T08](03-memory.md#t08).
- **Code/area:** src/kernels/moe/moe_cpu_avx512.cpp; CMakeLists.txt; platform topology.
- **Implementation:** Guard Linux pthread/sysfs/sched and compiler-specific intrinsics; implement Windows topology/affinity processor groups, runtime ISA selection or safe non-native baseline. Share DEP01 design if implemented, but Windows must not depend on experimental AVX2.
- **Functional edge cases:** MSVC/CUDA supported compiler matrix, CPUID plus XGETBV/OS state, no AVX512/AVX2, multiple Windows processor groups, one CPU/affinity denied, non-native build and unsupported intrinsics. Guard all compilation/initialization paths; scalar reference, Cache fallback and no illegal instruction.
- **Acceptance:** Native binary safe on CPU with/without AVX512 BF16.
- **PRE-LIVE tests:** [W03-V01](../tests/08-windows.md#w03-v01), [W03-V02](../tests/08-windows.md#w03-v02)
- **FINAL-LIVE tests:** None.

### W04

**Portable subprocess, server and filesystem paths** · P0 · Windows required · NOT STARTED

- **Dependencies:** [W01](08-windows.md#w01).
- **Code/area:** src/serve/media_loader.cpp; src/serve/; scripts/; platform abstractions.
- **Implementation:** Inventory POSIX subprocess/exit status/temp files/signals/sockets/env/path APIs. Replace Windows-required paths with safe argument-vector process launch, timeout/cleanup, Winsock where needed, portable path discovery; media optional remains explicit.
- **Functional edge cases:** Paths/args with spaces, Unicode, quotes, shell metacharacters and empty arguments; missing helper, nonzero child, timeout/cancel, process-tree cleanup, port conflict, socket close/stop/restart, temp cleanup and malformed env. Literal argv, explicit errors, no orphan handles, model-free mock server only before freeze.
- **Acceptance:** CLI/server builds and runs without shell/POSIX-only behavior; no silent media omission.
- **PRE-LIVE tests:** [W04-V01](../tests/08-windows.md#w04-v01)
- **FINAL-LIVE tests:** [W04-V02](../tests/08-windows.md#w04-v02)

### W05

**Native Windows build, dependency and installer** · P0 · Windows required · NOT STARTED

- **Dependencies:** [W01](08-windows.md#w01), [W02](08-windows.md#w02), [W03](08-windows.md#w03), [W04](08-windows.md#w04), [T09](04-deployment.md#t09), [T10](04-deployment.md#t10), [T03](02-correctness.md#t03).
- **Code/area:** CMakeLists.txt; CMakePresets.json; cmake/; scripts/; runtime-manifest.json.
- **Implementation:** Reuse merged SM89 preset and compiler-gated host optimization option; implement remaining native CMake/Ninja+supported MSVC CUDA toolchain, per-language flags and dependency discovery, PowerShell install/start/stop/update. Explicit SM89 selected device, pinned target/drafter manifest and correct fork branch. No Linux shell/WSL or private Linux wheel assumptions. Maintain merged Linux regression.
- **Functional edge cases:** Clean native Windows no bash/WSL/system CUDA assumption; supported toolkit/compiler versions, missing/wrong DLLs and libraries, CUDA remap and wrong arch, checksums/corrupt archive, spaces/Unicode install path, dirty checkout/update, partial install rollback and repeatability. Actual native PE/SM89 build and Linux regression build. No actual model or health check that loads it until QA04. For actual Windows file/fixture reads, reject invalid/nonregular/oversized/truncated files, use safe bounded handle reads and correct cleanup. No cryptographic consumed-byte/provenance test requirement.
- **Acceptance:** Reproducible clean native build and package, correct selected GPU.
- **PRE-LIVE tests:** [W05-V01](../tests/08-windows.md#w05-v01)
- **FINAL-LIVE tests:** [W05-V02](../tests/08-windows.md#w05-v02)

### W06

**Qualify native Windows release profile** · P0 · Windows required · NOT STARTED

- **Dependencies:** [QA04](01-foundation.md#qa04), [W05](08-windows.md#w05), [QA01](01-foundation.md#qa01), [QA02](01-foundation.md#qa02), [T01](02-correctness.md#t01), [T02](02-correctness.md#t02), [T06](03-memory.md#t06), [T07](03-memory.md#t07), [T08](03-memory.md#t08).
- **Code/area:** tests/; apps/bench/; docs; Windows launcher.
- **Implementation:** FINAL-LIVE ONLY after QA04. Run corrected profile matrix natively on 4090 with WDDM display-attached pressure and host budgets; choose validated reserve, test cold/warm PLE and repeated agent requests; separate Windows report. All substantive native Windows implementation and build verification precede QA04.
- **Functional edge cases:** FINAL-LIVE only: actual native device UUID and WDDM display contention, near reserve, insufficient VRAM early reject, graph capture widths, long prefill/loop cache, pin failures, cold/warm PLE, cancellation/stop/restart and repeated request soak. No conflation with WSL; actual functional failure blocks native claim. For actual Windows file/fixture reads, reject invalid/nonregular/oversized/truncated files, use safe bounded handle reads and correct cleanup. No cryptographic consumed-byte/provenance test requirement.
- **Acceptance:** Native Windows release gated by actual hardware and model, not cross-compile success. Performance experiments can use qualified Windows baseline via QA03.
- **PRE-LIVE tests:** None.
- **FINAL-LIVE tests:** [W06-V01](../tests/08-windows.md#w06-v01), [W06-V02](../tests/08-windows.md#w06-v02)
