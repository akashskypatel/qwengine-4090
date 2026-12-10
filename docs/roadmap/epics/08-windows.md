# Epic 08 — Native Windows 4090 deployment

[Roadmap](../README.md) | [Execution and dependencies](../execution.md) | [Validation rules](../validation.md) | [Domain test specifications](../tests/08-windows.md)

**Active baseline:** merged fork `0b9b3d4322f37c30a1ed979563d4670958eb2c56` (upstream `683d4fbe6715b3053f495cac34aac71e48eeb11a`). [Rebaseline decisions](../../reviews/UPSTREAM-4090-rebaseline.md) and [integration handoff](../../reviews/UPSTREAM-4090-next-handoff.md). Source presence is not build or runtime qualification. Historical T00 and review evidence are immutable, not current candidate evidence. QA01-MERGE must pass before further implementation turns; all real model loading/inference remains FINAL-LIVE after QA04. Do not reimplement inherited features; repair only demonstrated residual defects.

**Rebaseline:** Upstream supports Linux Ada/Ampere/Blackwell, not native Windows. SM89 presets and compiler-gated -march=native exist, but do not replace the Win32 I/O, registration, ISA, subprocess, toolchain and WDDM work.

**Goal:** Native Windows is an intended user deployment target, independently gated from Linux tuning. WSL does not satisfy it.

**Suggested owner role:** Windows / build / runtime (unassigned). Live story status is authoritative in [backlog](../backlog.md); inherited source is not automatically BUILD VERIFIED. **Implementation dependencies are BUILD VERIFIED gates, not live qualification decisions.** All model loading, actual inference, full-model benchmarks and model-backed tests are FINAL-LIVE only, after [QA04](01-foundation.md#qa04). PRE-LIVE work uses source review, host/build checks and synthetic/model-free GPU kernels. Any profiling used to choose candidate implementations before freeze must be synthetic or pre-existing evidence. See [execution rules](../execution.md) and [live qualification](../live-qualification.md).

**Epic acceptance:** first complete all in-scope implementation and PRE-LIVE tests; mark BUILD VERIFIED, not DONE/ACCEPTED. Only after QA04 opens FINAL-LIVE may the associated model-backed tests determine DONE/ACCEPTED/REJECTED. No new substantive implementation may occur inside the live window; failure requiring code changes closes the window and returns to build verification. Synthetic GPU results do not establish model qualification.


**Mandatory edge-case implementation contract:** The task-specific edge cases below are acceptance requirements, not suggestions. Implement them against the actual production interfaces (or a real shared contract with injected dependencies), add independently named assertions and negative cases to the linked test IDs or explicit child tests, and record expected vs actual results. For PRE-LIVE use synthetic/mock inputs; do not load actual models. Model-backed cases remain FINAL-LIVE after QA04. Check [review carry-forward register](../../reviews/carry-forward.md) and [review workflow](../../reviews/README.md); unresolved applicable findings block BUILD VERIFIED. No test may pass on missing assertions, intermittent failure, or a different artifact. Do not weaken thresholds or label a correctness failure environmental without causal evidence.

### W01

**Portable checkpoint and PLE file I/O** · P0 · Windows required · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00).
- **Code/area:** src/core/safetensors.cpp; src/io/ple_store.cpp; platform file abstraction.
- **Implementation:** Replace POSIX open/pread/posix_fadvise and PLE mmap usage with isolated Win32 file/mapping APIs and portable offset-safe reads. Preserve Linux backend, lifetime and 64-bit offsets; Unicode/long paths and error cleanup.
- **Requirements recorded from the T00-R01 independent-review follow-ups (recorded, not implemented in QA01):** R01-03 — Windows-safe path handling. Path validation for checkpoints/PLE/manifest entries must be Windows-safe: reject or normalize reserved device names (CON, PRN, AUX, NUL, COM1–COM9, LPT1–LPT9), normalize trailing dot/space (Win32 strips `foo.`/`foo ` to `foo`, so `foo.` and `foo` must not coexist as distinct entries), and treat case-insensitive collisions (`A.bin` vs `a.bin` is the same file on Windows) as duplicates rather than distinct keys. Current gap scope: `tests/t00_manifest_check.py` `is_safe_relative_path` (model.files keys) and the installer/file-loading path handling; recorded here per review disposition, NOT fixed in QA01. Cross-reference: [T09](04-deployment.md#t09) (installer/manifest path validation).
- **Required edge cases and failure behavior:** Reject absolute/traversal paths, device names CON/PRN/AUX/NUL/COM1–9/LPT1–9 including extensions, trailing dots/spaces, case-insensitive collisions and alternate streams/drive-relative paths; Unicode and long paths handled safely. >4GiB offsets, overflow, short/partial/EOF/concurrent reads, truncated/malformed headers, permission denied/mapping failure, cleanup once; Linux byte parity. R01-03 remains mandatory and coordinate T09. B1 review carry-forward: Windows dev stat/open fixture fallback is not native qualification; native same-handle regular-file/type/size/read and exact approved digest on consumed bytes, controlled replacement/same-size overwrite and invalid path tests required before W06 native qualification (W01/W05 model-free); W06 actual model remains FINAL-LIVE.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Exact bytes from same checkpoint/PLE, no POSIX dependency in Windows backend.
- **PRE-LIVE test IDs:** [W01-V01](../tests/08-windows.md#w01-v01). 
- **FINAL-LIVE test IDs:** [W01-V02](../tests/08-windows.md#w01-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### W02

**Win32 host allocation and CUDA registration** · P0 · Windows required · NOT STARTED

- **Dependencies:** [T08](03-memory.md#t08).
- **Code/area:** src/core/host_memory.cpp; src/model/weights.cpp; src/model/expert_offload.cu.
- **Implementation:** Implement RAII VirtualAlloc/VirtualFree or suitable mapping, alignment, CUDA registration/unregistration; optional large pages with ordinary fallback (no privilege required). Integrate host ledger and failure policy; WDDM display budget configurable.
- **Required edge cases and failure behavior:** Zero/unaligned/overflow allocations, large-page privilege absent, ordinary fallback, VirtualAlloc/registration/mapping partial failures, null device pointer, move/destructor/reload, double-free/registration ordering and WDDM budget under contention. Actual memory kinds and exact bytes; safe rejection/fallback; synthetic buffers before QA04.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Native host memory works without Linux hugepage assumptions, correct mapped pointer lifetimes.
- **PRE-LIVE test IDs:** [W02-V00](../tests/08-windows.md#w02-v00), [W02-V01](../tests/08-windows.md#w02-v01). 
- **FINAL-LIVE test IDs:** [W02-V02](../tests/08-windows.md#w02-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### W03

**Portable CPU dispatch, intrinsics and affinity** · P0 · Windows required · NOT STARTED

- **Dependencies:** [T08](03-memory.md#t08).
- **Code/area:** src/kernels/moe/moe_cpu_avx512.cpp; CMakeLists.txt; platform topology.
- **Implementation:** Guard Linux pthread/sysfs/sched and compiler-specific intrinsics; implement Windows topology/affinity processor groups, runtime ISA selection or safe non-native baseline. Share DEP01 design if implemented, but Windows must not depend on experimental AVX2.
- **Required edge cases and failure behavior:** MSVC/CUDA supported compiler matrix, CPUID plus XGETBV/OS state, no AVX512/AVX2, multiple Windows processor groups, one CPU/affinity denied, non-native build and unsupported intrinsics. Guard all compilation/initialization paths; scalar reference, Cache fallback and no illegal instruction.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Native binary safe on CPU with/without AVX512 BF16.
- **PRE-LIVE test IDs:** [W03-V01](../tests/08-windows.md#w03-v01), [W03-V02](../tests/08-windows.md#w03-v02). 
- **FINAL-LIVE test IDs:** None; no model-backed test in this story.
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### W04

**Portable subprocess, server and filesystem paths** · P0 · Windows required · NOT STARTED

- **Dependencies:** [W01](08-windows.md#w01).
- **Code/area:** src/serve/media_loader.cpp; src/serve/; scripts/; platform abstractions.
- **Implementation:** Inventory POSIX subprocess/exit status/temp files/signals/sockets/env/path APIs. Replace Windows-required paths with safe argument-vector process launch, timeout/cleanup, Winsock where needed, portable path discovery; media optional remains explicit.
- **Required edge cases and failure behavior:** Paths/args with spaces, Unicode, quotes, shell metacharacters and empty arguments; missing helper, nonzero child, timeout/cancel, process-tree cleanup, port conflict, socket close/stop/restart, temp cleanup and malformed env. Literal argv, explicit errors, no orphan handles, model-free mock server only before freeze.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** CLI/server builds and runs without shell/POSIX-only behavior; no silent media omission.
- **PRE-LIVE test IDs:** [W04-V00](../tests/08-windows.md#w04-v00), [W04-V01](../tests/08-windows.md#w04-v01). 
- **FINAL-LIVE test IDs:** [W04-V02](../tests/08-windows.md#w04-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### W05

**Native Windows build, dependency and installer** · P0 · Windows required · NOT STARTED

- **Dependencies:** [W01](08-windows.md#w01), [W02](08-windows.md#w02), [W03](08-windows.md#w03), [W04](08-windows.md#w04), [T09](04-deployment.md#t09), [T10](04-deployment.md#t10), [T03](02-correctness.md#t03).
- **Code/area:** CMakeLists.txt; CMakePresets.json; cmake/; scripts/; runtime-manifest.json.
- **Implementation:** Reuse merged SM89 preset and compiler-gated host optimization option; implement remaining native CMake/Ninja+supported MSVC CUDA toolchain, per-language flags and dependency discovery, PowerShell install/start/stop/update. Explicit SM89 selected device, pinned target/drafter manifest and correct fork branch. No Linux shell/WSL or private Linux wheel assumptions. Maintain merged Linux regression.
- **Required edge cases and failure behavior:** Clean native Windows no bash/WSL/system CUDA assumption; supported toolkit/compiler versions, missing/wrong DLLs and libraries, CUDA remap and wrong arch, checksums/corrupt archive, spaces/Unicode install path, dirty checkout/update, partial install rollback and repeatability. Inspect PE/SM89 artifacts/hashes and registry; Linux regression build. No actual model or health check that loads it until QA04. B1 review carry-forward: Windows dev stat/open fixture fallback is not native qualification; native same-handle regular-file/type/size/read and exact approved digest on consumed bytes, controlled replacement/same-size overwrite and invalid path tests required before W06 native qualification (W01/W05 model-free); W06 actual model remains FINAL-LIVE.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Reproducible clean native build and package, correct selected GPU.
- **PRE-LIVE test IDs:** [W05-V00](../tests/08-windows.md#w05-v00), [W05-V01](../tests/08-windows.md#w05-v01). 
- **FINAL-LIVE test IDs:** [W05-V02](../tests/08-windows.md#w05-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### W06

**Qualify native Windows release profile** · P0 · Windows required · NOT STARTED

- **Dependencies:** [QA04](01-foundation.md#qa04), [W05](08-windows.md#w05), [QA01](01-foundation.md#qa01), [QA02](01-foundation.md#qa02), [T01](02-correctness.md#t01), [T02](02-correctness.md#t02), [T06](03-memory.md#t06), [T07](03-memory.md#t07), [T08](03-memory.md#t08).
- **Code/area:** tests/; apps/bench/; docs; Windows launcher.
- **Implementation:** FINAL-LIVE ONLY after QA04. Run corrected profile matrix natively on 4090 with WDDM display-attached pressure and host budgets; choose validated reserve, test cold/warm PLE and repeated agent requests; separate Windows report. All substantive native Windows implementation and build verification precede QA04.
- **Required edge cases and failure behavior:** FINAL-LIVE only: exact native executable/device UUID and WDDM display contention, near reserve, insufficient VRAM early reject, graph capture widths, long prefill/loop cache, pin failures, cold/warm PLE, cancellation/stop/restart and repeated request soak. No conflation with WSL; any intermittent failure/required skip blocks native claim. B1 review carry-forward: Windows dev stat/open fixture fallback is not native qualification; native same-handle regular-file/type/size/read and exact approved digest on consumed bytes, controlled replacement/same-size overwrite and invalid path tests required before W06 native qualification (W01/W05 model-free); W06 actual model remains FINAL-LIVE.
- **Final acceptance:** Native Windows release gated by actual hardware and model, not cross-compile success. Performance experiments can use qualified Windows baseline via QA03.
- **PRE-LIVE test IDs:** None (final qualification only). 
- **FINAL-LIVE test IDs:** [W06-V01](../tests/08-windows.md#w06-v01), [W06-V02](../tests/08-windows.md#w06-v02).
- **Fail/stop:** QA04 must PASS before this story runs; applicable live FAIL blocks qualification, missing eligible hardware/fixture is BLOCKED. If a failure needs substantive changes, stop live testing, reopen implementation and build gates, then freeze again.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

