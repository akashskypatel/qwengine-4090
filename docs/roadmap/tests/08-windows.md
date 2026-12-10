# Test specifications — Native Windows 4090 deployment

[Roadmap](../README.md) | [Domain tasks](../epics/08-windows.md) | [Functional acceptance gates](../validation.md) | [Scope decisions](../../reviews/FUNCTIONAL-TEST-SCOPE.md)

Only substantive functional, numerical, memory, platform and performance tests below are required. PRE-LIVE uses model-free host/synthetic GPU inputs. FINAL-LIVE actual model loading/inference remains deferred until QA04. Reuse a single actual result for overlapping assertions; no duplicate run merely for a test ID. Record command/config, observed result and relevant error or metrics once. A failed or missing required functional assertion is not a pass. Optional experiments run only if selected.

## W01 — Portable checkpoint and PLE file I/O

### W01-V01

- **Phase:** PRE-LIVE.
- **Environment:** host/Windows.
- **Procedure / input:** Sparse fixture >4 GiB offsets, unaligned ranges, partial/EOF reads, UTF-16/long paths, concurrent reads, access-denied and truncated files.
- **PASS:** Exact byte/hash parity with Linux reference, explicit errors, all file/mapping handles closed.
- **FAIL:** Wrong bytes/offsets, invalid path behavior, leak or silent short read.

### W01-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU/Windows.
- **Procedure / input:** Load real checkpoint and gather PLE rows cold/warm; compare pinned Linux golden or direct reference.
- **PASS:** Exact selected PLE rows and C-NUM logits, no host I/O errors; cold/warm measurements recorded.
- **FAIL:** Incorrect weights/rows or no actual Windows execution.

## W02 — Win32 host allocation and CUDA registration

### W02-V01

- **Phase:** PRE-LIVE.
- **Environment:** Native Windows CUDA with synthetic buffers, fault injection.
- **Procedure / input:** Actual native allocate/map/register/unregister/free with zero/unaligned/overflow, partial failure/null mapping, large-page privilege absent/ordinary fallback, move/destruction/reload, WDDM budget and cleanup; compare synthetic mapped bytes and exact counters.
- **PASS:** Correct mapped bytes, bounded accounting and safe fallback, normal user without large-page privilege, cleanup exactly once.
- **FAIL:** Wrong mapping, illegal allocation, null UVA, leak/double free or unsupported privilege requirement.

### W02-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU/Windows.
- **Procedure / input:** Exercise embedding/PLE/expert/vision host mappings and long prefill under injected or actual pin pressure.
- **PASS:** C-NUM/C-MEM, no null UVA, fallback/rejection before scheduling, correct cleanup across reload.
- **FAIL:** Registration-induced late failure, CUDA fault, leak or unqualified fallback.

## W03 — Portable CPU dispatch, intrinsics and affinity

### W03-V01

- **Phase:** PRE-LIVE.
- **Environment:** host/Windows.
- **Procedure / input:** MSVC/selected supported host compiler build, CPU capability mocks, multiple processor groups and restricted affinity; scalar reference tests.
- **PASS:** No illegal instructions, valid thread affinity, Auto selects correct mode, C-NUM scalar parity.
- **FAIL:** Compile failure, invalid affinity or unsafe ISA dispatch.

### W03-V02

- **Phase:** PRE-LIVE.
- **Environment:** GPU/Windows.
- **Procedure / input:** Run Cache on weaker CPU and Hybrid on capable CPU where available; compare direct outputs.
- **PASS:** C-NUM and clean mode diagnostics; missing capability case explicitly BLOCKED.
- **FAIL:** Wrong output, unsupported CPU crash or false qualification.

## W04 — Portable subprocess, server and filesystem paths

### W04-V01

- **Phase:** PRE-LIVE.
- **Environment:** Native Windows host/mock service.
- **Procedure / input:** Compile/link actual native CLI/server; exercise parser, routing/API mock, port bind/conflict, start/stop/cancel, subprocess args incl spaces/Unicode/quotes/metacharacters/empty, missing helper, timeout/nonzero child, temporary cleanup and process-tree shutdown. Fake backend only.
- **PASS:** Native usable mock service, literal argv, correct API/error/cleanup, no POSIX-only dependency or orphan handles/children.
- **FAIL:** Wrong args/API, shell injection, orphan process/handle, broken shutdown or unsafe actual load.

### W04-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU/Windows.
- **Procedure / input:** Start/stop/restart CLI/server, /health,/v1/models, streaming/tool-call smoke with real model; absent media dependencies explicit.
- **PASS:** Correct API responses, clean cancellation/restart and VRAM release, no hidden media success.
- **FAIL:** Broken API, hung stop, unreleased memory or silent audio omission.

## W05 — Native Windows build, dependency and installer

### W05-V01

- **Phase:** PRE-LIVE.
- **Environment:** Clean native Windows host and Linux regression build.
- **Procedure / input:** Actual native configure/build/link CLI/server/bench/profile/tests with supported CUDA/MSVC/Ninja, explicit SM89, CPU-safe flags, no bash/WSL/system CUDA assumption; clean installer dry-run with dummy artifacts and invalid checksums/missing DLLs, path spaces/Unicode and partial-update rollback. Linux configure/build regression where applicable.
- **PASS:** Usable native binaries and dependencies, selected arch correct, model-free functional tests pass, corrupt or missing dependencies fail cleanly; no WSL.
- **FAIL:** Native compile/link/dependency/installer failure, wrong architecture, unsafe update or model start.

### W05-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU/Windows.
- **Procedure / input:** Install on clean native Windows RTX 4090 environment, launch correct executable, update and restart.
- **PASS:** Native process (not WSL), correct UUID/SM89, checkpoint manifest verified, health and smoke pass.
- **FAIL:** Wrong target, dependency missing, failed startup or WSL masquerading as native.

## W06 — Qualify native Windows release profile

### W06-V01

- **Phase:** FINAL-LIVE.
- **Environment:** GPU/Windows.
- **Procedure / input:** All applicable mandatory suites with fixtures; 32K/128K/256K no-spec/MTP/DFlash admitted profiles, loop/offload F01 and minimum cache F02, optional vision only if enabled, startup/first capture/steady and competing VRAM.
- **PASS:** C-NUM/C-MEM/C-DIST, no unexpected skips/late OOM; inadmissible combos rejected early; reserve validated and logged.
- **FAIL:** Any unqualified mandatory case, wrong weights, late OOM or absent native hardware.

### W06-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU/Windows.
- **Procedure / input:** 30-minute repeated requests/stream cancellation/stop-restart; 5+ repeated benchmark samples and raw telemetry, cold/warm PLE.
- **PASS:** No crash/hang, bounded memory per C-MEM/QA03, correct outputs and measured baseline.
- **FAIL:** Leaks, non-repeatable measurements, skipped hardware or unsupported capability claimed.
