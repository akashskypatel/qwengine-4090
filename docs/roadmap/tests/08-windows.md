# Test specifications — Native Windows 4090 deployment

**Active baseline:** merged fork `0b9b3d4322f37c30a1ed979563d4670958eb2c56` (upstream `683d4fbe6715b3053f495cac34aac71e48eeb11a`). [Rebaseline decisions](../../reviews/UPSTREAM-4090-rebaseline.md) and [integration handoff](../../reviews/UPSTREAM-4090-next-handoff.md). Source presence is not build or runtime qualification. Historical T00 and review evidence are immutable, not current candidate evidence. QA01-MERGE must pass before further implementation turns; all real model loading/inference remains FINAL-LIVE after QA04. Do not reimplement inherited features; repair only demonstrated residual defects.

**Rebaseline:** Upstream supports Linux Ada/Ampere/Blackwell, not native Windows. SM89 presets and compiler-gated -march=native exist, but do not replace the Win32 I/O, registration, ISA, subprocess, toolchain and WDDM work.

[Roadmap](../README.md) | [Domain tasks](../epics/08-windows.md) | [Shared validation protocol](../validation.md)

These are planned tests, not results. All start NOT RUN. **PRE-LIVE** cases are model-free and run during implementation/build verification. **FINAL-LIVE** cases are intentionally deferred until QA04 freezes the entire selected implementation scope; do not execute a model-dependent test earlier. See [live qualification](../live-qualification.md). Each test requires the pinned source and input fixtures, exact command/config/seed, actual observed values and exit status in its evidence record. Host/build tests may use mocks; physical GPU tests must actually execute on the named environment. C-NUM, C-DIST, C-QUALITY, C-MEM and C-PERF are defined in [validation.md](../validation.md). Fail conditions are disjunctive; all pass conditions must hold. Missing evidence/fixtures/hardware in an eligible phase => BLOCKED, never PASS. Before QA04, FINAL-LIVE remains DEFERRED-LIVE, not a failure or prerequisite for build readiness.

## W01 — Portable checkpoint and PLE file I/O

### W01-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host/Windows.
- **Procedure / input:** Sparse fixture >4 GiB offsets, unaligned ranges, partial/EOF reads, UTF-16/long paths, concurrent reads, access-denied and truncated files.
- **PASS:** Exact byte/hash parity with Linux reference, explicit errors, all file/mapping handles closed.
- **FAIL:** Wrong bytes/offsets, invalid path behavior, leak or silent short read.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### W01-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU/Windows.
- **Procedure / input:** Load real checkpoint and gather PLE rows cold/warm; compare pinned Linux golden or direct reference.
- **PASS:** Exact selected PLE rows and C-NUM logits, no host I/O errors; cold/warm measurements recorded.
- **FAIL:** Incorrect weights/rows or no actual Windows execution.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## W02 — Win32 host allocation and CUDA registration

### W02-V00

- **Phase:** PRE-LIVE. Model-free synthetic or mocked inputs only.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Verify native mapped host memory with synthetic buffers. Build Windows host backend; allocate generated buffers, exercise registration, map, fault injection and cleanup on native CUDA when available.
- **PASS:** Correct mapped bytes and cleanup, safe fallback; no checkpoint loads.
- **FAIL:** Null UVA, leak, build failure or actual weights.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### W02-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host/Windows.
- **Procedure / input:** Mock success/failure/partial registration, alignment, ordinary/large-page fallback, move/destruction; check counters.
- **PASS:** Exact requested/aligned bytes, cleanup once, normal user works without large-page privilege, explicit memory kind.
- **FAIL:** Leak, double free/unregister, privilege dependency or inaccurate counters.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### W02-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU/Windows.
- **Procedure / input:** Exercise embedding/PLE/expert/vision host mappings and long prefill under injected or actual pin pressure.
- **PASS:** C-NUM/C-MEM, no null UVA, fallback/rejection before scheduling, correct cleanup across reload.
- **FAIL:** Registration-induced late failure, CUDA fault, leak or unqualified fallback.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## W03 — Portable CPU dispatch, intrinsics and affinity

### W03-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host/Windows.
- **Procedure / input:** MSVC/selected supported host compiler build, CPU capability mocks, multiple processor groups and restricted affinity; scalar reference tests.
- **PASS:** No illegal instructions, valid thread affinity, Auto selects correct mode, C-NUM scalar parity.
- **FAIL:** Compile failure, invalid affinity or unsafe ISA dispatch.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### W03-V02

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** GPU/Windows.
- **Procedure / input:** Run Cache on weaker CPU and Hybrid on capable CPU where available; compare direct outputs.
- **PASS:** C-NUM and clean mode diagnostics; missing capability case explicitly BLOCKED.
- **FAIL:** Wrong output, unsupported CPU crash or false qualification.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## W04 — Portable subprocess, server and filesystem paths

### W04-V00

- **Phase:** PRE-LIVE. Model-free synthetic or mocked inputs only.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Verify native server without model. Compile/link native CLI/server and exercise parser, mock service, routing/port/process/stop/cancel with fake backend; --help only if no load path.
- **PASS:** No POSIX dependency, correct args/API mock and resource cleanup; no model loaded.
- **FAIL:** Native build/server mock failure, unsafe subprocess or live model launch.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### W04-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host/Windows.
- **Procedure / input:** Paths with spaces/Unicode, quoting/metacharacters passed as literal args, timeout and nonzero child, temporary cleanup, port bind/stop and optional helper absent.
- **PASS:** No shell injection/incorrect args, no orphan process/handle, correct error and shutdown; text-only healthy.
- **FAIL:** Lost args, zombie child, path error, crash or hidden optional-feature failure.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### W04-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU/Windows.
- **Procedure / input:** Start/stop/restart CLI/server, /health,/v1/models, streaming/tool-call smoke with real model; absent media dependencies explicit.
- **PASS:** Correct API responses, clean cancellation/restart and VRAM release, no hidden media success.
- **FAIL:** Broken API, hung stop, unreleased memory or silent audio omission.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## W05 — Native Windows build, dependency and installer

### W05-V00

- **Phase:** PRE-LIVE. Model-free synthetic or mocked inputs only.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Verify native build and installer with no-model mode. Run clean native Windows configure/build/link for CLI/server/bench/profile/tests; verify PE artifacts and SM89 selection; dry-run installer with dummy manifest, no checkpoint download/load/start; run model-free labeled tests.
- **PASS:** All required binaries built natively, correct architecture, no WSL, model-free tests pass; real install/inference deferred.
- **FAIL:** Build/test failure, wrong architecture, model load or non-native artifact.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### W05-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host/build.
- **Procedure / input:** Clean Windows build from documented toolchain, CPU-safe build and Linux regression configure; mock installer selection/checksum failure.
- **PASS:** Build compiles CLI/server/bench/tests natively, correct architecture/flags, checksum failure stops, no bash/WSL required.
- **FAIL:** Build failure, wrong repo/device, nonportable compiler flag or unverified artifact.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### W05-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU/Windows.
- **Procedure / input:** Install on clean native Windows RTX 4090 environment, launch correct executable, update and restart.
- **PASS:** Native process (not WSL), correct UUID/SM89, checkpoint manifest verified, health and smoke pass.
- **FAIL:** Wrong target, dependency missing, failed startup or WSL masquerading as native.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## W06 — Qualify native Windows release profile

### W06-V01

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU/Windows.
- **Procedure / input:** All applicable mandatory suites with fixtures; 32K/128K/256K no-spec/MTP/DFlash admitted profiles, loop/offload F01 and minimum cache F02, optional vision only if enabled, startup/first capture/steady and competing VRAM.
- **PASS:** C-NUM/C-MEM/C-DIST, no unexpected skips/late OOM; inadmissible combos rejected early; reserve validated and logged.
- **FAIL:** Any unqualified mandatory case, wrong weights, late OOM or absent native hardware.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### W06-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU/Windows.
- **Procedure / input:** 30-minute repeated requests/stream cancellation/stop-restart; 5+ repeated benchmark samples and raw telemetry, cold/warm PLE.
- **PASS:** No crash/hang, bounded memory per C-MEM/QA03, correct outputs and measured baseline; report native Windows separately.
- **FAIL:** Leaks, non-repeatable measurements, skipped hardware or unsupported capability claimed.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

