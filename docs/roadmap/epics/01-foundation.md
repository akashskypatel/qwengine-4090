# Epic 01 — Baseline, harness and evidence

[Roadmap](../README.md) | [Execution and dependencies](../execution.md) | [Validation rules](../validation.md) | [Domain test specifications](../tests/01-foundation.md)

**Goal:** Establish pinned references, executable model-free checks and evidence contracts before modifying hot paths; freeze all implementations/builds before any live measurements.

**Suggested owner role:** QA / performance engineering (unassigned). All stories initially NOT STARTED. **Implementation dependencies are BUILD VERIFIED gates, not live qualification decisions.** All model loading, actual inference, full-model benchmarks and model-backed tests are FINAL-LIVE only, after [QA04](01-foundation.md#qa04). PRE-LIVE work uses source review, host/build checks and synthetic/model-free GPU kernels. Any profiling used to choose candidate implementations before freeze must be synthetic or pre-existing evidence. See [execution rules](../execution.md) and [live qualification](../live-qualification.md).

**Epic acceptance:** first complete all in-scope implementation and PRE-LIVE tests; mark BUILD VERIFIED, not DONE/ACCEPTED. Only after QA04 opens FINAL-LIVE may the associated model-backed tests determine DONE/ACCEPTED/REJECTED. No new substantive implementation may occur inside the live window; failure requiring code changes closes the window and returns to build verification. Synthetic GPU results do not establish model qualification.

### T00

**Capture reference and preserve defect reproducers** · P0 · Required · NOT STARTED

- **Dependencies:** None.
- **Code/area:** qwengine-4090.md; CMakePresets.json; apps/bench; apps/profile; tests/.
- **Implementation:** Pin source, model/drafter/adapter identifiers/hashes via metadata or offline checksum, compiler, driver, GPU UUID/SM count, CPU, OS, power/clocks, free VRAM, requested flags and seeds. Build the stock reference without loading a model; resolve actual placement and live metrics only during FINAL-LIVE. Preserve F01 stale-tag trace and F02 byte arithmetic; do not mark either GPU defect reproduced from host-only evidence. Save baseline manifests and logs under an evidence directory.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Reference manifest and executable host reproducers committed; stock build verification and eligible synthetic checks complete. Actual stock inference smoke is deferred to FINAL-LIVE; never run the known unsafe F01 configuration on stock.
- **PRE-LIVE test IDs:** [T00-V00](../tests/01-foundation.md#t00-v00), [T00-V01](../tests/01-foundation.md#t00-v01). 
- **FINAL-LIVE test IDs:** [T00-V02](../tests/01-foundation.md#t00-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### QA01

**Make host/GPU/fixture test outcomes explicit** · P0 · Required · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00).
- **Code/area:** tests/CMakeLists.txt; tests/test_vision_mrope.cu; tests/test_text_and_spec.cpp; tests/test_loop.cu.
- **Implementation:** Add deterministic host test target for pure contracts and parameterized fixture/model/adapter paths; eliminate developer absolute paths in qualification. Preserve existing seven suites. Register explicit SKIP/BLOCKED versus FAIL and DEFERRED-LIVE; implement and verify PRE_LIVE and FINAL_LIVE labels or explicit subcase filters, with a fail-closed no-real-model guard during implementation. Never use unrestricted CTest before QA04. Document exact fixture versions/hashes and commands.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Host tests can run without a CUDA device; fixture-backed qualification reports actual executed assertions, never a green skipped test.
- **PRE-LIVE test IDs:** [QA01-V00](../tests/01-foundation.md#qa01-v00), [QA01-V01](../tests/01-foundation.md#qa01-v01). 
- **FINAL-LIVE test IDs:** [QA01-V02](../tests/01-foundation.md#qa01-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### QA02

**Build repeatable benchmark and allocation telemetry** · P0 · Required · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00).
- **Code/area:** apps/bench/qwengine_bench.cpp; apps/bench/qwengine_bench_support.cpp; apps/profile/qwengine_profile.cpp; src/engine/engine.cpp; src/model/runtime.cpp.
- **Implementation:** Add machine-readable raw samples, stage timing, graph width/capture costs, accepted output count, TTFT, prefill, decode, resident layers, per-phase device/pinned/ordinary RAM, cache/transfer counters and cold/warm PLE. Capture Nsight Systems and Compute metadata without requiring profiler for normal execution. Implement comparison script and evidence schema from validation.md.
- **Requirements recorded from the T00 independent review (T00-R01; recorded, not implemented in T00-R01):** `apps/profile/qwengine_profile.cpp` must gain safe argument handling: `--help`/`-h` printing usage and exiting 0 without constructing a runtime (stock throws `unknown arg: --help`); removal of the developer-specific hardcoded default model directory (`/mnt/data/qwen4/nvfp4`, stock L370) in favor of a required `--model-dir`; unknown/missing-value arguments rejected with usage; and verified nonzero error propagation on every error path, with verification procedures capturing the binary's true exit status (the T00 evidence's recorded `profile-noargs-exit=0` was a pipeline-masking capture artifact — see `evidence/T00/linux-x86_64-wsl2/e9089fd/20261209T201344Z/CORRECTION-R00-01.md` and `evidence/T00-R01/linux-x86_64-wsl2/20261209T210246Z/entry-point-audit.md`).
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Model-free counter/comparison tests and benchmark/profile builds complete before freeze; real A/B runs and telemetry overhead measurement occur in FINAL-LIVE only.
- **PRE-LIVE test IDs:** [QA02-V00](../tests/01-foundation.md#qa02-v00), [QA02-V01](../tests/01-foundation.md#qa02-v01). 
- **FINAL-LIVE test IDs:** [QA02-V02](../tests/01-foundation.md#qa02-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### QA03

**Qualify corrected 4090 reference in final live phase** · P0 · Required · NOT STARTED

- **Dependencies:** [QA04](01-foundation.md#qa04).
- **Code/area:** tests/; apps/bench/; runtime-manifest.json.
- **Implementation:** FINAL-LIVE ONLY. After QA04 freezes all implementation and builds, establish corrected control measurements with all experimental flags disabled, then execute the pinned profile matrix. Preserve the safe stock smoke evidence separately; do not run known-invalid stock configurations. Measure actual headroom, baseline tolerances and primary metrics before final A/B qualification of already-built candidates. Linux and Windows evidence are distinct. No new substantive code here.
- **Final acceptance:** In FINAL-LIVE at least the low-latency text profile is qualified on a real 4090; additional profiles explicitly admitted or rejected. Corrected baseline and required regression outcomes recorded; no unsupported feature advertised.
- **PRE-LIVE test IDs:** None (final qualification only). 
- **FINAL-LIVE test IDs:** [QA03-V01](../tests/01-foundation.md#qa03-v01), [QA03-V02](../tests/01-foundation.md#qa03-v02).
- **Fail/stop:** QA04 must PASS before this story runs; applicable live FAIL blocks qualification, missing eligible hardware/fixture is BLOCKED. If a failure needs substantive changes, stop live testing, reopen implementation and build gates, then freeze again.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.


### QA04

**Integrated implementation and build freeze (no model loading)** · P0 · Required pre-live gate · NOT STARTED

- **Dependencies:** [T00](01-foundation.md#t00), [QA01](01-foundation.md#qa01), [QA02](01-foundation.md#qa02), [T01](02-correctness.md#t01), [T02](02-correctness.md#t02), [T03](02-correctness.md#t03), [T04](03-memory.md#t04), [T05](03-memory.md#t05), [T06](03-memory.md#t06), [T07](03-memory.md#t07), [T08](03-memory.md#t08), [T09](04-deployment.md#t09), [T10](04-deployment.md#t10), [W01](08-windows.md#w01), [W02](08-windows.md#w02), [W03](08-windows.md#w03), [W04](08-windows.md#w04), [W05](08-windows.md#w05), [E01](03-memory.md#e01), [E13](03-memory.md#e13), [E02A](06-speculation.md#e02a), [E02B](06-speculation.md#e02b), [E03](05-kernels.md#e03), [E04](05-kernels.md#e04), [E05](05-kernels.md#e05), [E06A](05-kernels.md#e06a), [E06B](05-kernels.md#e06b), [E07](05-kernels.md#e07), [E08](05-kernels.md#e08), [E09](05-kernels.md#e09), [E10A](05-kernels.md#e10a), [E10B](05-kernels.md#e10b), [E11A](06-speculation.md#e11a), [E11B](06-speculation.md#e11b), [E14](05-kernels.md#e14). These are BUILD VERIFIED prerequisites for the default full substantive implementation scope (including native Windows and E-series candidates). Add every selected DEP/MM/A story and every selected child story as mandatory scope-manifest prerequisites; exclude any optional/experimental item only by explicit pre-freeze maintainer decision with reason. W06, QA03 and E12 are final qualification tasks, not implementation prerequisites. No live PASS or experiment ACCEPTED decision is required here.
- **Code/area:** CMakeLists.txt; CMakePresets.json; tests/; all selected runtime/kernel/platform paths; frozen artifact and scope manifests.
- **Implementation:** Collect all in-scope reviewed commits and close substantive implementation before first model load. Build release/dev corrected-control and all selected opt-in candidates on intended platforms; build the audited stock revision only on a platform it already supports, validate CLI/server/bench/profile/test binaries, execute every eligible model-free test and synthetic sanitizer/graph check, freeze revisions, toolchains, flags, hashes, test queue and selected feature/platform matrix. Validate that the pre-live allowlist cannot load actual checkpoints, drafters, adapters, vision/audio models or run inference.
- **Acceptance:** QA04-V01 and QA04-V02 both PASS. Every in-scope implementation is BUILD VERIFIED and no unresolved substantive work remains. Actual model files may be staged/checksummed offline only; never loaded into an inference runtime before this gate. Record explicit signoff and artifact hashes; this opens FINAL-LIVE.
- **PRE-LIVE test IDs:** [QA04-V01](../tests/01-foundation.md#qa04-v01), [QA04-V02](../tests/01-foundation.md#qa04-v02).
- **FINAL-LIVE test IDs:** None.
- **Fail/stop:** Missing implementation, review, build verification, eligible synthetic/host test or artifact => BLOCKED/FAIL; no model load or inference. Any subsequent substantive code change invalidates this freeze and closes the live window until rebuilt and re-signed-off.
- **Evidence/rollback:** scope manifest, dependency closure, reviewed commits, commands/build logs, artifact SHA256, all PRE-LIVE results, frozen candidate/control flags, final live test register and reviewer signoff. Keep all deferred tests visible; do not claim they passed.
