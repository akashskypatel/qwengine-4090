# Test specifications — Linux deployment, GPU selection and CPU portability

**Active baseline:** merged fork `0b9b3d4322f37c30a1ed979563d4670958eb2c56` (upstream `683d4fbe6715b3053f495cac34aac71e48eeb11a`). [Rebaseline decisions](../../reviews/UPSTREAM-4090-rebaseline.md) and [integration handoff](../../reviews/UPSTREAM-4090-next-handoff.md). Source presence is not build or runtime qualification. Historical T00 and review evidence are immutable, not current candidate evidence. QA01-MERGE must pass before further implementation turns; all real model loading/inference remains FINAL-LIVE after QA04. Do not reimplement inherited features; repair only demonstrated residual defects.

**Rebaseline:** Upstream supplies architecture detection, SM86/89 presets and 24g profiles, and the merge corrects fork bootstrap and cuBLAS symlink. Verify these paths rather than rebuilding them. Residual UUID/mask/device consistency, admission and platform contracts remain.

[Roadmap](../README.md) | [Domain tasks](../epics/04-deployment.md) | [Shared validation protocol](../validation.md)

These are planned tests, not results. All start NOT RUN. **PRE-LIVE** cases are model-free and run during implementation/build verification. **FINAL-LIVE** cases are intentionally deferred until QA04 freezes the entire selected implementation scope; do not execute a model-dependent test earlier. See [live qualification](../live-qualification.md). Each test requires the pinned source and input fixtures, exact command/config/seed, actual observed values and exit status in its evidence record. Host/build tests may use mocks; physical GPU tests must actually execute on the named environment. C-NUM, C-DIST, C-QUALITY, C-MEM and C-PERF are defined in [validation.md](../validation.md). Fail conditions are disjunctive; all pass conditions must hold. Missing evidence/fixtures/hardware in an eligible phase => BLOCKED, never PASS. Before QA04, FINAL-LIVE remains DEFERRED-LIVE, not a failure or prerequisite for build readiness.

## T09 — Verify fork bootstrap, private toolkit and pinned downloads (F07)

### T09-V00

- **Phase:** PRE-LIVE. Model-free synthetic or mocked inputs only.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Verify existing merged bootstrap/install/update with mocked git/download/no-start and clean private toolkit build (including cuBLAS symlink and actual linker resolution); dummy target/drafter manifest artifacts, no real download/load/health.
- **PASS:** Correct origin, checksum and compile/link; no model or server start; explicit live install check deferred.
- **FAIL:** Wrong repository, build failure or actual model load.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### T09-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** Mock git/curl/setup/download, fresh and existing checkout (exact HTTPS/SSH fork origin/branch; similar repo, wrong branch, dirty/detached); checksum mismatch/partial update, auto DFlash/none/off/custom path, model-free manifest selection and actual-origin update.
- **PASS:** Correct branch/origin, pinned target and added DFlash2 metadata unchanged unless separately approved; no implicit overwrite or wrong repository, missing library detected.
- **FAIL:** Wrong origin, unexpected reset/reclone, or unpinned model.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### T09-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU/Linux.
- **Procedure / input:** Clean install or staged offline mirror then update on target Linux; check git remote, commit, model checksums, CLI health.
- **PASS:** Correct repo and intended revision, verified manifest files, successful smoke on supported device.
- **FAIL:** Wrong checkout/model, install failure or false speed claim.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## T10 — Complete selected-device identity and architecture consistency (F07)

### T10-V00

- **Phase:** PRE-LIVE. Model-free synthetic or mocked inputs only.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Compile explicit SM89 control and retained other targets; selected fatbin only when in scope. Test inherited runtime capability and actual UUID/visible ordinal/compiled-target early mismatch guard with mocked inventory or CUDA context only; no loader.
- **PASS:** Selected architecture/device agree; mismatch rejected before loader; no real weights loaded.
- **FAIL:** Wrong GPU, late mismatch or model load.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### T10-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** Mock Ada/Blackwell and 4090/3080 in both orders, single numeric mask and UUID/list/reordered/PCI order, invalid index/UUID/no visible device, saved profile and explicit arch/tier; verify same selected UUID and visible ordinal in build/serve.
- **PASS:** Selected physical identity and visible ordinal map consistently; 4090=>89, Blackwell=>120a; invalid/mismatch explicit rejection.
- **FAIL:** Any selection mismatch or hidden default device ambiguity.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### T10-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Launch SM89 binary on 4090 and deliberately mismatch binary/device; mixed machine when available; observe allocation trace.
- **PASS:** Correct device UUID logged and smoke passes; mismatch rejected before large model allocations; mixed hardware absence BLOCKED for that case.
- **FAIL:** Incompatible CUDA error after load, wrong GPU, or false mixed-GPU qualification.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## DEP01 — Portable host CPU ISA and topology contract

### DEP01-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** Test mocked CPUID/OS flags, cpuset restrictions, no AVX512 build, binary execution on non-AVX512 CPU and capable CPU where available.
- **PASS:** No unsupported ISA dispatch; eligible threads inside cpuset; scalar reference C-NUM; Auto selection matches capabilities.
- **FAIL:** Illegal instruction, wrong capability or oversubscription outside allowed CPUs.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### DEP01-V02

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** GPU.
- **Procedure / input:** Run Cache fallback on non-AVX512 host, Hybrid on capable host and compare against direct experts.
- **PASS:** C-NUM and no unsupported instruction, correct mode/CPU reporting.
- **FAIL:** Wrong output or crash; missing physical CPU coverage BLOCKED.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## DEP02 — Optional AVX2 CPU MoE backend

### DEP02-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** Compare AVX2 vs scalar for all legal routed shapes T=1..8, varied scales, unsupported CPU fallback.
- **PASS:** C-NUM and runtime guard correct; no unsupported instructions.
- **FAIL:** Parity or dispatch failure.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### DEP02-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Measure cold misses and mixed hits for representative offload configurations.
- **PASS:** C-PERF on end-to-end throughput with same budget; no regressions on scalar/AVX512 controls.
- **FAIL:** No benefit or parity/quality failure; reject.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## DEP03 — Qualify WSL separately (not native Windows)

### DEP03-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** Check platform detection, driver/toolkit validation and path handling under WSL; review diagnostics for pinned pressure.
- **PASS:** Correct environment classification and capability reporting; no Linux-only assumptions silently accepted.
- **FAIL:** WSL labeled native Windows or missing diagnostics.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### DEP03-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Run 32K text, long offload prefill, cold/warm PLE, pin-failure case and repeated requests on WSL.
- **PASS:** C-MEM/C-NUM and required smoke pass; WSL evidence separate; no hidden page/pin failure.
- **FAIL:** Crash, late OOM or missing real WSL run.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

