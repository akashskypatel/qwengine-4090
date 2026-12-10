# Test specifications — Linux deployment, GPU selection and CPU portability

[Roadmap](../README.md) | [Domain tasks](../epics/04-deployment.md) | [Functional acceptance gates](../validation.md) | [Scope decisions](../../reviews/FUNCTIONAL-TEST-SCOPE.md)

Only substantive functional, numerical, memory, platform and performance tests below are required. PRE-LIVE uses model-free host/synthetic GPU inputs. FINAL-LIVE actual model loading/inference remains deferred until QA04. Reuse a single actual result for overlapping assertions; no duplicate run merely for a test ID. Record command/config, observed result and relevant error or metrics once. A failed or missing required functional assertion is not a pass. Optional experiments run only if selected.

## T09 — Verify fork bootstrap, private toolkit and pinned downloads (F07)

### T09-V01

- **Phase:** PRE-LIVE.
- **Environment:** Linux host, mocked downloads/git and clean private-toolkit build.
- **Procedure / input:** Exercise actual bootstrap/install/update using dummy artifacts, correct fork/branch and wrong checkout rejection, paths with spaces, corrupt/partial downloads and checksum mismatch, DFlash auto/none/off/custom path, config/env precedence and rollback. Clean toolkit without system CUDA: verify actual CMake/link resolution of cuBLAS and required libraries. No real model download/start.
- **PASS:** Correct usable installation/build, intended source/download and drafter mode, invalid/corrupt input fails without destroying existing install; libraries resolve.
- **FAIL:** Broken install/update/link, wrong repo/model mode, unsafe overwrite or corrupt data accepted.

### T09-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU/Linux.
- **Procedure / input:** Clean install or staged offline mirror then update on target Linux; check git remote, commit, model checksums, CLI health.
- **PASS:** Correct repo and intended revision, verified manifest files, successful smoke on supported device.
- **FAIL:** Wrong checkout/model, install failure or false speed claim.

## T10 — Complete selected-device identity and architecture consistency (F07)

### T10-V01

- **Phase:** PRE-LIVE.
- **Environment:** Host mocks and actual CUDA device selection without weights.
- **Procedure / input:** Exercise installer and runtime selected device on 4090/3080 and Ada/Blackwell mixed order, numeric/UUID/list/reordered/PCI order masks, invalid/no visible device and saved profile/explicit arch mismatch. Compile SM89 and selected retained targets normally; check actual device/compiled path match and early mismatch refusal before model loader. Run device-context-only check on physical available GPU.
- **PASS:** Same physical UUID and visible ordinal through selection and launch, SM89 for 4090, correct compatible other selected targets, incompatible/ambiguous device rejected before load.
- **FAIL:** Wrong device, architecture, unsupported launch or late mismatch.

### T10-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Launch SM89 binary on 4090 and deliberately mismatch binary/device; mixed machine when available; observe allocation trace.
- **PASS:** Correct device UUID logged and smoke passes; mismatch rejected before large model allocations; mixed hardware absence BLOCKED for that case.
- **FAIL:** Incompatible CUDA error after load, wrong GPU, or false mixed-GPU qualification.

## DEP01 — Portable host CPU ISA and topology contract

### DEP01-V01

- **Phase:** PRE-LIVE.
- **Environment:** host.
- **Procedure / input:** Test mocked CPUID/OS flags, cpuset restrictions, no AVX512 build, binary execution on non-AVX512 CPU and capable CPU where available.
- **PASS:** No unsupported ISA dispatch; eligible threads inside cpuset; scalar reference C-NUM; Auto selection matches capabilities.
- **FAIL:** Illegal instruction, wrong capability or oversubscription outside allowed CPUs.

### DEP01-V02

- **Phase:** PRE-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Run Cache fallback on non-AVX512 host, Hybrid on capable host and compare against direct experts.
- **PASS:** C-NUM and no unsupported instruction, correct mode/CPU reporting.
- **FAIL:** Wrong output or crash; missing physical CPU coverage BLOCKED.

## DEP02 — Optional AVX2 CPU MoE backend

### DEP02-V01

- **Phase:** PRE-LIVE.
- **Environment:** host.
- **Procedure / input:** Compare AVX2 vs scalar for all legal routed shapes T=1..8, varied scales, unsupported CPU fallback.
- **PASS:** C-NUM and runtime guard correct; no unsupported instructions.
- **FAIL:** Parity or dispatch failure.

### DEP02-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Measure cold misses and mixed hits for representative offload configurations.
- **PASS:** C-PERF on end-to-end throughput with same budget; no regressions on scalar/AVX512 controls.
- **FAIL:** No benefit or parity/quality failure; reject.

## DEP03 — Qualify WSL separately (not native Windows)

### DEP03-V01

- **Phase:** PRE-LIVE.
- **Environment:** host.
- **Procedure / input:** Check platform detection, driver/toolkit validation and path handling under WSL; review diagnostics for pinned pressure.
- **PASS:** Correct environment classification and capability reporting; no Linux-only assumptions silently accepted.
- **FAIL:** WSL labeled native Windows or missing diagnostics.

### DEP03-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Run 32K text, long offload prefill, cold/warm PLE, pin-failure case and repeated requests on WSL.
- **PASS:** C-MEM/C-NUM and required smoke pass; WSL evidence separate; no hidden page/pin failure.
- **FAIL:** Crash, late OOM or missing real WSL run.
