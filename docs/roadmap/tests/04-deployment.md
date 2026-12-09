# Test specifications — Linux deployment, GPU selection and CPU portability

[Roadmap](../README.md) | [Domain tasks](../epics/04-deployment.md) | [Shared validation protocol](../validation.md)

These are planned tests, not results. All start NOT RUN. Each test requires the pinned source and input fixtures, exact command/config/seed, actual observed values and exit status in its evidence record. Host/build tests may use mocks; physical GPU tests must actually execute on the named environment. C-NUM, C-DIST, C-QUALITY, C-MEM and C-PERF are defined in [validation.md](../validation.md). Fail conditions are disjunctive; all pass conditions must hold. Missing evidence/fixtures/hardware => BLOCKED, never PASS.

## T09 — Correct bootstrap and Quick Start routing (F07)

### T09-V01

- **Environment:** host.
- **Procedure / input:** Mock git/curl/setup, clean directory and existing checkout with fork/other origin; inspect manifest selection.
- **PASS:** All fresh routes resolve akashskypatel/qwengine-4090; existing intended origin preserved; other repo rejected or explicit selection; pinned manifest unchanged.
- **FAIL:** Wrong origin, unexpected reset/reclone, or unpinned model.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### T09-V02

- **Environment:** GPU/Linux.
- **Procedure / input:** Clean install or staged offline mirror then update on target Linux; check git remote, commit, model checksums, CLI health.
- **PASS:** Correct repo and intended revision, verified manifest files, successful smoke on supported device.
- **FAIL:** Wrong checkout/model, install failure or false speed claim.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## T10 — Align selected CUDA device and architecture (F07)

### T10-V01

- **Environment:** host.
- **Procedure / input:** Mock Ada index0/Blackwell index1 and reverse, one 4090, explicit UUID/ordinal, masked/reordered CUDA_VISIBLE_DEVICES, invalid index; verify build/serve args.
- **PASS:** Selected physical identity and visible ordinal map consistently; 4090=>89, Blackwell=>120a; invalid/mismatch explicit rejection.
- **FAIL:** Any selection mismatch or hidden default device ambiguity.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### T10-V02

- **Environment:** GPU.
- **Procedure / input:** Launch SM89 binary on 4090 and deliberately mismatch binary/device; mixed machine when available; observe allocation trace.
- **PASS:** Correct device UUID logged and smoke passes; mismatch rejected before large model allocations; mixed hardware absence BLOCKED for that case.
- **FAIL:** Incompatible CUDA error after load, wrong GPU, or false mixed-GPU qualification.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## DEP01 — Portable host CPU ISA and topology contract

### DEP01-V01

- **Environment:** host.
- **Procedure / input:** Test mocked CPUID/OS flags, cpuset restrictions, no AVX512 build, binary execution on non-AVX512 CPU and capable CPU where available.
- **PASS:** No unsupported ISA dispatch; eligible threads inside cpuset; scalar reference C-NUM; Auto selection matches capabilities.
- **FAIL:** Illegal instruction, wrong capability or oversubscription outside allowed CPUs.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### DEP01-V02

- **Environment:** GPU.
- **Procedure / input:** Run Cache fallback on non-AVX512 host, Hybrid on capable host and compare against direct experts.
- **PASS:** C-NUM and no unsupported instruction, correct mode/CPU reporting.
- **FAIL:** Wrong output or crash; missing physical CPU coverage BLOCKED.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## DEP02 — Optional AVX2 CPU MoE backend

### DEP02-V01

- **Environment:** host.
- **Procedure / input:** Compare AVX2 vs scalar for all legal routed shapes T=1..8, varied scales, unsupported CPU fallback.
- **PASS:** C-NUM and runtime guard correct; no unsupported instructions.
- **FAIL:** Parity or dispatch failure.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### DEP02-V02

- **Environment:** GPU.
- **Procedure / input:** Measure cold misses and mixed hits for representative offload configurations.
- **PASS:** C-PERF on end-to-end throughput with same budget; no regressions on scalar/AVX512 controls.
- **FAIL:** No benefit or parity/quality failure; reject.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## DEP03 — Qualify WSL separately (not native Windows)

### DEP03-V01

- **Environment:** host.
- **Procedure / input:** Check platform detection, driver/toolkit validation and path handling under WSL; review diagnostics for pinned pressure.
- **PASS:** Correct environment classification and capability reporting; no Linux-only assumptions silently accepted.
- **FAIL:** WSL labeled native Windows or missing diagnostics.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### DEP03-V02

- **Environment:** GPU.
- **Procedure / input:** Run 32K text, long offload prefill, cold/warm PLE, pin-failure case and repeated requests on WSL.
- **PASS:** C-MEM/C-NUM and required smoke pass; WSL evidence separate; no hidden page/pin failure.
- **FAIL:** Crash, late OOM or missing real WSL run.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

