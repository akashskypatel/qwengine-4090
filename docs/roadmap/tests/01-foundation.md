# Test specifications — Baseline, harness and evidence

[Roadmap](../README.md) | [Domain tasks](../epics/01-foundation.md) | [Functional acceptance gates](../validation.md) | [Scope decisions](../../reviews/FUNCTIONAL-TEST-SCOPE.md)

Only substantive functional, numerical, memory, platform and performance tests below are required. PRE-LIVE uses model-free host/synthetic GPU inputs. FINAL-LIVE actual model loading/inference remains deferred until QA04. Reuse a single actual result for overlapping assertions; no duplicate run merely for a test ID. Record command/config, observed result and relevant error or metrics once. A failed or missing required functional assertion is not a pass. Optional experiments run only if selected.

## T00 — Capture reference and preserve defect reproducers

Historical completed reference only; old test IDs retired. F01/F02 production regressions under T01/T02.

## QA01 — Merged functional regression and safe test entry points

### QA01-V00

- **Phase:** PRE-LIVE.
- **Environment:** Host and physical SM89 GPU (synthetic only).
- **Procedure / input:** Build the merged release/dev engine normally and run the existing seven real functional suites' model-free cases (NVFP4 codec/decode/prefill, PLE/GR/dense, text/speculation/protocol, DFlash, loop, hybrid MoE, MRoPE/embed); include the independent synthetic MRoPE and loop numerical regressions. Use explicit functional test selection, not the strict QA01 inventory/pin runner. Verify once on the actual shared dispatch that default mixed suites cannot load real artifacts even with live environment variables present, and explicit real subcases without authorization cannot load. Exercise the intended post-QA04 real selection path using a no-I/O stub (not real weights), including success, missing fixture and actual failure return. Keep mock and real fixture paths separate.
- **PASS:** All applicable actual functional assertions pass; no unsupported instruction, CUDA error, accidental model access, NaN or false success. A valid explicitly authorized selection can reach its intended loader boundary; missing fixture/failure cannot pass. Do not require a separate plan, ledger, tool identity or freeze-token test suite.
- **FAIL:** Any actual numerical, dispatch, loader isolation or resource failure, or required functional case cannot run.

### QA01-V01

- **Phase:** PRE-LIVE.
- **Environment:** Host and synthetic GPU as needed.
- **Procedure / input:** Use the existing independent MRoPE CPU oracle and bounded parsers. Check valid synthetic fixture/output and malformed dimensions, arithmetic overflow, truncated/extra payload, nonfinite data, invalid/absent path, excessive sizes and nonregular file (including FIFO) against the actual parser. Positive case reaches actual numerical assertions; missing required fixture fails clearly; real vision selection cannot use a synthetic mock to pass. Preserve accepted loop finiteness/reduction/alias regressions and reuse ordinary tests; no separate fixture signature, generator provenance, sidecar, hash race or parser self-authentication suite.
- **PASS:** Valid input produces correct reference results; malformed or missing required input fails safely before unsafe allocation/read or GPU/model access. No false pass, invalid arithmetic, OOB or hang.
- **FAIL:** Wrong reference result, missing actual assertion, unsafe input handling, mocked result presented as real or hang.

### QA01-V02

- **Phase:** FINAL-LIVE.
- **Environment:** Host/GPU on selected platform, after QA04.
- **Procedure / input:** Run explicit real frontend/tokenizer, loop_weights_real adapter sidecar parity and vision_weights encoder/golden cases for the selected features. Reuse actual same-case results from T01/T07/MM03 when they establish the same assertion. Use real inputs, not synthetic substitutes; do not rerun unrelated synthetic suites simply because live phase opened.
- **PASS:** Actual frontend/chat-template/output-session, selected loop adapter effective-weight and vision encoder/golden assertions pass; missing required inputs fail or are BLOCKED, not PASS.
- **FAIL:** Incorrect outputs, real loader inaccessible after QA04, mock substituted for real, or required case fails.

## QA02 — Benchmark/profiler functional metrics

### QA02-V00

- **Phase:** PRE-LIVE.
- **Environment:** Host/build and synthetic GPU where relevant.
- **Procedure / input:** Repair profiler safe help and required --model-dir; reject malformed/missing options without loading weights. Use synthetic timing/allocation/routing/token events to verify actual benchmark/profiler output: TTFT, prefill/decode, accepted output count, elapsed time, resident layers, graph/capture and device/host/pinned phase peaks including embedding/codebooks, cold/warm PLE and effective paths. Check zero/empty/nonfinite events and cancellation/error status. Use existing benchmark facilities; no bespoke statistical comparison or evidence-schema verification tests.
- **PASS:** Safe help and explicit errors without a model, correct real counters/phase peaks/rates from synthetic events, no division by zero or invalid results.
- **FAIL:** Unsafe default loader, wrong counters/latency/rates/peaks, hidden error or actual model access.

### QA02-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** During final qualification, collect actual benchmark/profiler measurements and compare telemetry on/off for the same workload. Reconcile emitted accepted tokens, actual device/host/pinned allocations, resident layers and timing; use the same QA03 runs when sufficient.
- **PASS:** Accurate counters and allocation/timing results; instrumentation overhead <=2% median throughput or disabled in timed runs.
- **FAIL:** Incorrect accepted counts or resource/timing values, or instrumentation distorts the comparison.

## QA03 — Qualify corrected 4090 reference in final live phase

### QA03-V01

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** After QA04, use corrected merged engine as the control, with optional experimental variants off. Run admitted profiles in validation.md incl 32K/64K/128K/256K and upstream comparison chunks, explicit no-spec/MTP/DFlash, loop depth1/2/3 and full/offloaded cases, optional vision and codebooks/embedding placement. Verify actual outputs, allocation/capacity and early rejection. Reuse identical functional cases across task IDs; no mandatory legacy stock smoke.
- **PASS:** All admitted required paths generate correct outputs with bounded memory and repeatability, infeasible configs reject before unsafe allocation; F01/F02 repaired path passes.
- **FAIL:** Wrong output, late OOM, untested required path or hidden placement change.

### QA03-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Produce 5 paired/repeated reference samples per eligible workload and publish raw evidence; run 30-minute mixed workload soak.
- **PASS:** No unexplained resets, hangs, CUDA failures or leaks; steady device/pinned allocation growth <=16 MiB after warmup; stable baseline recorded per OS/device.
- **FAIL:** Unstable baseline, absent hardware, or leaks; absent hardware is BLOCKED.

## QA04 — Integrated implementation and build freeze (no model loading)

Build/implementation sequencing gate, not a test. No dedicated QA04 test IDs.
