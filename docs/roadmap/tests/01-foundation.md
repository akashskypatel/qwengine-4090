# Test specifications — Baseline, harness and evidence

[Roadmap](../README.md) | [Domain tasks](../epics/01-foundation.md) | [Shared validation protocol](../validation.md)

These are planned tests, not results. All start NOT RUN. Each test requires the pinned source and input fixtures, exact command/config/seed, actual observed values and exit status in its evidence record. Host/build tests may use mocks; physical GPU tests must actually execute on the named environment. C-NUM, C-DIST, C-QUALITY, C-MEM and C-PERF are defined in [validation.md](../validation.md). Fail conditions are disjunctive; all pass conditions must hold. Missing evidence/fixtures/hardware => BLOCKED, never PASS.

## T00 — Capture reference and preserve defect reproducers

### T00-V01

- **Environment:** host.
- **Procedure / input:** Reproduce pre-fix F01/F02 arithmetic/state trace; check baseline manifest schema and pinned revisions.
- **PASS:** F01 requested=28/actual=27 trace and F02 exact 113246976 bytes => old inverse 63 documented; all required manifest fields present (unavailable fields explicitly null/reason).
- **FAIL:** Missing trace, fabricated hardware result, unpinned input or missing field.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### T00-V02

- **Environment:** GPU.
- **Procedure / input:** On 4090 if available, build release/dev SM89 and run non-looped no-spec smoke with safe admitted context; record all seven CTest results and any skips.
- **PASS:** Executable loads pinned model, produces >=32 accepted tokens, no CUDA errors; build/test exit codes and skipped fixtures explicitly recorded. If unsafe/unavailable, mark this test BLOCKED, not PASS.
- **FAIL:** Crash, silent skip, invalid output, unsupported architecture, or unrecorded results.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## QA01 — Make host/GPU/fixture test outcomes explicit

### QA01-V01

- **Environment:** host.
- **Procedure / input:** Run with valid fixture paths, missing paths and malformed fixtures; list CTest labels and check expected test IDs.
- **PASS:** Missing required fixture produces visible skip/BLOCKED or nonzero in qualification mode; malformed fixture fails; valid fixture assertions execute; seven original suites remain registered.
- **FAIL:** Silent success without assertions, unversioned fixture, or removed suite.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### QA01-V02

- **Environment:** GPU.
- **Procedure / input:** Run all seven suites plus new tests with real fixtures on SM89; collect per-test assertions and sanitizer smoke results.
- **PASS:** All applicable mandatory assertions executed and pass; zero unexpected skips, CUDA/sanitizer errors.
- **FAIL:** Any mandatory fixture skipped or failed, unexplained sanitizer finding.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## QA02 — Build repeatable benchmark and allocation telemetry

### QA02-V01

- **Environment:** host.
- **Procedure / input:** Feed synthetic known samples, missing counters, mismatched revisions/configs and zero accepted tokens to comparison script.
- **PASS:** Correct medians/p95/ratios and deterministic bootstrap result; invalid or mismatched comparison rejected with reason; no divide by zero.
- **FAIL:** Incorrect metrics, incomparable runs combined, missing metadata ignored.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### QA02-V02

- **Environment:** GPU.
- **Procedure / input:** Collect two repeated 4090 baseline runs with telemetry off/on, then an instrumented trace; reconcile accepted tokens and allocation totals.
- **PASS:** Counters match emitted accepted tokens exactly; sampling phase peaks and placement recorded; instrumentation overhead <=2% median throughput or disabled in timed runs; raw trace readable.
- **FAIL:** Incorrect token count, unexplained allocation discrepancy, or profiling overhead contaminates benchmark.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## QA03 — Qualify corrected 4090 reference before experiments

### QA03-V01

- **Environment:** GPU.
- **Procedure / input:** Run matrix in validation.md for 32K/128K/256K, no-spec/MTP/DFlash, loop depth 1 and targeted depth 2/3 offload/full-GPU, vision on/off; record infeasible cases as expected rejections.
- **PASS:** Every admitted mandatory case passes correctness, memory and repeatability gates; infeasible cases rejected early with ledger; F01/F02 GPU reproducers now pass; no unqualified profile silently advertised.
- **FAIL:** Any incorrect output, OOM after admission, missing mandatory case, or unrecorded placement.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### QA03-V02

- **Environment:** GPU.
- **Procedure / input:** Produce 5 paired/repeated reference samples per eligible workload and publish raw evidence; run 30-minute mixed workload soak.
- **PASS:** No unexplained resets, hangs, CUDA failures or leaks; steady device/pinned allocation growth <=16 MiB after warmup; stable baseline recorded per OS/device.
- **FAIL:** Unstable baseline, absent hardware, or leaks; absent hardware is BLOCKED.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

