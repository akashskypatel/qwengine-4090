# Test specifications — Baseline, harness and evidence

**Active baseline:** merged fork `0b9b3d4322f37c30a1ed979563d4670958eb2c56` (upstream `683d4fbe6715b3053f495cac34aac71e48eeb11a`). [Rebaseline decisions](../../reviews/UPSTREAM-4090-rebaseline.md) and [integration handoff](../../reviews/UPSTREAM-4090-next-handoff.md). Source presence is not build or runtime qualification. Historical T00 and review evidence are immutable, not current candidate evidence. QA01-MERGE must pass before further implementation turns; all real model loading/inference remains FINAL-LIVE after QA04. Do not reimplement inherited features; repair only demonstrated residual defects.

**Rebaseline:** Preserve T00's original stock pin and accepted reproducers. Upstream changed candidate source, native-code paths, test body and runtime manifest (new DFlash2 metadata); regenerate candidate identities only, keep historical evidence and fixture pins if unchanged. QA01 existing outstanding verification gaps remain.

[Roadmap](../README.md) | [Domain tasks](../epics/01-foundation.md) | [Shared validation protocol](../validation.md)

These are planned tests, not results. All start NOT RUN. **PRE-LIVE** cases are model-free and run during implementation/build verification. **FINAL-LIVE** cases are intentionally deferred until QA04 freezes the entire selected implementation scope; do not execute a model-dependent test earlier. See [live qualification](../live-qualification.md). Each test requires the pinned source and input fixtures, exact command/config/seed, actual observed values and exit status in its evidence record. Host/build tests may use mocks; physical GPU tests must actually execute on the named environment. C-NUM, C-DIST, C-QUALITY, C-MEM and C-PERF are defined in [validation.md](../validation.md). Fail conditions are disjunctive; all pass conditions must hold. Missing evidence/fixtures/hardware in an eligible phase => BLOCKED, never PASS. Before QA04, FINAL-LIVE remains DEFERRED-LIVE, not a failure or prerequisite for build readiness.

## T00 — Capture reference and preserve defect reproducers

### T00-V00

- **Phase:** PRE-LIVE. Model-free synthetic or mocked inputs only.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Reuse accepted historical stock e9089fd model-free release/dev builds and evidence. If reconstruction is actually necessary, verify stock source/archive and exact stock runtime-manifest metadata, not candidate manifest; build on originally supported platform only. No loader, server start or unrestricted CTest.
- **PASS:** Both applicable stock builds configure/compile/link on a platform supported by the stock revision, test listing and executed synthetic outcomes recorded; no checkpoint opened by inference process; hardware absent => BLOCKED only for synthetic GPU cases.
- **FAIL:** Build or synthetic failure, undocumented skip, or actual model load.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### T00-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** Reproduce pre-fix F01/F02 arithmetic/state trace; check baseline manifest schema and pinned revisions.
- **PASS:** F01 requested=28/actual=27 trace and F02 exact 113246976 bytes => old inverse 63 documented; all required manifest fields present (unavailable fields explicitly null/reason).
- **FAIL:** Missing trace, fabricated hardware result, unpinned input or missing field.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### T00-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** After QA04, use the already build-verified pinned stock reference (not the corrected candidate) on its originally supported platform and run non-looped no-spec smoke with safe admitted context if safe; record eligible CTest results and skips. No looped double-buffered offload on the stock revision. If unsafe or unavailable, BLOCKED; never run early. Stock native Windows is unsupported until the port: do not backport to stock for comparison. An explicitly approved platform/safety exclusion may be N/A; use the corrected control for same-platform comparisons.
- **PASS:** Executable loads pinned model, produces >=32 accepted tokens, no CUDA errors; build/test exit codes and skipped fixtures explicitly recorded. If unsafe/unavailable, mark this test BLOCKED, not PASS.
- **FAIL:** Crash, silent skip, invalid output, unsupported architecture, or unrecorded results.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## QA01 — Make host/GPU/fixture test outcomes explicit

**Post-merge prerequisite:** [QA01-MERGE U-01..U-04](../../reviews/UPSTREAM-4090-next-handoff.md) before B1-R02; current source/build and manifest identities must be regenerated. Historical stock manifest verified separately; current merged candidate includes new DFlash2 block. No old diagnostic counts assumed current.

**Additional mandatory child acceptance:** [R01A review](../../reviews/QA01-R01A-review.md), [original B/C/D handoff](../../reviews/QA01-next-handoff.md), [R01B review](../../reviews/QA01-R01B-review.md) and [prior handoff](../../reviews/QA01-R01B-next-handoff.md) define B/C/D, B2-01..B2-04 and C-08 and carried proof obligations. All applicable PRE-LIVE child assertions and complete consolidated regression must pass before QA01-V00/V01 sign-off; no missing fixture, unexplained numerical mismatch, mock substitution or ignored failed result. QA01-V02 DEFERRED-LIVE. [R01D independent review](../../reviews/QA01-R01D-review.md) accepts production fix and recorded repetitions, with sanitizer unavailable; [prior handoff](../../reviews/QA01-R01D-next-handoff.md) adds C-09a..c (environment/dispatch, inventory and fail-closed repetition tooling) to R01C before QA01 closure. [B-R02 review](../../reviews/QA01-R01B-R02-review.md) accepts scoped fixture and mock repair; [prior R01C handoff](../../reviews/QA01-R01C-handoff.md) splits C into three independent children and adds C-10a/b (empty mock flag, distinct fixture role, bounded file input and exact consumed bytes). All C-01..10 and consolidated strict regression mandatory before QA01 acceptance. [C-A review](../../reviews/QA01-R01C-A-review.md) and [prior handoff](../../reviews/QA01-R01C-A-R02-handoff.md) add CA2-01..04 as required C-A residual tests: exact full argv, property/value allowlist, deliberate deferral only, strict schema, shared host dispatch plan and actual callback counts. C-B/C-C still required. [C-A-R02 review](../../reviews/QA01-R01C-A-R02-review.md) accepts scoped repairs for progression; [prior C-B handoff](../../reviews/QA01-R01C-B-handoff.md) assigns C-B1/B2 with B-11a/b/c integration tests (successful final ledger via host mock, exact tool/command/fixture identity, actual approved plan and host gate proof). All prior requirements remain mandatory before QA01 closure. [B1 review](../../reviews/QA01-R01C-B1-review.md) and [prior handoff](../../reviews/QA01-R01C-B1-R02-handoff.md) add B1R2-01..04 to close self-authenticating plan/incomplete artifact and tool/role trust, actual stock metadata, bounded consumed-byte identity and provenance. B2 integration and C-C remain mandatory.

### QA01-V00

- **Phase:** PRE-LIVE. Model-free synthetic or mocked inputs only.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** QA01-MERGE U-01..U-04 first; after B1-R02/B2/C-C, enforce verified current merged PRE_LIVE allowlist and actual assertion outcomes. Rebind current source, build, manifest, fixture and executable identities, preserve historical stock. Explicit model/fixture environment isolation, no live loading; include upstream codec/GR/MoE/FP8 tests in merged suite.
- **PASS:** All applicable merged model-free assertions executed under exact verified identities, no missing/extra/skip/fail/blocked required case; final cases explicitly deferred. Historical diagnostic runs not current qualification.
- **FAIL:** Real model path reachable, mixed executable launches live case, silent skip or missing synthetic test.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### QA01-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** Run with valid synthetic fixture paths, missing paths and malformed synthetic fixtures; list CTest labels and check expected test IDs. Real model-backed fixture assertions are FINAL-LIVE.
- **PASS:** Missing required fixture produces visible skip/BLOCKED or nonzero in qualification mode; malformed fixture fails; valid fixture assertions execute; seven original suites remain registered.
- **FAIL:** Silent success without assertions, unversioned fixture, or removed suite.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### QA01-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Run all seven suites plus new tests with real fixtures on SM89; collect per-test assertions and sanitizer smoke results.
- **PASS:** All applicable mandatory assertions executed and pass; zero unexpected skips, CUDA/sanitizer errors.
- **FAIL:** Any mandatory fixture skipped or failed, unexplained sanitizer finding.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## QA02 — Build repeatable benchmark and allocation telemetry

### QA02-V00

- **Phase:** PRE-LIVE. Model-free synthetic or mocked inputs only.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Verify model-free telemetry incl actual device/architecture and path, embedding and DFlash selector placement/pinned bytes, explicit spec and selected drafter identity, token/timing/routing counters. Build bench/profile; repair unsafe profiler default and add verified help before invocation, no runtime load.
- **PASS:** Counter totals and phase peaks match synthetic events exactly; binaries build; no live runtime/model start; overhead of real inference remains deferred.
- **FAIL:** Incorrect counters or model load before freeze.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### QA02-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** Feed synthetic known samples, missing counters, mismatched revisions/configs and zero accepted tokens to comparison script.
- **PASS:** Correct medians/p95/ratios and deterministic bootstrap result; invalid or mismatched comparison rejected with reason; no divide by zero.
- **FAIL:** Incorrect metrics, incomparable runs combined, missing metadata ignored.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### QA02-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Collect two repeated 4090 baseline runs with telemetry off/on, then an instrumented trace; reconcile accepted tokens and allocation totals.
- **PASS:** Counters match emitted accepted tokens exactly; sampling phase peaks and placement recorded; instrumentation overhead <=2% median throughput or disabled in timed runs; raw trace readable.
- **FAIL:** Incorrect token count, unexplained allocation discrepancy, or profiling overhead contaminates benchmark.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## QA03 — Qualify corrected 4090 reference in final live phase

### QA03-V01

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** After QA04 and T00-V02 disposition, run corrected merged control with all experimental candidates disabled in validation.md. 32K/64K/128K/256K; include upstream 64K k8v8/chunk2048, 128K k8v4/chunk2048 and 256K k8v8/chunk512 comparisons as admitted. Explicit no-spec/MTP/DFlash selection, requested/resolved embedding and selector codebooks, loop depth 1 and targeted depth 2/3 offload/full-GPU, vision on/off; record infeasible cases as expected rejections. Inherited GR/MoE baseline measurement can satisfy corresponding E03/E06 final cases if exact scope/metrics/identity bound. Upstream numbers external only.
- **PASS:** Every admitted mandatory case passes correctness, memory and repeatability gates; infeasible cases rejected early with ledger; F01/F02 GPU reproducers now pass; no unqualified profile silently advertised.
- **FAIL:** Any incorrect output, OOM after admission, missing mandatory case, or unrecorded placement.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### QA03-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Produce 5 paired/repeated reference samples per eligible workload and publish raw evidence; run 30-minute mixed workload soak.
- **PASS:** No unexplained resets, hangs, CUDA failures or leaks; steady device/pinned allocation growth <=16 MiB after warmup; stable baseline recorded per OS/device.
- **FAIL:** Unstable baseline, absent hardware, or leaks; absent hardware is BLOCKED.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).


## QA04 — Integrated implementation and build freeze (no model loading)

### QA04-V01

- **Phase:** PRE-LIVE.
- **Environment:** host/build and synthetic GPU, native Windows and Linux for selected supported targets.
- **Procedure / input:** Record signed-off scope manifest of all substantive required and selected experimental/optional stories, child variants, dependency closure, platform targets and explicit out-of-scope decisions. Compile/link integrated release/dev CLI, server, bench, profile and test binaries, plus corrected-control binaries and each selected candidate variant/flag combination. Reuse the already verified historical stock artifact identity or reconstruct only if needed on its originally supported platform; no stock Windows backport or gratuitous repeat build. Require QA01-MERGE and QA01 child acceptance, independently bound merged source/artifact and candidate manifest. No mandatory replacement kernel for inherited source paths; verify inherited regressions and all selected residual candidates. Confirm selected architecture and build artifact hashes. Run only PRE-LIVE allowlist, synthetic kernel/graph and host tests including focused sanitizer tests; ensure checkpoint/drafter/adapter/vision/audio model paths unavailable and no model load occurs. Do not use an unrestricted CTest command.
- **PASS:** All in-scope implementation is code-reviewed and build-verified, every applicable PRE-LIVE test PASS, no build errors or unsupported required skips, all artifacts/hashes/flags frozen, no model loader invoked. No pending substantive changes, no unresolved correctness defect. Explicit approved scope exclusions only; deferred live evidence is expected.
- **FAIL:** Any pending in-scope implementation, unresolved dependency, failed/unrun required PRE-LIVE case, unverified artifact, ambiguous live test classification, or real model load/inference before freeze. Missing required build tool/GPU for synthetic test = BLOCKED.
- **Evidence:** scope manifest, per-story build-ready status, reviewed commits, dependency closure, complete build logs, binaries/hashes, test allowlist/denylist and raw results, artifact/control/candidate flags, platform matrix.

### QA04-V02

- **Phase:** PRE-LIVE.
- **Environment:** host/review.
- **Procedure / input:** Audit each FINAL-LIVE test ID against the frozen build and qualification manifest; ensure all actual model loading, inference, real model-backed smoke, end-to-end benchmarks, quality and soak tests are scheduled after QA04. Prepare separately pinned historical stock and merged candidate manifests, exact model/drafter/adapter/fixture revisions, commands, prompts, reference flags, candidate isolation and acceptance criteria without loading any models; include newly pinned DFlash2 metadata, actual explicit feature/placement and profile selections. Check that no pre-live implementation dependency waits on live PASS and no selected variant requires new code after freeze.
- **PASS:** Complete live register, every applicable test assigned to frozen artifact and platform, no missing or duplicated test ID, no dependency on a final-live decision for pre-live work, all in-scope stories BUILD VERIFIED or explicitly non-implementation final qualification stories; QA04 signoff recorded before first actual model load.
- **FAIL:** A live test scheduled before gate, missing test/candidate or artifact, live dependency cycle, unapproved omitted substantive task, or pending build verification.
- **Evidence:** reviewed freeze signoff, scope register, test queue and planned run manifest; PASS opens final live phase only.
