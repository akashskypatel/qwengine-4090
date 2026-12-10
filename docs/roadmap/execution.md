# Execution — implementation and functional testing

[Roadmap](README.md) | [Backlog](backlog.md) | [Validation](validation.md) | [Functional-test scope](../reviews/FUNCTIONAL-TEST-SCOPE.md)

## Non-negotiable rule

Do not load any actual model, target checkpoint, drafter, adapter, vision/audio model, real model-backed server or run inference/benchmark/quality/soak before QA04. Before then use normal builds, actual host tests, independent synthetic fixtures and standalone CUDA kernels/graphs. No unrestricted CTest before QA04; explicitly select proven model-free functional tests. Never run unsafe stock profiler no-args.

## Order

| Stage | Work | Completion |
| --- | --- | --- |
| 0 | QA01 merged regression, QA02 benchmark/profiler | SM89 build and substantive model-free tests; no B1-R02/B2/C-C procedural work |
| 1 | T01/T02/T03; T04/T05 in parallel | Production staging/cache/launch and exact metadata/allocation contracts |
| 2 | T06 then T07/T08 | Actual admission, vision capacity, host registration and cleanup |
| 3 | T09/T10 and native Windows W01–W05; selected DEP/MM/A | Actual device/installer/platform functionality; no live models |
| 4 | Selected E candidates | Functional parity/safety and synthetic profiling; existing upstream controls, optional variants only if justified |
| 5 | QA04 | All selected substantive implementation finished, built and applicable model-free functional tests pass. Explicit maintainer/reviewer authorization to open FINAL-LIVE. No standalone QA04 tests, manifest verifier, token or cryptographic trust chain. |
| 6 | FINAL-LIVE: QA03, applicable T/QA/E/W/DEP/MM/A, W06 and E12 | Actual correct model outputs, capacity/soak, quality/performance and supported integrated defaults |

Backlog dependencies govern implementation. T00 is historical and A04 deferred design; neither requires new tests. Required T/QA and native Windows implementation remain in scope; selected E/optional features finish before QA04. No live PASS is a prerequisite for implementing a variant. One independently reviewable production change at a time; no unrelated refactors or speculative test-framework projects. Candidate not promoted without actual evidence.

## Working practice

Use existing CMake/CTest and direct executable/subcase commands. Keep the seven functional suites, independent loop/MRoPE references and relevant invalid-input tests. Disable/remove procedural selftests from required execution; use developer-only tools at discretion. Default mixed suites cannot load real model artifacts even with contaminated environment. Explicit selected FINAL-LIVE subcase plus deliberate authorization after QA04 and valid required inputs executes the real test; no mock substitution or false pass. Do not develop an independent authorization authority, immutable plan export or mandatory hash/registry/ledger checks. Actual assertion errors and missing required input are nonpassing.

Normal review concerns actual source/design/functionality. Record commit, test command/config, actual output/error/metrics and concise disposition once; no prescribed manifest schema, artifact attestation, evidence folder hierarchy, assertion-count floor, signature or multiple proofs of the same result. Put detailed substantive findings/handoff under docs/reviews and update backlog. Keep earlier evidence but do not rerun it solely to satisfy procedure.

**BUILD VERIFIED** = scoped code built and applicable functional PRE-LIVE cases pass. **DONE/ACCEPTED** = applicable real-model cases also pass after QA04. Optional no-benefit candidate = REJECTED; retain control. Required functional test unable to run = BLOCKED, not pass. FINAL-LIVE remains DEFERRED-LIVE until gate. Do not skip mandatory functionality or hide real failures. Reuse equivalent actual test results; only rerun impacted functional tests after changes.

If any live failure needs substantive code change, stop live testing, fix affected implementation, rebuild, run relevant model-free regression, then explicitly reopen QA04. Requalify affected live behavior. No new substantive work while live phase is open.
