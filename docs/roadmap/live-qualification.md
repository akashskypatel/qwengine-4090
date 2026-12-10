# Final live qualification — implementation and build verification first

[Roadmap](README.md) | [Execution](execution.md) | [Backlog](backlog.md) | [Validation](validation.md) | [QA04 gate](epics/01-foundation.md#qa04)

**No actual model loading or inference is permitted until the entire selected substantive implementation scope and build verification have completed.** All 51 FINAL-LIVE specifications below are deliberately scheduled at the end of the project. All 69 PRE-LIVE checks, including synthetic CUDA tests, and all selected implementation/build work happen first. This is scheduling, not a waiver of correctness or performance acceptance. No live test has been run.

## Freeze entry checklist (QA04)

- [ ] [QA01-MERGE](../reviews/UPSTREAM-4090-next-handoff.md) and all remaining QA01 children independently accepted on merged source. Original stock and merged candidate runtime-manifest and artifacts pinned separately; candidate DFlash2 metadata resolved. All merged model-free regressions (including new codec tests) executed. Upstream measured results are external, not qualification.

- [ ] Maintainer-reviewed scope manifest contains all required T/QA implementation, native Windows W01–W05, selected E-series candidates and every selected optional/child task; explicit approved exclusions with reason, no pending substantive work.
- [ ] Every scoped implementation is BUILD VERIFIED: reviewed commits, successful compile/link of selected release/dev CLI/server/bench/profile/tests and all candidate/control artifacts (stock only on its originally supported OS), applicable PRE-LIVE checks PASS, synthetic kernel/graph/sanitizer checks complete.
- [ ] QA01 allowlist and fail-closed guards verified; no real target checkpoint/drafter/adapter/vision/audio model runtime load, real service start or generation occurred before gate. Real files may be prepared/checksummed offline only.
- [ ] Artifact hashes, revisions, platform/driver/toolchain, flags, checkpoint/drafter/adapter/fixture hashes, test manifest and rollback/control paths pinned. All selected variants are prebuilt and selectable; no additional implementation needed to run any eligible case.
- [ ] QA04-V01 and QA04-V02 PASS, reviewer signoff and unique freeze ID recorded. If a pre-live test cannot execute, gate is BLOCKED until applicable evidence obtained or explicit approved scope change (never silently skipped).

Only then may the first live checkpoint be loaded. A safe stock reference on its originally supported OS (no stock Windows backport required), corrected baseline, real model quality checks, real API/server smoke, E2E benchmarks, model-backed profiling and soak tests are all part of this final window. No need to run a real model to unblock an implementation dependency.

## Deferred test register

All IDs retain their phase and linked current procedure/environment/PASS/FAIL criteria; superseded implementation assumptions removed per rebaseline. Inherited E03/E06 baseline measurements may reuse exact bound QA03 evidence; extra variant A/B only if selected before freeze. Initial disposition: **DEFERRED-LIVE**. Optional scope is explicit; do not run an unselected feature or claim that its deferred test passed. Schedule L1–L5 only after QA04. Use the same freeze ID across the window and record actual execution order.

### L1 — Safe reference and harness checks

After QA04, run the safe stock smoke (never known-invalid looped offload on stock); run remaining real fixture and telemetry checks on corrected control. Establish valid reference instrumentation; record any unsafe stock scope exclusion.

| Story | FINAL-LIVE test IDs | Initial disposition |
| --- | --- | --- |
| [T00](epics/01-foundation.md#t00) | [T00-V02](tests/01-foundation.md#t00-v02) | DEFERRED-LIVE |
| [QA01](epics/01-foundation.md#qa01) | [QA01-V02](tests/01-foundation.md#qa01-v02) | DEFERRED-LIVE |
| [QA02](epics/01-foundation.md#qa02) | [QA02-V02](tests/01-foundation.md#qa02-v02) | DEFERRED-LIVE |

### L2 — Corrected control and mandatory regressions

Run all deferred required remediation tests on corrected control, then QA03 reference matrix and soak. Complete required corrected baseline before A/B decisions. Any required failure needing code stops the live window.

| Story | FINAL-LIVE test IDs | Initial disposition |
| --- | --- | --- |
| [T01](epics/02-correctness.md#t01) | [T01-V03](tests/02-correctness.md#t01-v03) | DEFERRED-LIVE |
| [T04](epics/03-memory.md#t04) | [T04-V02](tests/03-memory.md#t04-v02) | DEFERRED-LIVE |
| [T05](epics/03-memory.md#t05) | [T05-V02](tests/03-memory.md#t05-v02) | DEFERRED-LIVE |
| [T06](epics/03-memory.md#t06) | [T06-V02](tests/03-memory.md#t06-v02) | DEFERRED-LIVE |
| [T07](epics/03-memory.md#t07) | [T07-V02](tests/03-memory.md#t07-v02) | DEFERRED-LIVE |
| [T08](epics/03-memory.md#t08) | [T08-V02](tests/03-memory.md#t08-v02) | DEFERRED-LIVE |
| [T09](epics/04-deployment.md#t09) | [T09-V02](tests/04-deployment.md#t09-v02) | DEFERRED-LIVE |
| [T10](epics/04-deployment.md#t10) | [T10-V02](tests/04-deployment.md#t10-v02) | DEFERRED-LIVE |
| [QA03](epics/01-foundation.md#qa03) | [QA03-V01](tests/01-foundation.md#qa03-v01), [QA03-V02](tests/01-foundation.md#qa03-v02) | DEFERRED-LIVE |

### L3 — Native platform qualification and selected deployment/media tests

Native Windows intended scope: load and run only frozen native artifacts, execute W01–W06 applicable real tests; qualify separate Linux/WSL and optional media paths only if in manifest. DEP02 A/B may be run with L4 after control available.

| Story | FINAL-LIVE test IDs | Initial disposition |
| --- | --- | --- |
| [W01](epics/08-windows.md#w01) | [W01-V02](tests/08-windows.md#w01-v02) | DEFERRED-LIVE |
| [W02](epics/08-windows.md#w02) | [W02-V02](tests/08-windows.md#w02-v02) | DEFERRED-LIVE |
| [W04](epics/08-windows.md#w04) | [W04-V02](tests/08-windows.md#w04-v02) | DEFERRED-LIVE |
| [W05](epics/08-windows.md#w05) | [W05-V02](tests/08-windows.md#w05-v02) | DEFERRED-LIVE |
| [W06](epics/08-windows.md#w06) | [W06-V01](tests/08-windows.md#w06-v01), [W06-V02](tests/08-windows.md#w06-v02) | DEFERRED-LIVE |
| [DEP02](epics/04-deployment.md#dep02) | [DEP02-V02](tests/04-deployment.md#dep02-v02) | DEFERRED-LIVE |
| [DEP03](epics/04-deployment.md#dep03) | [DEP03-V02](tests/04-deployment.md#dep03-v02) | DEFERRED-LIVE |
| [MM01](epics/07-multimodal.md#mm01) | [MM01-V02](tests/07-multimodal.md#mm01-v02) | DEFERRED-LIVE |

### L4 — Frozen candidate performance/quality decisions

Evaluate only build-verified opt-in candidates against frozen corrected control, keep each independent and record ACCEPTED/REJECTED/DEFERRED. No new implementation. A04-V02 applies only if all batching implementation children were included and built before QA04; otherwise explicitly deferred/out of scope.

| Story | FINAL-LIVE test IDs | Initial disposition |
| --- | --- | --- |
| [E01](epics/03-memory.md#e01) | [E01-V02](tests/03-memory.md#e01-v02) | DEFERRED-LIVE |
| [E13](epics/03-memory.md#e13) | [E13-V02](tests/03-memory.md#e13-v02) | DEFERRED-LIVE |
| [E02A](epics/06-speculation.md#e02a) | [E02A-V02](tests/06-speculation.md#e02a-v02) | DEFERRED-LIVE |
| [E02B](epics/06-speculation.md#e02b) | [E02B-V01](tests/06-speculation.md#e02b-v01), [E02B-V02](tests/06-speculation.md#e02b-v02) | DEFERRED-LIVE |
| [E03](epics/05-kernels.md#e03) | [E03-V02](tests/05-kernels.md#e03-v02) | DEFERRED-LIVE |
| [E04](epics/05-kernels.md#e04) | [E04-V02](tests/05-kernels.md#e04-v02) | DEFERRED-LIVE |
| [E05](epics/05-kernels.md#e05) | [E05-V02](tests/05-kernels.md#e05-v02) | DEFERRED-LIVE |
| [E06A](epics/05-kernels.md#e06a) | [E06A-V02](tests/05-kernels.md#e06a-v02) | DEFERRED-LIVE |
| [E06B](epics/05-kernels.md#e06b) | [E06B-V02](tests/05-kernels.md#e06b-v02) | DEFERRED-LIVE |
| [E07](epics/05-kernels.md#e07) | [E07-V02](tests/05-kernels.md#e07-v02) | DEFERRED-LIVE |
| [E08](epics/05-kernels.md#e08) | [E08-V02](tests/05-kernels.md#e08-v02) | DEFERRED-LIVE |
| [E09](epics/05-kernels.md#e09) | [E09-V02](tests/05-kernels.md#e09-v02) | DEFERRED-LIVE |
| [E10B](epics/05-kernels.md#e10b) | [E10B-V01](tests/05-kernels.md#e10b-v01), [E10B-V02](tests/05-kernels.md#e10b-v02) | DEFERRED-LIVE |
| [E11A](epics/06-speculation.md#e11a) | [E11A-V02](tests/06-speculation.md#e11a-v02) | DEFERRED-LIVE |
| [E11B](epics/06-speculation.md#e11b) | [E11B-V02](tests/06-speculation.md#e11b-v02) | DEFERRED-LIVE |
| [E14](epics/05-kernels.md#e14) | [E14-V02](tests/05-kernels.md#e14-v02) | DEFERRED-LIVE |
| [MM02](epics/07-multimodal.md#mm02) | [MM02-V01](tests/07-multimodal.md#mm02-v01), [MM02-V02](tests/07-multimodal.md#mm02-v02) | DEFERRED-LIVE |
| [MM03](epics/07-multimodal.md#mm03) | [MM03-V01](tests/07-multimodal.md#mm03-v01), [MM03-V02](tests/07-multimodal.md#mm03-v02) | DEFERRED-LIVE |
| [A01](epics/09-release.md#a01) | [A01-V02](tests/09-release.md#a01-v02) | DEFERRED-LIVE |
| [A02](epics/09-release.md#a02) | [A02-V01](tests/09-release.md#a02-v01), [A02-V02](tests/09-release.md#a02-v02) | DEFERRED-LIVE |
| [A03](epics/09-release.md#a03) | [A03-V02](tests/09-release.md#a03-v02) | DEFERRED-LIVE |
| [A04](epics/09-release.md#a04) | [A04-V02](tests/09-release.md#a04-v02) | DEFERRED-LIVE |

### L5 — Final integrated release

After disposition of every selected live case and applicable platform gate, choose already-built flags/configuration, rerun integrated selected profile and document exact results. No new substantive code or unsupported claims.

| Story | FINAL-LIVE test IDs | Initial disposition |
| --- | --- | --- |
| [E12](epics/09-release.md#e12) | [E12-V01](tests/09-release.md#e12-v01), [E12-V02](tests/09-release.md#e12-v02) | DEFERRED-LIVE |

**Register integrity:** 51 unique final-live test IDs, all mapped to their original domain procedures. Tasks with only PRE-LIVE cases remain in the build register and do not require a real model test solely to close their local contract; final integrated regression still applies.

## Qualification and interruption rules

1. Run final correctness tests before performance decisions; stock unsafe cases are not executed, document approved scope exclusion or BLOCKED with reason. Use corrected merged control (all experimental candidate flags off; explicit actual spec/drafter, embedding/codebook placement) for QA03 and comparable A/B. Record upstream comparison profiles only if admitted and all performance figures as external until measured locally. For an eligible missing model, fixture, native GPU or tool record BLOCKED; it never constitutes pass.
2. Record actual command, test ID, artifact/hash, platform, flags, seeds, phase, expected/observed results and raw logs against QA04 freeze ID. Use C-EXACT/C-NUM/C-DIST/C-MEM/C-SAFE/C-QUALITY/C-PERF as applicable. A synthetic result is not evidence of actual-model inference behavior.
3. If a failure needs substantive code changes, stop the live window. Record FAIL, reopen the affected implementation(s), rebuild and rerun impacted PRE-LIVE tests, then repeat QA04 and requalify impacted live results on the new frozen build. Do not continue live testing against unfrozen or mixed binaries. An optional failed variant may be disabled/rejected without code changes and the frozen control retained.
4. E12 may select already-built options and update documentation/configuration defaults only, then execute final integrated re-run. Any artifact-changing implementation work requires re-freeze. No release until all applicable required final tests and platform gates pass; no claimed improvement without measured acceptance.

## Freeze manifest fields (planned)

```yaml
freeze_id: <unique id>
scope: <release platforms, profiles, selected optional/candidate/child stories>
approved_exclusions: []
implementation_status_by_story: {}
reviewed_source_commits: []
artifacts: []
pre_live_results: []
final_live_test_ids: []
model_and_fixture_revisions: []
pre_live_model_load_count: 0
qa04_v01: NOT_RUN
qa04_v02: NOT_RUN
reviewer_signoff: null
live_window: CLOSED
```

No final live test execution is authorized by this document alone; QA04 PASS/signoff must be recorded first.
