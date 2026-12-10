# Execution, dependency gates and Agile workflow

[Roadmap](README.md) | [Backlog](backlog.md) | [Validation](validation.md) | [Final live qualification](live-qualification.md)

## Non-negotiable sequencing: implementation first, live inference last

**Do not load an actual model (target, drafter, loop adapter, vision/audio model), start a real model-backed server, run generation, full-model smoke tests, real-model fixture tests, end-to-end benchmarks, model-backed profiling or quality/soak tests until QA04 passes.** This restriction includes baseline and stock-reference runs. Hardware access alone does not authorize live inference. Before QA04, permitted verification is source/contract review, configure/compile/link, artifact inspection, mock services, synthetic fixtures/tensors and standalone synthetic CUDA kernels/graphs/profiling. Offline checkpoint metadata, file checksums and fixture preparation without inference runtime loading are allowed. Never run unrestricted CTest or a mixed suite's model-loading subcase before the gate. When in doubt classify the case FINAL-LIVE.

## Milestones / waves (dependency-driven, not sprint dates)

| Gate | Stories / work | Exit criteria |
| --- | --- | --- |
| G0 Pinned reference, merged integration and model-free harness | T00 historical; QA01-MERGE then B1-R02/B2/C-C/consolidation; QA02 (PRE-LIVE only) | New merged source/build/manifest IDs, complete model-free synthetic tests including new upstream codecs; historical reference preserved; no model run. |
| G1 Correctness implementation | T01/T02; T03 inherited launch verification; parallel T04/T05 | Residual fixes, exact host/GPU contracts, build and sanitizer evidence; no duplicate PDL implementation. |
| G2 Admission implementation | T06 after T02/T04/T05, then T07/T08 | Ledger, vision admission and host contract integrated; synthetic budget/registration/layout tests and builds pass. |
| G3 Deployment and portability (parallel) | T09 inherited bootstrap/toolkit verification, T10 residual selected-device consistency; W01–W05; selected DEP/MM/A | Correct actual fork/device, build-verified native platform; mocked/offline installer tests only. |
| G4 All selected optimization implementations | E01, E13, E02A/B, E03–E09, E10A/B, E11A/B, E14; selected additional candidates | Verify inherited E01/E03/E06 paths first; no compulsory replacement variant where upstream supplies it. Stage only justified selected residual candidates with model-free correctness, unchanged merged controls and synthetic evidence. No final promotion. |
| G5 **QA04 — implementation/build freeze** | All substantive in-scope stories including child stories BUILD VERIFIED | Scope manifest complete, all selected implementations reviewed and integrated, applicable stock and all scoped control/candidate artifacts built, applicable PRE-LIVE tests PASS, architecture/toolchain/flags/hashes frozen, final live queue ready. No model has been loaded. This is the sole gate opening FINAL-LIVE. |
| G6 **FINAL-LIVE — all actual model testing** | Deferred T/QA/W/DEP/MM/A/E tests; QA03 corrected reference; W06 native Windows; E12 release closeout | Safe stock smoke, corrected live control, regression/feature qualification, frozen candidate A/B/quality, native Windows matrix, integrated selected-profile re-run and release decision. Run only after QA04. No substantive implementation in this window. |

Dependencies in backlog.md are normative. Before QA04, dependencies on implementation stories require BUILD VERIFIED, not DONE/ACCEPTED. The old QA03 live-before-experiments dependency is removed. T00/QA01/QA02 live tests do not prevent downstream implementation. G5 requires the default full substantive scope listed under QA04: T00–T10, QA01 (including QA01-MERGE and all children)/QA02, W01–W05 and E-series requirements except E12. For E03/E06 and other inherited features, verified no-change baseline satisfies inherited implementation portion; any additional variant is explicitly justified/selected before freeze, not mandatory merely because pre-merge proposal existed. Add selected DEP/MM/A stories and all scoped child variants to the signed-off manifest. Deferred/optional work may be excluded only explicitly before freeze with owner/reason; no required correctness, selected platform build or selected candidate omitted. All substantive work selected for this release, including native Windows, precedes G6. A separately approved Linux-only scope is not evidence of Windows support. The audited stock source need not be ported to native Windows merely to establish a reference: build it only on its supported OS, document any approved stock-only scope exclusion, and use the corrected native control for same-platform A/B.

Use one bounded change per story. Candidate implementations remain off by default and selectable individually; keep an identical corrected control. E06B can be built against both up variants without live acceptance, E02B builds against E02A, E10B against E10A. No full-model profiling to select implementation tasks before G5; synthetic measurements and review select candidate variants, final live measurements decide which to ship. If a candidate cannot be justified without a live profile, implement a safe opt-in candidate before freeze or explicitly exclude it from this release scope. Never add a new kernel/feature mid-live-window.

## Status contract

- Implementation: NOT STARTED / READY / IN PROGRESS / IN REVIEW / BLOCKED / **BUILD VERIFIED**. BUILD VERIFIED means implementation, review, applicable builds and all PRE-LIVE tests complete; it is not live qualification.
- Required story final: DONE only after its applicable FINAL-LIVE tests PASS and shared final gates pass. Stories with no live test may be BUILD VERIFIED and receive DONE at closeout. Missing eligible hardware or fixtures = BLOCKED, not waived.
- Experiment final: ACCEPTED / REJECTED / DEFERRED; during implementation use BUILD VERIFIED for staged candidate, not ACCEPTED. Rejection is a valid decision; retain corrected control. Correctness failure on required path blocks release.
- Test: NOT RUN / PASS / FAIL / BLOCKED / N/A; **DEFERRED-LIVE** is an intentional scheduling state for all FINAL-LIVE IDs before QA04, not FAIL/BLOCKED and not PASS. N/A needs approved scope justification; absent environment at eligible execution is BLOCKED.
- QA04: PASS only after QA04-V01/V02 and complete scope closure; no live inference until its explicit signoff. QA03, W06, E12 are final qualification only.
- One story = independently testable change; split larger work into child IDs before coding, with explicit deps/test IDs. No unrelated refactors, no combining up/down, GDN/MoE slices, A8 repair/performance, vision residency/attention, or Windows file/host/CPU/process/build.

## Durable technical review and carry-forward requirements

All independent review reports and implementation-agent handoffs must be committed under [docs/reviews](../reviews/README.md) on the working branch. Before each story, read its epic, linked tests, applicable prior findings and [carry-forward register](../reviews/carry-forward.md). Review records name reviewed SHA, source lines, actual evidence, disposition, severity, owner story, specific positive/negative edge tests and closure criteria. Keep each implementation turn narrow; do not silently defer an in-scope finding or repeat rejected fixes. Preserve prior reports and failures; add a superseding review with explicit closure evidence. Review approval is not live qualification.

Every story's required edge cases are part of its acceptance contract. The implementation agent must implement and execute the applicable PRE-LIVE subcases against production code, not copied arithmetic or markers alone; any actual model-dependent tests remain DEFERRED-LIVE. Any in-scope unaddressed finding, unexplained intermittent numerical failure, missing fixture/assertion, artifact drift or unapproved test exclusion blocks BUILD VERIFIED. Child reviews must close before the parent is accepted; record approved scope exclusions separately. A failure can be attributed to environment only by controlled reproduction isolating the cause; never select a passing run over a failing repetition.

Current QA01 gate: working HEAD rebaselined at merged 0b9b3d4322f37c30a1ed979563d4670958eb2c56; QA01-MERGE NEXT (U-01..04), then B1-R02 B1R2-01..04, B2 strict outcomes/freeze, C-C and consolidated QA01. T00 stock historical BUILD VERIFIED; accepted child source repairs retained, candidate evidence/identity renewed. Verify actual historical stock manifest independently of new merged candidate manifest (added DFlash2), no model weights. [Rebaseline](../reviews/UPSTREAM-4090-rebaseline.md) and [next handoff](../reviews/UPSTREAM-4090-next-handoff.md). QA01 IN REVIEW, QA04 CLOSED; no unsafe historical D script reuse. Each child independently reviewed.

## Definition of ready / build verified / done

Ready: pinned input revision, owner/role, implementation dependency closure, scope/paths, test inputs and expected assertions; phase labels explicit. Build verified: code reviewed, compile/link all applicable targets, every applicable PRE-LIVE test PASS, clean synthetic safety checks, frozen opt-in/control flags, model-free logs/artifact hashes, rollback available. No need for live model results to proceed to dependent implementation. Done/accepted: after QA04, every applicable final live test and shared final regression gate passes, evidence linked, docs/defaults match measured qualified scope. Record status and evidence in backlog.md.

## Failure and re-freeze rule

A FINAL-LIVE failure is never justification for opportunistic implementation while continuing other live tests. Required correctness, capacity, build or inference failure needing code changes closes the live window immediately. Record FAIL, revert/disable optional candidate where appropriate, return affected tasks to implementation, update impacted scope and tests, rebuild/re-run applicable PRE-LIVE checks, repeat QA04 signoff, then resume final live tests on newly frozen artifacts. Invalidate prior evidence affected by changed code/config/artifacts. Only selection among already-built options, evidence collection, and release documentation/default configuration selection are permitted in the live phase; changed defaults require final integrated rerun. No substantive implementation after final qualification without another complete build freeze.

## Work item evidence template

```yaml
task_id: T01
implementation_status: BUILD_VERIFIED
final_disposition: PENDING_FINAL_LIVE
baseline_commit: <sha>
candidate_commit: <sha>
scope_manifest: <path>
artifact_sha256: <sha>
depends_on: []
tests:
  - id: T01-V01
    phase: PRE-LIVE
    result: PASS
    evidence: <path>
  - id: T01-V03
    phase: FINAL-LIVE
    result: DEFERRED-LIVE
    evidence: null
qa04_freeze_id: null
platform: <native-linux|native-windows|wsl|host-only>
rollback: <commit/flag>
reviewer: <reviewer>
```

Commit evidence paths or link immutable artifacts (avoid checkpoint weights, secrets, oversized traces). Record what was and was not tested; rebaseline when driver/toolkit, model, adapter, clocks, policy or OS changes. An independent reviewer checks implementation, build and test evidence. No dates/assignees prescribed.
