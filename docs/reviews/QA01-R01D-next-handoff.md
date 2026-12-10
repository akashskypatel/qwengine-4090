# QA01 — implementation handoff after R01D review

> **Historical — superseded for active scope.** [Functional-only scope](FUNCTIONAL-TEST-SCOPE.md) and [current handoff](FUNCTIONAL-TEST-next-handoff.md) are authoritative. Procedural tests/child turn requirements below are retired, not active blockers. Substantive source findings preserved in current epics and carry-forward.

**Reviewed HEAD:** `8eea58c62006e2ea19ab10468e47c68c1fd397a9`. **Production repair:** `66188a067d1a83445623a3c2ed89205c230d909b` accepted. Fetch origin and use current working branch HEAD. [Review](QA01-R01D-review.md); [R01B review](QA01-R01B-review.md); [prior B-R02/C-08 handoff](QA01-R01B-next-handoff.md); [original C-01..C-07 criteria](QA01-next-handoff.md); [carry-forward](carry-forward.md). T00 BUILD VERIFIED, QA01 IN REVIEW, QA04 CLOSED. No real model loading/inference, even for diagnostics. One bounded implementation turn at a time. Do not reimplement accepted reduction/alias fix, redo stock builds, or rerun unsafe historical R01D script.

## NEXT_TURN: QA01-R01B-R02

Owner: Implementation Agent. Code + model-free build/test only. Implement exactly [B2-01..B2-04](QA01-R01B-next-handoff.md#following-turn-qa01-r01b-r02--bounded-fixture-and-mock-separation). All requirements remain:
- Checked signed delta and grid products, mandatory six-case oracle signatures, canonical metadata and exact valid coverage.
- Bounded host-only legacy golden parser: checked positive/merge-aligned grid and counts, patch/merge equality, header/payload lengths and cap, finite values before GPU/loader, synthetic format-positive and malformed fixtures.
- Shared validated fixture boundary with distinct PRE_LIVE mock identity; real FINAL_LIVE entry refuses mock contamination; no real loader for mock, malformed input or invalid options.
- Compile affected targets, rerun prior six-case synthetic MRoPE/embedding and new host parser/mock tests, retain actual evidence. No actual encoder weights. Return for independent review.

Do not touch loop production code or general qualification runner beyond minimal fixture/mock registration necessary for B-R02. Do not silently waive B2 test or use real checkpoint to prove mock. Carry forward D source fix; no need to repeat 400 trials unless actual relevant kernel change or evidence is invalidated.

## Subsequent: QA01-R01C — strict qualification integrity

Execute existing C-01..C-07 and C-08 from the two prior handoffs; all outstanding A-03/A-04/A-05 and R05..R07 remain. Add C-09 below (D-C01..03). This is tooling/verification scope; do not expand into loop kernel or real inference work. If necessary split C into registry/dispatch and provenance/runner children with explicit dependencies and independent review before consolidated QA01.

| Test | Procedure | PASS | FAIL |
| --- | --- | --- | --- |
| C-09a | Model-free mock subprocess tests of negative adapter dispatch with contaminated parent env (allow and artifact both set, plus other model/fixture/mock vars). Explicit refused/missing case and approved pre-live selection; source historical script preserved with warning, corrected successor or strict runner. | All real artifact env scrubbed before child, negative fixture/path explicit, exact rc 1/2 and zero actual loader calls; no actual model access. | Inherited allow/path reaches real branch, wrong rc, log marker alone, unexpected loader. |
| C-09b | Bind loop oracle_negative and all actual pre-live subcases to expected registry; genuinely host-only dispatch test with actual injected callback/selection and exact outcomes, replace expect_rc=any; separately execute loop GPU tests with finite oracle assertions. | Exact required inventory and selected IDs; no real loader reachable in default contaminated selection; all eligible cases executed/pass, no skipped/ignored loop error. | Missing oracle_negative, math-only test substituted for dispatch, arbitrary rc or false green, real artifact access. |
| C-09c | Test repetition/qualification verdict on synthetic child processes or fixtures: wrong dispatch rc, failed build/copy/hash/source restore, missing/duplicate/stale trial, fixed nonzero, n<100 or invalid concurrency, timeout, stock failure vs fixed failure, sanitizer reported errors/nonzero/unsupported. | Nonpassing required results produce nonzero, complete unique results and artifact identities, correct isolation of intentionally failing stock control, safe cleanup; sanitizer unsupported/timeout distinct from clean; if tool available use explicit error-exitcode and focused workspace/mixer tests. | Completion token or exit 0 on any required failure, unverified source/artifact, arbitrary missing trial or sanitizer hazards accepted. |

Do not re-run original evidence script until isolation and failure handling fixed. Existing 400 historical trials remain accepted for their recorded purpose; test negative runner paths with mocks, not repeated actual model or excessive builds. Retain historical evidence and exact statuses.

## Consolidated QA01

After independently accepted B-R02 and C, run strict complete PRE-LIVE qualification on exact current build, all required cases including loop and oracle_negative, all inherited follow-ups closed, no unexplained failures, omitted assertion or unexpected skip. T00 reference reuse only if verified approved unchanged; sanitizer status explicitly reported; where supported run focused synthetic memcheck/racecheck/synccheck. D production correctness accepted; no new D repair required unless regression. QA01-V00/V01 only PASS after consolidated evidence. QA01-V02/T00-V02 remain DEFERRED-LIVE. Update backlog and commit evidence, return for independent review. Keep QA04 closed.
