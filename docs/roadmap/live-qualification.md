# Final live functional tests

[Roadmap](README.md) | [Execution](execution.md) | [Backlog](backlog.md) | [Validation](validation.md)

**All actual model loading and inference are deferred until QA04.** 50 model-free functional specifications and all selected implementation/build work occur before the gate. QA04 opens only when that substantive work is complete and explicitly approved. No procedural gate tests or special freeze manifest, token or cryptographic machinery. 48 final-live specifications remain; selected optional cases only. No actual live testing has been performed by this review.

## Live work

Use corrected merged control, real required inputs and actual outputs/measurements. One run may satisfy several test IDs if same required behavior exercised; no duplicate run solely for an ID. Current procedures and PASS/FAIL in linked domain tests. All initial dispositions DEFERRED-LIVE.

### L1 — Actual real fixture and benchmark functionality

After QA04, execute required real frontend/tokenizer, selected adapter and vision fixture assertions, and actual measurement functions on corrected merged engine. No mandatory legacy stock run. Reuse equivalent task results.

| Story | FINAL-LIVE test IDs | Initial disposition |
| --- | --- | --- |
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

Native Windows intended scope: execute W01–W06 applicable real tests on native Windows; Linux/WSL separately, optional media only if selected. DEP02 A/B may be run with L4 after control available.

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

Evaluate selected built opt-in variants only against corrected control. E03/E06 final cases apply only to actual additional variants; inherited baseline measured once by QA03. No new implementation. A04 is a future RFC and has no active live case.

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

### L5 — Final integrated release

Exercise actual selected defaults; reuse existing final runs if they already cover identical integrated behavior. No new substantive code or unsupported claims.

| Story | FINAL-LIVE test IDs | Initial disposition |
| --- | --- | --- |
| [E12](epics/09-release.md#e12) | [E12-V02](tests/09-release.md#e12-v02) | DEFERRED-LIVE |

If a required functional test fails or cannot run, do not mark it pass. If code change required stop live work, return to implementation/build and affected synthetic tests; reopen QA04 before continuing. Optional variant may be rejected without code change. No claims based on upstream results or synthetic measurements alone.
