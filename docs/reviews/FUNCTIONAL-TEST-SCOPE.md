# Functional-only test scope — remove non-value-added procedural testing

**Maintainer direction:** 2026-12-10: remove all test requirements that are not substantive functional requirements; no non-value-added procedural tests. Applied to working branch 8cf279ee38e99cafc8c2b794039a58a31ece892f, merged engine 0b9b3d4. Source review of current 9 epics, 9 test documents, active backlog/reviews and tests/CMakeLists.txt, qa01_guards.h, shared suite plans and actual mixed suite entry points. This supersedes prior QA01 review/handoff obligations and upstream integration sequencing. Preserve historical records and accepted substantive code, do not claim retired procedural defects fixed.

## Functional selection criterion

Keep a test only if it demonstrates actual production behavior, correctness of numerical state/output, discrete routing/identity/layout, capacity/admission, resource cleanup, hardware/OS/installer/API behavior, model quality/distribution or measured performance. Keep a minimal direct test of model-loading isolation and real test reachability because the user explicitly defers all actual model loads until the end. Keep actual fixture input safety and independent numerical references. Build success is normal implementation verification, not a separate procedural testing project. Do not add tests that test test plans, evidence schemas, provenance, test counts, approval artifacts, hashes, logs, runner verdict rules or other procedure for its own sake. Routine command and result recording is sufficient.

## Deleted active test IDs (9)

| ID | Reason |
| --- | --- |
| T00-V00 | Historical stock build accepted; no mandatory rebuild/re-verification. Current merged build in QA01. |
| T00-V01 | Historical reproducers accepted; actual production F01/F02 regressions remain T01/T02. |
| T00-V02 | Legacy stock smoke adds no required current runtime behavior; corrected merged control in QA03, no stock load obligation. |
| QA02-V01 | Dedicated statistical comparator/evidence-tool selftest; use ordinary comparison of real metrics and actual counters under QA02-V00/V02. |
| QA04-V01, QA04-V02 | Procedural implementation/freeze audits; QA04 is one sequencing milestone (complete substantive code, build, functional tests, explicit approval), not tests or a feature. |
| E12-V01 | Documentation/claim traceability audit; E12-V02 actually exercises integrated selected defaults. |
| A04-V01, A04-V02 | Deferred RFC review/future unimplemented concurrency placeholder; no active test/delivery obligation. If later implemented, define actual multi-request tests then. |

## Consolidated redundant PRE-LIVE specifications (13)

| Removed | Remaining |
| --- | --- |
| T04-V00 | T04-V01 (actual original V00 and V01 substantive cases combined) |
| T05-V00 | T05-V01 (actual original V00 and V01 substantive cases combined) |
| T06-V00 | T06-V01 (actual original V00 and V01 substantive cases combined) |
| T07-V00 | T07-V01 (actual original V00 and V01 substantive cases combined) |
| T08-V00 | T08-V01 (actual original V00 and V01 substantive cases combined) |
| T09-V00 | T09-V01 (actual original V00 and V01 substantive cases combined) |
| T10-V00 | T10-V01 (actual original V00 and V01 substantive cases combined) |
| E04-V00 | E04-V01 (actual original V00 and V01 substantive cases combined) |
| E02A-V00 | E02A-V01 (actual original V00 and V01 substantive cases combined) |
| MM01-V00 | MM01-V01 (actual original V00 and V01 substantive cases combined) |
| W02-V00 | W02-V01 (actual original V00 and V01 substantive cases combined) |
| W04-V00 | W04-V01 (actual original V00 and V01 substantive cases combined) |
| W05-V00 | W05-V01 (actual original V00 and V01 substantive cases combined) |

These consolidations preserve actual synthetic allocator, CUDA, installer, graph, numerical and platform behavior. Reuse identical real final executions across QA03/W06/E12/task cases; do not perform repeated benchmark or smoke runs solely to satisfy an ID. E03/E06A/E06B extra final A/B tests apply only if an additional variant is selected, not for already inherited baseline; retain substantive inherited synthetic regression. No quality/performance/resource tolerance relaxed. Optional scope remains optional.

## Retired mandatory QA01 procedural subprogram

B1-R02, B2, C-C and separate QA01-MERGE child acceptance chain are retired. Also all remaining C-01..10/CA2/B-11/B1R2/D-C procedural requirements where they concern testing machinery. Preserve actual earlier production corrections and functional assertions. In particular remove:
- Independently pinned source archives/extractions/runtime-manifest cross-comparison, executable/CMake/CTest/Python/tool SHA256 identity, plan export/dump/signatures and exact artifact-set verification.
- Exhaustive registry/label/argv/property/schema and plan integrity validation, required inventory/case-count floors, strict execution plan reconciliation and test outcome ledger matrices.
- Fixture provenance/role digest pin, generator/sidecar authentication and consumed-byte hash/substitution proof for test fixtures. Keep actual bounded parser, valid input, invalid sizes/types/overflow/finiteness/truncation/EOF and real vs mock functional separation; real installer file checksums/path handling remain substantive.
- Test-runner, repetition-script, output marker, proof-of-verdict and sanitizer reporting selftests; no repeated historical 400 trials or independent procedural review gates.
- Custom QA04 freeze token/authorization system, immutable manifests, evidence hierarchy and prescribed approval proof. No separate QA04 tests.
- Mandated test-only manifest/checker and artifact/reference/selftests. Current source tests such as t00_manifest_selftest, qa01_inventory_check, qa01_inventory_selftest, qa01_reference_selftest, qa01_artifact_selftest, qa01_fixture_identity_selftest are no longer required. t00_repro historical. Remove from required CTest/pre-live execution or leave opt-in developer utilities; no requirement to delete historical source/evidence or refactor unrelated tools. Reduce qa01_guard_selftest/dispatch_host test to direct actual phase isolation, fixture/outcome and real-selection behavior only; retain actual MRoPE/loop numerical and parser tests.

**Functional blocker still present:** tests/qa01_guards.h lines 582–627 returns kClosed even for explicit allowed selection with valid artifact path; selected real loader paths in test_text_and_spec.cpp, test_loop.cu and test_vision_mrope.cu are dormant. This must not remain permanently unexecutable. Use a minimal shared explicit selection + deliberate allow flag (only set after QA04) and valid required input; default mixed suites remain structurally model-free regardless of environment. Actual real-success path returns success, missing input/failure nonpassing. Test boundary with no-I/O stub before QA04, real model tests afterward. No cryptographic freeze contract, generic ledger or additional procedural program required. This is a functional correction, not a new authorization system.

## Retained substantive work

F01 production wrong-layer event ownership, F02 exact cache admission, F03 loop metadata, F04 optional allocation/selector placement, F05 vision scratch/preprocessing, F06 PDL/arch regression, F07 installer/device consistency, F08 speculative width/graph/distribution, F09 quantizer shape coverage, F10 host pin/cleanup, F11 media failures; all native Windows W01–W06 actual I/O/mapping/ISA/subprocess/build/qualification; existing and selected performance experiments. Preserve actual loop shared scratch race fix, alias and finiteness checks, independent MRoPE math, checked fixture parsing and truthful real test outcome. Maintain C-EXACT, C-NUM, C-DIST, C-QUALITY, C-MEM, C-PERF and C-SAFE. No additional model tests before QA04, including legacy smoke.

## Inventory and dispositions

Previous 120 top-level specifications (69 PRE-LIVE, 51 FINAL-LIVE). Current **98 (50 PRE-LIVE, 48 FINAL-LIVE)**. 49 tracking IDs retained; T00 historical, QA04 milestone and A04 RFC are not test-bearing; 46 stories have applicable functional specifications. 9 retired + 13 combined. Removed QA01 procedural children not counted in original 120; no artificial expected selftest counts. Earlier reviews/evidence preserved as history. Active epic/test docs, backlog, execution, validation, final-live register and carry-forward supersede all retired criteria. No mandatory provenance tests disguised as a child story or prerequisite. **Next: QA01** one actual merged functional regression turn; then QA02 and substantive engineering tasks directly.

**Limits:** Documentation-only change; no code/build/test execution performed. Existing procedural scripts and CTest registration may still be present until next implementation turn. They are not acceptance requirements. No real model loaded; QA04 closed. 
