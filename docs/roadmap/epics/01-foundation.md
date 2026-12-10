# Epic 01 — Baseline, harness and evidence

[Roadmap](../README.md) | [Tests](../tests/01-foundation.md) | [Execution](../execution.md)

**Scope:** [Functional-only test policy](../../reviews/FUNCTIONAL-TEST-SCOPE.md) supersedes all previous procedural handoffs. Baseline merged 0b9b3d4; preserve inherited architecture support and existing substantive fixes. All model loading/inference deferred until QA04; no separate procedural qualification or trust-chain implementation. See [current implementation handoff](../../reviews/FUNCTIONAL-TEST-next-handoff.md).

**Goal:** Run substantive functional regression, measure real behavior, and finish implementation/builds before any real model load.

Build normally and execute the applicable functional PRE-LIVE checks. FINAL-LIVE tests are deferred, not implementation prerequisites. A required functional failure blocks the affected change; optional candidates can be rejected. Reuse actual assertions/results, not repeated paperwork. No procedural test requirements.

### T00

**Historical stock reference (closed)** · Historical · ACCEPTED

- **Dependencies:** None for current delivery.
- **Code/area:** qwengine-4090.md; CMakePresets.json; apps/bench; apps/profile; tests/.
- **Implementation:** Accepted historical stock evidence (e9089fd) is reference material only. No additional T00 build, validation suite, metadata audit, or live stock smoke required. Use current merged corrected control for meaningful comparisons.
- **Functional edge cases:** Historical reference only; no new implementation, tests, stock smoke or metadata re-verification. Keep existing evidence. T01/T02 own current production regressions.
- **Acceptance:** Historical accepted; no active tests.
- **PRE-LIVE tests:** None.
- **FINAL-LIVE tests:** None.

### QA01

**Merged functional regression and safe test entry points** · P0 · Required · READY — NEXT

- **Dependencies:** None.
- **Code/area:** tests/CMakeLists.txt; tests/test_vision_mrope.cu; tests/test_text_and_spec.cpp; tests/test_loop.cu.
- **Implementation:** One bounded merged functional integration turn, not a chain of test-framework remediations. Build merged SM89 release/dev, run the existing functional tests directly with correct fixtures and explicit PRE_LIVE selection; keep the independent synthetic MRoPE/loop oracles and real adapter/tokenizer/vision cases. Simplify current closed live gate and outcome logic only as needed so a deliberately selected, authorized valid FINAL_LIVE subcase can actually execute after QA04; prove using a no-I/O boundary stub now. Remove procedural-only checks from mandatory CTest path; scripts may remain optional developer tools. Do not implement B1-R02/B2/C-C trust-chain work. Actual loader stays unused until QA04.
- **Functional edge cases:** Merge compile/link and ordinary real model-free test execution; preserve F01/F02 historical reproducers and accepted loop reduction/alias and MRoPE arithmetic/parser fixes. Actual default mixed suites never load weights even with contaminated env; explicit final case requires deliberate authorization after QA04 and a valid input, returns real pass/fail/blocked. Authorized mock/no-I/O positive boundary only before QA04, never mock PASS as real. Invalid/missing fixture, nonfinite/malformed dimensions, overflow, cap, truncation, FIFO and real-vs-synthetic input safety. Fix actual failing test/engine behavior; no strict registry schema, plan hashes, independent tool pins, fixture provenance/sidecars, ledger property matrix, exact assertion floors, repetition-runner selftests or proof of test machinery.
- **Acceptance:** Merged functional suite and direct phase/fixture behavior pass PRE-LIVE. Real tokenizer/selected adapter/vision assertions only FINAL-LIVE. No procedural child closure required.
- **PRE-LIVE tests:** [QA01-V00](../tests/01-foundation.md#qa01-v00), [QA01-V01](../tests/01-foundation.md#qa01-v01)
- **FINAL-LIVE tests:** [QA01-V02](../tests/01-foundation.md#qa01-v02)

### QA02

**Benchmark/profiler functional metrics** · P0 · Required · NOT STARTED

- **Dependencies:** None.
- **Code/area:** apps/bench/qwengine_bench.cpp; apps/bench/qwengine_bench_support.cpp; apps/profile/qwengine_profile.cpp; src/engine/engine.cpp; src/model/runtime.cpp.
- **Implementation:** Implement accurate user-facing benchmark/profiler measurements and memory/placement telemetry using existing tooling: accepted tokens, TTFT, prefill/decode, graph/capture, device and host/pinned peaks, residency, cache/transfer, cold/warm PLE and effective selected paths. Fix profiler unsafe no-args developer path and safe help before running. Use normal raw metrics and straightforward paired comparison; no new evidence schema/comparison-verifier project.
- **Functional edge cases:** Profiler --help/-h safe, --model-dir required, malformed/missing args reject before runtime, actual nonzero error. Counter/timing/allocation accuracy, zero/negative/nonfinite timing/empty tokens, repeated/cancelled requests, actual memory/accepted token counts. No comparator or evidence-tool selftest obligations.
- **Acceptance:** Actual safe profiler/benchmark interface, counters and synthetic measurement accuracy before QA04; actual performance/overhead final only.
- **PRE-LIVE tests:** [QA02-V00](../tests/01-foundation.md#qa02-v00)
- **FINAL-LIVE tests:** [QA02-V02](../tests/01-foundation.md#qa02-v02)

### QA03

**Qualify corrected 4090 reference in final live phase** · P0 · Required · NOT STARTED

- **Dependencies:** [QA04](01-foundation.md#qa04).
- **Code/area:** tests/; apps/bench/; runtime-manifest.json.
- **Implementation:** FINAL-LIVE only. Establish corrected merged control with experimental options disabled, explicit spec/placement and admitted profiles including upstream 64K/2048, 128K k8v4/2048 and 256K k8v8/512 comparison cases. Actual outputs, capacity, soak and speed; upstream numbers external. Reuse actual overlapping final test executions. No mandatory legacy stock run.
- **Functional edge cases:** After QA04, actual corrected merged profiles, early resource rejection, cold/warm PLE, first graph, repeat/cancel/retry, stable greedy/near tie and loop/offload; real outputs, memory and measured baseline. No historical stock smoke requirement.
- **Acceptance:** Measured correct admitted 4090 control profiles and bounded soak; unsupported configurations rejected.
- **PRE-LIVE tests:** None.
- **FINAL-LIVE tests:** [QA03-V01](../tests/01-foundation.md#qa03-v01), [QA03-V02](../tests/01-foundation.md#qa03-v02)

### QA04

**Implementation/build completion gate** · Required sequencing milestone · CLOSED

- **Dependencies:** All selected substantive implementation stories (QA01/QA02, required T01–T10, W01–W05 for native Windows, selected E/DEP/MM/A implementation children), ordinary builds and applicable functional PRE-LIVE tests. T00 historical; A04 RFC and final-only QA03/W06/E12 are not prerequisites.
- **Code/area:** CMakeLists.txt; CMakePresets.json; tests/; all selected runtime/kernel/platform paths; frozen artifact and scope manifests.
- **Implementation:** When all substantive selected implementation and ordinary builds plus applicable functional PRE-LIVE tests are complete, explicitly authorize the final live window. This is sequencing only, not a software feature or test. No independent manifest/plan/identity verification or separate QA04 remediation. Record commit, platform, configuration and test outcomes normally; new substantive changes close live window until rebuilt and affected functional tests pass.
- **Functional edge cases:** One simple human-controlled gate, not a test: all selected substantive code implemented, built and applicable functional PRE-LIVE tests pass, then explicitly open live testing. Use ordinary explicit final subcase + deliberate allow flag after gate; no custom token/ledger/hash authority or QA04-V01/V02. Stop and rebuild/retest affected code if substantive fix needed.
- **Acceptance:** All selected substantive implementation, builds and applicable functional PRE-LIVE checks pass; explicit approval opens FINAL-LIVE. No separate test.
- **PRE-LIVE tests:** None.
- **FINAL-LIVE tests:** None.
