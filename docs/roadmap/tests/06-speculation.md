# Test specifications — Speculation, draft heads and L2

**Active baseline:** merged fork `0b9b3d4322f37c30a1ed979563d4670958eb2c56` (upstream `683d4fbe6715b3053f495cac34aac71e48eeb11a`). [Rebaseline decisions](../../reviews/UPSTREAM-4090-rebaseline.md) and [integration handoff](../../reviews/UPSTREAM-4090-next-handoff.md). Source presence is not build or runtime qualification. Historical T00 and review evidence are immutable, not current candidate evidence. QA01-MERGE must pass before further implementation turns; all real model loading/inference remains FINAL-LIVE after QA04. Do not reimplement inherited features; repair only demonstrated residual defects.

**Rebaseline:** Upstream adds pinned DFlash2 download/auto-discovery and selector residency, not a fix to the fork's width controller. Compare explicit no-spec/MTP/DFlash configurations with placement pinned and no implicit installed-drafter substitution.

[Roadmap](../README.md) | [Domain tasks](../epics/06-speculation.md) | [Shared validation protocol](../validation.md)

These are planned tests, not results. All start NOT RUN. **PRE-LIVE** cases are model-free and run during implementation/build verification. **FINAL-LIVE** cases are intentionally deferred until QA04 freezes the entire selected implementation scope; do not execute a model-dependent test earlier. See [live qualification](../live-qualification.md). Each test requires the pinned source and input fixtures, exact command/config/seed, actual observed values and exit status in its evidence record. Host/build tests may use mocks; physical GPU tests must actually execute on the named environment. C-NUM, C-DIST, C-QUALITY, C-MEM and C-PERF are defined in [validation.md](../validation.md). Fail conditions are disjunctive; all pass conditions must hold. Missing evidence/fixtures/hardware in an eligible phase => BLOCKED, never PASS. Before QA04, FINAL-LIVE remains DEFERRED-LIVE, not a failure or prerequisite for build readiness.

## E02A — Allow narrower Auto DFlash widths (F08)

### E02A-V00

- **Phase:** PRE-LIVE. Model-free synthetic or mocked inputs only.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Verify speculative width logic with synthetic logits. Drive synthetic target/draft probability arrays and acceptance events across widths 1..8, including forced and lookup modes; run synthetic C-DIST invariants.
- **PASS:** Correct selection/counts, synthetic distribution gates, no model path; candidate remains opt-in.
- **FAIL:** Invalid counts, bias or model load.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### E02A-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** 100 two-of-seven observations, expected_value/probes, forced modes and lookup; explicitly pin drafter metadata and fixed embedding/codebook placement in control, no real loading.
- **PASS:** Auto chooses 2 in deterministic repro or documented best admissible/probe choice; forced DFlash retains existing full-width semantics; no out-of-range width.
- **FAIL:** Auto permanently pins width 7 despite preferred 2, forced semantics changed or invalid width.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E02A-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Opt-in candidate across widths 1..8 in eager execution, greedy and sampled references.
- **PASS:** C-NUM/stable greedy, C-DIST, valid accepted counts and no out-of-range graph request; no default change yet.
- **FAIL:** Distribution/acceptance invariant violation or crash.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## E02B — Warm graph widths and calibrate speculation

### E02B-V00

- **Phase:** PRE-LIVE. Model-free synthetic or mocked inputs only.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Verify graph width coverage and budget with synthetic graph. Capture/replay synthetic graphs at widths 1..8, mocked graph allocation and cache-key invalidation for device/config/seed/revision; build runner and controller.
- **PASS:** All width graphs dispatch and fit mocked/synthetic ledger; no stale graph use; forced modes preserved.
- **FAIL:** Invalid graph, unplanned allocation, or actual model load.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### E02B-V01

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Exercise all supported widths graph and eager, cold/warm capture, forced DFlash/lookup/MTP/none; check graph admission ledger.
- **PASS:** C-NUM/C-DIST, correct width dispatch, first-capture memory within C-MEM, forced mode unchanged.
- **FAIL:** Missing width, late OOM, invalid reuse or distribution drift.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E02B-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Paired code/prose/tool/multilingual benchmark incl low acceptance and hybrid; compare fixed-full and adaptive widths; report TTFT, p95 and accepted tok/s.
- **PASS:** C-PERF accepted output, no control regression; calibration invalidates on config change.
- **FAIL:** Worse wall-clock throughput, quality regression or invalid calibration; reject combined E02A/B default.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## E11A — Smaller draft vocabulary only if head is hot

### E11A-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host/GPU.
- **Procedure / input:** Validate map cardinality, uniqueness/range, special IDs, 512 supplement interaction, 16K/24K/32K/49K registry/allocator; compare target verification logits.
- **PASS:** All intended special tokens present, no OOV/duplicate/out-of-range ID, exact layout, target head unchanged and C-NUM/C-DIST.
- **FAIL:** Lost control token, invalid supplement or wrong verification distribution.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E11A-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Multilingual/code/prose/tool prompts, low acceptance; collect head time, L2 behavior, accepted tok/s and C-QUALITY.
- **PASS:** C-PERF end-to-end and quality/coverage gate, no reduced-head default on nominal fit alone.
- **FAIL:** Lower acceptance offsets head win, language/tool regression, or no evidence.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## E11B — L2 cache hint and interference study

### E11B-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** GPU.
- **Procedure / input:** Use inherited QWENGINE_L2_HINTS=0 and guarded pre-SM90 prefetch implementation; compare current/no-hint/one selected policy at equal shape, context and weights; no new compatibility guard required.
- **PASS:** C-NUM and C-DIST where applicable; compile and run valid SM89 hints, no correctness dependency on cache residency.
- **FAIL:** Unsupported PTX, stale data or output mismatch.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E11B-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Capture L2 hit rate, DRAM traffic, interference from full head, experts and state across code/prose.
- **PASS:** C-PERF with supporting counters; no regression across draft/target control paths.
- **FAIL:** Cache nominal-fit-only argument, traffic win without wall-clock gain or regression.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

