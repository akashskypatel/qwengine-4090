# Test specifications — Qualification and deferred architecture

**Active baseline:** merged fork `0b9b3d4322f37c30a1ed979563d4670958eb2c56` (upstream `683d4fbe6715b3053f495cac34aac71e48eeb11a`). [Rebaseline decisions](../../reviews/UPSTREAM-4090-rebaseline.md) and [integration handoff](../../reviews/UPSTREAM-4090-next-handoff.md). Source presence is not build or runtime qualification. Historical T00 and review evidence are immutable, not current candidate evidence. QA01-MERGE must pass before further implementation turns; all real model loading/inference remains FINAL-LIVE after QA04. Do not reimplement inherited features; repair only demonstrated residual defects.

**Rebaseline:** Upstream benchmark claims are external reference data, not this merged fork's qualification. Retain release gates, optional architecture RFCs, evidence-based defaults and no live-before-freeze.

[Roadmap](../README.md) | [Domain tasks](../epics/09-release.md) | [Shared validation protocol](../validation.md)

These are planned tests, not results. All start NOT RUN. **PRE-LIVE** cases are model-free and run during implementation/build verification. **FINAL-LIVE** cases are intentionally deferred until QA04 freezes the entire selected implementation scope; do not execute a model-dependent test earlier. See [live qualification](../live-qualification.md). Each test requires the pinned source and input fixtures, exact command/config/seed, actual observed values and exit status in its evidence record. Host/build tests may use mocks; physical GPU tests must actually execute on the named environment. C-NUM, C-DIST, C-QUALITY, C-MEM and C-PERF are defined in [validation.md](../validation.md). Fail conditions are disjunctive; all pass conditions must hold. Missing evidence/fixtures/hardware in an eligible phase => BLOCKED, never PASS. Before QA04, FINAL-LIVE remains DEFERRED-LIVE, not a failure or prerequisite for build readiness.

## E12 — Publish qualified 4090 profiles and defaults

### E12-V01

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** host.
- **Procedure / input:** Validate README/manifest/default flags against qualified profile evidence; trace all required T tasks and applicable findings, check release support matrix and versioned evidence.
- **PASS:** Every advertised claim maps to measured profile and exact revision; no 5090/4070 figure labeled 4090; no unsupported context/feature/default; required tests complete.
- **FAIL:** Unsupported marketing claim, unresolved required gate, missing evidence or wrong manifest.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E12-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Re-run final integrated defaults on qualified OS/GPU (fresh startup, first width, repeated workload), compare corrected baseline.
- **PASS:** C-MEM/C-NUM/C-DIST and C-QUALITY applicable; C-PERF for adopted changes collectively, <=3% control p95 regression; hardware/OS explicitly identified.
- **FAIL:** Integrated regression, late OOM, unverified defaults or missing OS-specific qualification.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## A01 — Bounded host staging fallback

### A01-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host/GPU.
- **Procedure / input:** Force pageable experts and pin-failure; T>96, multiple chunks, repeated/nonsequential layers and concurrent DMA.
- **PASS:** C-NUM, exact layer identity, staging within declared pinned budget, no null UVA/race.
- **FAIL:** Incorrect layer, unbounded pinning, OOM or corruption.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### A01-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Compare supported staging vs old rejection or pinned control; record transfer bytes and latency.
- **PASS:** C-MEM and documented throughput; no claim of parity in speed if slower.
- **FAIL:** Unbounded staging or unreported degradation.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## A02 — Looped hybrid CUDA graph support

### A02-V00

- **Phase:** PRE-LIVE. Model-free synthetic or mocked inputs only.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Verify loop graph candidate with synthetic state. Build opt-in segments keyed by synthetic pass/layer/core state; replay nonsequential synthetic expert buffers and events, compare eager; no loop adapter or model checkpoint.
- **PASS:** Exact state/identity, C-NUM and F01 synthetic regression, graph invalidation correct.
- **FAIL:** Wrong weights, state/race, or real model load.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### A02-V01

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Loop depths 2/3, nondefault core, 27 resident layers, repeat prefill and graph decode T=1..8; compare eager.
- **PASS:** C-NUM and F01 regression passing, correct per-pass states, no races or wrong weights.
- **FAIL:** Wrong state/weights, graph invalidation error or race.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### A02-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Measure graph memory/capture cost and accepted output vs eager.
- **PASS:** C-PERF and C-MEM with no baseline regression.
- **FAIL:** No benefit or memory/correctness loss.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## A03 — Frequency/cost-aware non-prefix expert placement

### A03-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** GPU.
- **Procedure / input:** Noncontiguous placement, repeated layers, all-routed expert coverage and graph/eager parity; verify logical-to-physical mapping.
- **PASS:** Exact layer IDs and C-NUM, no stale cache/incorrect segment, C-MEM.
- **FAIL:** Wrong weights, unadmitted memory or incorrect graph boundaries.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### A03-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Matched-budget long-context A/B across code/prose, cold/warm cache; transfer bytes and accepted throughput.
- **PASS:** C-PERF and no quality/control regression.
- **FAIL:** Overfit to prompt, slower workload or graph regression.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## A04 — Continuous multi-sequence batching discovery

### A04-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** Review proposed layout for 1/2/4 sequences, memory bounds, state isolation and scheduler/cancel invariants; simulate arrival/cancel.
- **PASS:** Every state region owned per sequence or immutable shared; no cross-request leak, bounded queue, child IDs and acceptance tests defined.
- **FAIL:** Unresolved aliasing/RNG/cancellation or ambiguous memory admission.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### A04-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU (future children).
- **Procedure / input:** When implemented, interleave 2/4 requests with identical seeds vs serial reference, cancellation and prefix reuse, measure aggregate and per-user latency.
- **PASS:** C-NUM/C-DIST per sequence, zero cross-talk, bounded VRAM, aggregate accepted tok/s improves vs serial with declared per-user latency bound approved before implementation.
- **FAIL:** Any cross-sequence contamination, starvation, unsupported throughput claim; RFC alone never passes this test.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

