# Test specifications — Qualification and deferred architecture

[Roadmap](../README.md) | [Domain tasks](../epics/09-release.md) | [Functional acceptance gates](../validation.md) | [Scope decisions](../../reviews/FUNCTIONAL-TEST-SCOPE.md)

Only substantive functional, numerical, memory, platform and performance tests below are required. PRE-LIVE uses model-free host/synthetic GPU inputs. FINAL-LIVE actual model loading/inference remains deferred until QA04. Reuse a single actual result for overlapping assertions; no duplicate run merely for a test ID. Record command/config, observed result and relevant error or metrics once. A failed or missing required functional assertion is not a pass. Optional experiments run only if selected.

## E12 — Publish qualified 4090 profiles and defaults

### E12-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Run final integrated chosen defaults on each intended platform after QA04 (fresh startup, first graph capture, repeated workload, actual advertised features), compare corrected merged baseline. Reuse identical final runs if they already establish all these conditions.
- **PASS:** Applicable C-NUM/C-DIST/C-QUALITY/C-MEM and C-PERF for promoted changes; <=3% control p95 regression; no unsupported advertised configuration.
- **FAIL:** Incorrect output, unsafe memory, degraded required control or selected optimization not meeting acceptance.

## A01 — Bounded host staging fallback

### A01-V01

- **Phase:** PRE-LIVE.
- **Environment:** host/GPU.
- **Procedure / input:** Force pageable experts and pin-failure; T>96, multiple chunks, repeated/nonsequential layers and concurrent DMA.
- **PASS:** C-NUM, exact layer identity, staging within declared pinned budget, no null UVA/race.
- **FAIL:** Incorrect layer, unbounded pinning, OOM or corruption.

### A01-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Compare supported staging vs old rejection or pinned control; record transfer bytes and latency.
- **PASS:** C-MEM and documented throughput; no claim of parity in speed if slower.
- **FAIL:** Unbounded staging or unreported degradation.

## A02 — Looped hybrid CUDA graph support

### A02-V00

- **Phase:** PRE-LIVE.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Verify loop graph candidate with synthetic state. Build opt-in segments keyed by synthetic pass/layer/core state; replay nonsequential synthetic expert buffers and events, compare eager; no loop adapter or model checkpoint.
- **PASS:** Exact state/identity, C-NUM and F01 synthetic regression, graph invalidation correct.
- **FAIL:** Wrong weights, state/race, or real model load.

### A02-V01

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Loop depths 2/3, nondefault core, 27 resident layers, repeat prefill and graph decode T=1..8; compare eager.
- **PASS:** C-NUM and F01 regression passing, correct per-pass states, no races or wrong weights.
- **FAIL:** Wrong state/weights, graph invalidation error or race.

### A02-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Measure graph memory/capture cost and accepted output vs eager.
- **PASS:** C-PERF and C-MEM with no baseline regression.
- **FAIL:** No benefit or memory/correctness loss.

## A03 — Frequency/cost-aware non-prefix expert placement

### A03-V01

- **Phase:** PRE-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Noncontiguous placement, repeated layers, all-routed expert coverage and graph/eager parity; verify logical-to-physical mapping.
- **PASS:** Exact layer IDs and C-NUM, no stale cache/incorrect segment, C-MEM.
- **FAIL:** Wrong weights, unadmitted memory or incorrect graph boundaries.

### A03-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Matched-budget long-context A/B across code/prose, cold/warm cache; transfer bytes and accepted throughput.
- **PASS:** C-PERF and no quality/control regression.
- **FAIL:** Overfit to prompt, slower workload or graph regression.

## A04 — Continuous multi-sequence batching discovery

Deferred design RFC, no active tests. Define actual concurrency acceptance only if implemented.
