# Test specifications — SM89 CUDA kernel performance

[Roadmap](../README.md) | [Domain tasks](../epics/05-kernels.md) | [Shared validation protocol](../validation.md)

These are planned tests, not results. All start NOT RUN. **PRE-LIVE** cases are model-free and run during implementation/build verification. **FINAL-LIVE** cases are intentionally deferred until QA04 freezes the entire selected implementation scope; do not execute a model-dependent test earlier. See [live qualification](../live-qualification.md). Each test requires the pinned source and input fixtures, exact command/config/seed, actual observed values and exit status in its evidence record. Host/build tests may use mocks; physical GPU tests must actually execute on the named environment. C-NUM, C-DIST, C-QUALITY, C-MEM and C-PERF are defined in [validation.md](../validation.md). Fail conditions are disjunctive; all pass conditions must hold. Missing evidence/fixtures/hardware in an eligible phase => BLOCKED, never PASS. Before QA04, FINAL-LIVE remains DEFERRED-LIVE, not a failure or prerequisite for build readiness.

## E03 — GR FuseRows=2 variant on 128 SMs

### E03-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** GPU.
- **Procedure / input:** Compare 2 vs 4 rows for T=1..16 incl tails, both injection modes, eager/graph, direct unfused reference.
- **PASS:** C-NUM; stable logits and no sanitizer errors; expected 128 vs 64 CTAs trace for chosen variants.
- **FAIL:** Incorrect normalization, residual injection, wrong launch shape or resource failure.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E03-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Profile registers/spills, occupancy, DRAM reads, kernel and whole-step latency for coding/short/long contexts.
- **PASS:** C-PERF end-to-end, no unacceptable resource regression; otherwise keep existing.
- **FAIL:** Only microbenchmark win, failed quality or no significant end-to-end gain.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## E04 — Balanced QSA split partition and policy

### E04-V00

- **Phase:** PRE-LIVE. Model-free synthetic or mocked inputs only.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Exercise balanced sparse attention with synthetic inputs. Use generated query/KV/index tensors for all sparse tails and formats; compare split vs direct, eager/graph, verify workspace sizing; time synthetic kernels only.
- **PASS:** Exact chunk cover and C-NUM kernel parity, no OOB/sanitizer error; record candidate build and microbench results, not inference speed.
- **FAIL:** Wrong attention, workspace overrun, unsupported shape or real model load.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### E04-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** For selected-key lengths 0/1/31/32/33/2047/2048/2049/2050/2051, widths 1..16, verify chunk cover, no OOB, bounded workspace and no empty splits when split<=chunks.
- **PASS:** Each valid chunk assigned exactly once, balanced nonempty ranges differ <=1 chunk, required bytes <= planned; zero-key handled explicitly.
- **FAIL:** Gap, overlap, empty avoidable split, OOB or incorrect capacity.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E04-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Sparse lists with tails and short contexts, BF16/K8V8/K8V4, eager/graph, split vs direct reference; record useful blocks and merge cost.
- **PASS:** C-NUM, no sanitizer failure; C-PERF whole-step on targeted profile, unchanged control workloads.
- **FAIL:** Wrong attention, workspace underrun, cap-only apparent occupancy or net slowdown.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## E05 — Background GDN fold CTA sweep

### E05-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** GPU.
- **Procedure / input:** Run fold at candidate sizes on same recurrent state, T=1..8, graph/eager, repeated rollback/acceptance.
- **PASS:** C-NUM state/output, no skipped/duplicated state update or race.
- **FAIL:** State divergence or synchronization failure.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E05-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Profile concurrent fold and foreground, actual residency, stalls and whole-step latency.
- **PASS:** C-PERF whole-step; no foreground starvation, graph regression or lower accepted tok/s.
- **FAIL:** Standalone fold win only or worse critical path; reject.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## E06A — NVFP4 MoE up projection tuning

### E06A-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** GPU.
- **Procedure / input:** Test T=1..8, repeated/distinct routes, all E2M1 codes/scales, reference BF16 accumulations and SwiGLU, eager/graph.
- **PASS:** C-NUM and codec finite-domain exactness; no illegal memory access, no weight expansion.
- **FAIL:** Incorrect codes/scales/activation, resource failure or expanded storage.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E06A-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Compare registers, spills, issued instructions, occupancy, bandwidth, up and whole-step latency.
- **PASS:** C-PERF and C-MEM; record all variant results; reject if only isolated win.
- **FAIL:** Net slowdown or unsupported performance claim.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## E06B — NVFP4 MoE down/combine tuning

### E06B-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** GPU.
- **Procedure / input:** T=1..8 with same/distinct routes, injected and shared residual present/absent, compare direct and original kernels.
- **PASS:** C-NUM and exact route indices; zero duplicate/missing experts and sanitizer errors.
- **FAIL:** Wrong combination, race, mismatched routing or excessive numerical error.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E06B-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Capture register/spill/shared-memory occupancy and whole-step metrics for selected variant.
- **PASS:** C-PERF on actual accepted tokens/s, C-MEM and control p95 guard.
- **FAIL:** Microbenchmark-only gain, memory/quality violation; reject.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## E07 — GDN internal prefill slice policy

### E07-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** GPU.
- **Procedure / input:** Compare direct/chunked states and outputs for T=1,35,2047/2048/2049,4095/4096/4097 and tails to 8192.
- **PASS:** C-NUM final recurrent/conv state and outputs; exact layout bounds; no workspace corruption.
- **FAIL:** Slice/tail mismatch, memory overrun or altered state.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E07-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Sweep caps under fixed outer chunk and same context, record scratch and resident expert count.
- **PASS:** C-PERF prompt latency/TTFT, C-MEM, same resident count; otherwise reject.
- **FAIL:** More offload, larger-than-planned allocation or no net gain.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## E08 — MoE internal prefill slice policy

### E08-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** GPU.
- **Procedure / input:** Compare direct/chunked T=35,96/97,127/128/129,511/512/513,2047/2048/2049,4095/4096/4097 and tails; distinct/repeated routes and Cache/Hybrid/full-resident.
- **PASS:** Exact routing, C-NUM output, no wrong layer or workspace OOB; F01 remains passing.
- **FAIL:** Any routing/output/tail defect, races or new unadmitted memory.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E08-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Measure prefill/TTFT and peak memory for caps, fixed outer chunk and context.
- **PASS:** C-PERF prompt metric and C-MEM, same expert residency; reject net regression.
- **FAIL:** Faster kernel but degraded request performance or new offload.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## E09 — Shape-specific dense BF16/FP8 scheduling

### E09-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** GPU.
- **Procedure / input:** For chosen shape test T=1..16 and relevant prefill thresholds/tails, epilogue incl router/LM head as applicable against reference.
- **PASS:** C-NUM and exact shape/epilogue mapping; no unsupported size or spills causing failure.
- **FAIL:** Incorrect epilogue or output or untested selected shape.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E09-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Measure shape timing, occupancy/registers, and model profile with only that shape changed.
- **PASS:** C-PERF relevant workload; no control regression; per-shape evidence recorded.
- **FAIL:** Only theoretical CTA-wave claim or isolated win; reject.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## E10A — Repair experimental A8 coverage (F09)

### E10A-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host/build.
- **Procedure / input:** Enumerate registry shapes and forced-path behavior including 32K/49K draft heads; verify supported K set and explicit A16 fallback/error contract.
- **PASS:** Every advertised A8 geometry has quantizer support; A16-only paths documented; Auto selects A16; unsupported requests rejected before execution.
- **FAIL:** Unsupported K for advertised geometry, missing head behavior or accidental Auto change.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E10A-V02

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** GPU.
- **Procedure / input:** Run all registered A8-capable shapes with representative widths; test K=8192 GR path, draft-head fallback and Auto reference.
- **PASS:** All advertised paths execute without unsupported-K, finite valid outputs; A16 Auto unchanged; compare A8 to quantized reference using C-NUM.
- **FAIL:** Unexpected throw, NaNs, incorrect fallback or default precision regression.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## E10B — Selective A8 prefill evaluation

### E10B-V00

- **Phase:** PRE-LIVE. Model-free synthetic or mocked inputs only.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Verify selectable A8 candidate without model. For chosen shape(s), use synthetic matrices and quantizer reference, threshold boundaries and A16 controls; compile/link registry and candidate; preserve opt-in only.
- **PASS:** C-NUM vs quantized reference, dispatch correct, no Auto default change; real quality/performance deferred.
- **FAIL:** Wrong output/threshold, default changed or checkpoint load.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### E10B-V01

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Compare A8 vs A16 logits and golden/held-out prompts; cover threshold boundaries, code/multilingual/tool calls.
- **PASS:** C-QUALITY incl no new invalid tool calls; exact dispatch thresholds, no unsupported geometry.
- **FAIL:** Quality bound exceeded, invalid output or unsupported shape.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E10B-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Compare prefill/TTFT and decode with one shape changed, measure quantizer overhead.
- **PASS:** C-PERF prefill net, C-MEM, p95 guard; otherwise reject.
- **FAIL:** Quantizer erases speedup or quality fails.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## E14 — Retune existing auxiliary-stream overlap / targeted fusion

### E14-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** GPU.
- **Procedure / input:** Run same-stream and aux-stream control with timing perturbation, T=1..8 and graph replay; check combined output.
- **PASS:** C-NUM and no race/missing join; SM89 PDL remains disabled.
- **FAIL:** Dependency hazard, deadlock, or output mismatch.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E14-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Measure launch gaps and overlap in Nsight Systems, whole-step wall time, memory and accepted tok/s.
- **PASS:** C-PERF with observed critical-path reduction and no new resource regression.
- **FAIL:** Overlap claim unsupported by trace or net regression.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

