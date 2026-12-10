# Test specifications — SM89 CUDA kernel performance

[Roadmap](../README.md) | [Domain tasks](../epics/05-kernels.md) | [Functional acceptance gates](../validation.md) | [Scope decisions](../../reviews/FUNCTIONAL-TEST-SCOPE.md)

Only substantive functional, numerical, memory, platform and performance tests below are required. PRE-LIVE uses model-free host/synthetic GPU inputs. FINAL-LIVE actual model loading/inference remains deferred until QA04. Reuse a single actual result for overlapping assertions; no duplicate run merely for a test ID. Record command/config, observed result and relevant error or metrics once. A failed or missing required functional assertion is not a pass. Optional experiments run only if selected.

## E03 — Qualify inherited Ada GR dispatch; optional threshold tuning

### E03-V01

- **Phase:** PRE-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Validate inherited actual Forward dispatch T1/2 fused CTA rows2, T3..16 unfused on Ada; direct CTA kernel T1..8 rows2, T9..16 rows4, T0/17 invalid. Both injection modes, eager/graph, finite and independent unfused reference. Only compare opt-in threshold/row candidate if selected.
- **PASS:** C-NUM, expected actual path/128 or 64 CTAs as applicable, no unsupported cluster or graph/launch error; inherited path accepted without new variant.
- **FAIL:** Incorrect normalization, residual injection, wrong launch shape or resource failure.

### E03-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Only if an additional opt-in GR threshold/row variant is actually selected: compare its whole-step latency/throughput and resources to the inherited merged control on identical workload after QA04. Otherwise not applicable; QA03 already measures inherited baseline.
- **PASS:** Selected variant passes C-PERF/C-NUM/C-MEM or is rejected with inherited control retained.
- **FAIL:** Correctness regression or unsupported promotion.

## E04 — Balanced QSA split partition and policy

### E04-V01

- **Phase:** PRE-LIVE.
- **Environment:** Host and synthetic GPU.
- **Procedure / input:** Run production balanced sparse attention using synthetic query/KV/index tensors for 0/1/31/32/33/2047/2048/2049/2050/2051 selected keys, widths1..16, split>chunks, odd/tails, duplicate/invalid index policy, all masked/zero denominator, BF16/K8V8/K8V4. Check partition/merge workspace, eager/graph vs direct reference.
- **PASS:** Exact balanced coverage, nonempty ranges when possible, bounded workspace, finite C-NUM parity and no OOB.
- **FAIL:** Gap/overlap, wrong output, invalid empty split, NaN or workspace error.

### E04-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Sparse lists with tails and short contexts, BF16/K8V8/K8V4, eager/graph, split vs direct reference; record useful blocks and merge cost.
- **PASS:** C-NUM, no sanitizer failure; C-PERF whole-step on targeted profile, unchanged control workloads.
- **FAIL:** Wrong attention, workspace underrun, cap-only apparent occupancy or net slowdown.

## E05 — Background GDN fold CTA sweep

### E05-V01

- **Phase:** PRE-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Run fold at candidate sizes on same recurrent state, T=1..8, graph/eager, repeated rollback/acceptance.
- **PASS:** C-NUM state/output, no skipped/duplicated state update or race.
- **FAIL:** State divergence or synchronization failure.

### E05-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Profile concurrent fold and foreground, actual residency, stalls and whole-step latency.
- **PASS:** C-PERF whole-step; no foreground starvation, graph regression or lower accepted tok/s.
- **FAIL:** Standalone fold win only or worse critical path; reject.

## E06A — Qualify inherited PRMT NVFP4 MoE up; optional residual tuning

### E06A-V01

- **Phase:** PRE-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Run inherited NVFP4 PRMT codec parity including 256 byte patterns and quantization boundaries plus independent CPU reference, T1..8 actual packed MoE up, repeated/distinct routes and SwiGLU, eager/graph; optional selected variant separately.
- **PASS:** C-NUM and codec finite-domain exactness; no illegal memory access, no weight expansion.
- **FAIL:** Incorrect codes/scales/activation, resource failure or expanded storage.

### E06A-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Only if additional residual MoE up variant selected: compare actual up/whole-step performance, resource use and correctness against inherited merged control after QA04. Otherwise not applicable; no separate baseline-only run.
- **PASS:** Selected variant passes C-PERF/C-MEM/C-NUM or rejected retaining inherited control.
- **FAIL:** Incorrect output/resource regression or unsupported promotion.

## E06B — Qualify inherited Ada MoE down/combine; optional residual tuning

### E06B-V01

- **Phase:** PRE-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Test inherited pre-SM90 par2 256-thread down vs retained cluster-capable par4 512-thread path as applicable, T1..8, same/distinct routes, residual/shared contributions, independent direct oracle and eager/graph; selected candidate separate.
- **PASS:** C-NUM and exact route indices; zero duplicate/missing experts and sanitizer errors.
- **FAIL:** Wrong combination, race, mismatched routing or excessive numerical error.

### E06B-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Only if additional residual MoE down variant selected: compare whole-step accepted output and resources versus inherited merged control after QA04. Otherwise not applicable; no separate baseline-only run.
- **PASS:** Selected variant passes C-PERF/C-MEM/C-NUM and p95 guard or rejected retaining inherited control.
- **FAIL:** Wrong routing/output or unsupported promotion.

## E07 — GDN internal prefill slice policy

### E07-V01

- **Phase:** PRE-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Compare direct/chunked states and outputs for T=1,35,2047/2048/2049,4095/4096/4097 and tails to 8192.
- **PASS:** C-NUM final recurrent/conv state and outputs; exact layout bounds; no workspace corruption.
- **FAIL:** Slice/tail mismatch, memory overrun or altered state.

### E07-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Sweep caps under fixed outer chunk and same context, record scratch and resident expert count.
- **PASS:** C-PERF prompt latency/TTFT, C-MEM, same resident count; otherwise reject.
- **FAIL:** More offload, larger-than-planned allocation or no net gain.

## E08 — MoE internal prefill slice policy

### E08-V01

- **Phase:** PRE-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Compare direct/chunked T=35,96/97,127/128/129,511/512/513,2047/2048/2049,4095/4096/4097 and tails; distinct/repeated routes and Cache/Hybrid/full-resident.
- **PASS:** Exact routing, C-NUM output, no wrong layer or workspace OOB; F01 remains passing.
- **FAIL:** Any routing/output/tail defect, races or new unadmitted memory.

### E08-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Measure prefill/TTFT and peak memory for caps, fixed outer chunk and context.
- **PASS:** C-PERF prompt metric and C-MEM, same expert residency; reject net regression.
- **FAIL:** Faster kernel but degraded request performance or new offload.

## E09 — Retune only residual dense BF16/FP8 shape bottlenecks

### E09-V01

- **Phase:** PRE-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Use current architecture-specific shape schedule as reference, including inherited [2048,4096] GrWrite T1 pre-SM90 GEMV; for selected residual shape T1..16/thresholds/tails/epilogues, independent parity.
- **PASS:** C-NUM and exact shape/epilogue mapping; no unsupported size or spills causing failure.
- **FAIL:** Incorrect epilogue or output or untested selected shape.

### E09-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Measure shape timing, occupancy/registers, and model profile with only that shape changed.
- **PASS:** C-PERF relevant workload; no control regression.
- **FAIL:** Only theoretical CTA-wave claim or isolated win; reject.

## E10A — Complete advertised A8 quantizer coverage (F09)

### E10A-V01

- **Phase:** PRE-LIVE.
- **Environment:** host/build.
- **Procedure / input:** Enumerate actual (N,K,epilogue) A8-capable registry and quantizer set, verify current SM89+ hardware gate and SM86 refusal, missing K widths, full/short head forced behavior; Auto A16.
- **PASS:** Every advertised A8 geometry has quantizer support; A16-only paths documented; Auto selects A16; unsupported requests rejected before execution.
- **FAIL:** Unsupported K for advertised geometry, missing head behavior or accidental Auto change.

### E10A-V02

- **Phase:** PRE-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Run all advertised A8 shapes with representative widths on SM89, K=8192 GR, full/short head fallback/error and Auto control; retained SM86 forced A8 refuses before launch, no device path misuse.
- **PASS:** All advertised paths execute without unsupported-K, finite valid outputs; A16 Auto unchanged; compare A8 to quantized reference using C-NUM.
- **FAIL:** Unexpected throw, NaNs, incorrect fallback or default precision regression.

## E10B — Selective A8 prefill evaluation after coverage repair

### E10B-V00

- **Phase:** PRE-LIVE.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Verify selectable A8 candidate without model. For chosen shape(s), use synthetic matrices and quantizer reference, threshold boundaries and A16 controls; compile/link registry and candidate; preserve opt-in only.
- **PASS:** C-NUM vs quantized reference, dispatch correct, no Auto default change; real quality/performance deferred.
- **FAIL:** Wrong output/threshold, default changed or checkpoint load.

### E10B-V01

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Compare A8 vs A16 logits and golden/held-out prompts; cover threshold boundaries, code/multilingual/tool calls.
- **PASS:** C-QUALITY incl no new invalid tool calls; exact dispatch thresholds, no unsupported geometry.
- **FAIL:** Quality bound exceeded, invalid output or unsupported shape.

### E10B-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Compare prefill/TTFT and decode with one shape changed, measure quantizer overhead.
- **PASS:** C-PERF prefill net, C-MEM, p95 guard; otherwise reject.
- **FAIL:** Quantizer erases speedup or quality fails.

## E14 — Retune existing auxiliary-stream overlap / targeted fusion

### E14-V01

- **Phase:** PRE-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Run same-stream and aux-stream control with timing perturbation, T=1..8 and graph replay; check combined output.
- **PASS:** C-NUM and no race/missing join; SM89 PDL remains disabled.
- **FAIL:** Dependency hazard, deadlock, or output mismatch.

### E14-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Measure launch gaps and overlap in Nsight Systems, whole-step wall time, memory and accepted tok/s.
- **PASS:** C-PERF with observed critical-path reduction and no new resource regression.
- **FAIL:** Overlap claim unsupported by trace or net regression.
