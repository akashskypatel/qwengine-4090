# Epic 05 — SM89 CUDA kernel performance

[Roadmap](../README.md) | [Execution and dependencies](../execution.md) | [Validation rules](../validation.md) | [Domain test specifications](../tests/05-kernels.md)

**Goal:** Profile first, test one kernel family/variant at a time; keep current schedules as controls.

**Suggested owner role:** CUDA performance (unassigned). All stories initially NOT STARTED. **Implementation dependencies are BUILD VERIFIED gates, not live qualification decisions.** All model loading, actual inference, full-model benchmarks and model-backed tests are FINAL-LIVE only, after [QA04](01-foundation.md#qa04). PRE-LIVE work uses source review, host/build checks and synthetic/model-free GPU kernels. Any profiling used to choose candidate implementations before freeze must be synthetic or pre-existing evidence. See [execution rules](../execution.md) and [live qualification](../live-qualification.md).

**Epic acceptance:** first complete all in-scope implementation and PRE-LIVE tests; mark BUILD VERIFIED, not DONE/ACCEPTED. Only after QA04 opens FINAL-LIVE may the associated model-backed tests determine DONE/ACCEPTED/REJECTED. No new substantive implementation may occur inside the live window; failure requiring code changes closes the window and returns to build verification. Synthetic GPU results do not establish model qualification.


**Mandatory edge-case implementation contract:** The task-specific edge cases below are acceptance requirements, not suggestions. Implement them against the actual production interfaces (or a real shared contract with injected dependencies), add independently named assertions and negative cases to the linked test IDs or explicit child tests, and record expected vs actual results. For PRE-LIVE use synthetic/mock inputs; do not load actual models. Model-backed cases remain FINAL-LIVE after QA04. Check [review carry-forward register](../../reviews/carry-forward.md) and [review workflow](../../reviews/README.md); unresolved applicable findings block BUILD VERIFIED. No test may pass on missing assertions, intermittent failure, or a different artifact. Do not weaken thresholds or label a correctness failure environmental without causal evidence.

### E03

**GR FuseRows=2 variant on 128 SMs** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/kernels/gr/gr.cu; tests/test_ple_and_kernels.cu.
- **Implementation:** Introduce selectable FuseRows=2 alongside 4, handle T=1/2 explicit cases and T=3..16, injection both modes; dispatch by measured device/workload rather than SM89 alone. Capture CTA count, duplicate input reads, register/spill data.
- **Required edge cases and failure behavior:** T=0 behavior documented, T1/2 special path and T3–16 tails, odd rows where supported, both injection modes, zero/near-zero RMS, finite extreme inputs, alias contract and eager/graph replay. Test 64 vs 128 CTA coverage without assuming one CTA per SM; shared scratch read-before-reuse, no restrict alias or race. Preserve direct oracle, stage selectable variants; whole-model choice deferred.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Keep only if C-PERF whole-step and C-NUM; no blanket claim 128 CTAs doubles speed.
- **PRE-LIVE test IDs:** [E03-V01](../tests/05-kernels.md#e03-v01). 
- **FINAL-LIVE test IDs:** [E03-V02](../tests/05-kernels.md#e03-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E04

**Balanced QSA split partition and policy** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/kernels/qsa/attention.cu; src/kernels/qsa/qsa_common.cuh; src/model/workspace.cpp.
- **Implementation:** Implement balanced chunk ranges with no gaps/overlap and policy by selected keys, KV heads, width, merge cost, actual SM count. Compare 16/32/33/64 splits; update workspace sizing. Do not raise cap alone (65 chunks otherwise only 33 useful splits).
- **Required edge cases and failure behavior:** Key counts 0/1/31/32/33/2047/2048/2049/2050/2051, odd chunk counts and split>chunks, width1–16, two KV heads, sparse duplicate/invalid index policy, all-masked case and zero denominator. Exact cover with no empty splits when possible, bounded workspace including merge, finite results and reference parity in K8V8/K8V4/BF16; avoid cap-only improvement.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Promote measured context-aware split policy only.
- **PRE-LIVE test IDs:** [E04-V00](../tests/05-kernels.md#e04-v00), [E04-V01](../tests/05-kernels.md#e04-v01). 
- **FINAL-LIVE test IDs:** [E04-V02](../tests/05-kernels.md#e04-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E05

**Background GDN fold CTA sweep** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/model/step_graph.cpp; src/kernels/gdn/recurrent.cuh.
- **Implementation:** Compare 86/96/128 CTA grid-stride folds; measure actual concurrency with foreground (grid does not reserve SMs), event dependencies, state equivalence.
- **Required edge cases and failure behavior:** Grid sizes 86/96/128, grid-stride tails, empty/rejected width, accept/reject/rollback state, repeated graph replay, background fold and foreground event ordering. No race on reusable shared scratch/state, no dropped/duplicated updates, prove actual overlap not assumed exclusive SM reservation; synthetic correctness before live timing.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Select only measured improvement on verify critical path.
- **PRE-LIVE test IDs:** [E05-V01](../tests/05-kernels.md#e05-v01). 
- **FINAL-LIVE test IDs:** [E05-V02](../tests/05-kernels.md#e05-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E06A

**NVFP4 MoE up projection tuning** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/kernels/moe/moe_decode.cu; src/kernels/common/nvfp4_codec.cuh; tests/test_nvfp4_moe.cu.
- **Implementation:** Isolate up kernel variant: evaluate register-only FP4 decode, warp counts, tile/pipeline choices and shared decoded weights only if profile warrants. Keep original packed E2M1+scales, no expanded experts. Inspect SASS and ptxas.
- **Required edge cases and failure behavior:** All 16 E2M1 codes, subnormal/zero/signed-zero and extreme legal scales, repeated and all-distinct routes, T1–8 and tile tails, zero expert contribution, shared/routed path, input alignment and aliasing, graph replay. Exact decode mapping, finite reference parity, no expanded global expert storage or resource overflow. Use independent CPU codec oracle.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** One independently reviewable up variant; default changes only after C-PERF.
- **PRE-LIVE test IDs:** [E06A-V01](../tests/05-kernels.md#e06a-v01). 
- **FINAL-LIVE test IDs:** [E06A-V02](../tests/05-kernels.md#e06a-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E06B

**NVFP4 MoE down/combine tuning** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06), [E06A](05-kernels.md#e06a).
- **Code/area:** src/kernels/moe/moe_decode.cu; tests/test_nvfp4_moe.cu; src/model/forward.cpp.
- **Implementation:** Using the prebuilt opt-in up variant and unchanged baseline as separately selectable controls, sweep output tile/warp partition (current 512 threads/CTA), expert dedup across verify positions, reduction order and fused residual. Do not change up in same task.
- **Required edge cases and failure behavior:** T1–8, maximum distinct routes vs duplicated routes, all shared contribution, residual injection on/off, cancellation and tails, reduction order and index bounds. Exact route identity/weight contribution once, no invalid scratch reuse or in-place restrict violation; preserve built baseline/up variant independently selectable.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** One isolated down/combine variant; preserve routing and shared-expert contribution.
- **PRE-LIVE test IDs:** [E06B-V01](../tests/05-kernels.md#e06b-v01). 
- **FINAL-LIVE test IDs:** [E06B-V02](../tests/05-kernels.md#e06b-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E07

**GDN internal prefill slice policy** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/kernels/gdn/prefill.cu; src/model/workspace.cpp; tests/test_ple_and_kernels.cu.
- **Implementation:** Benchmark internal caps 2048/4096/8192 separately from outer prefill chunk. Keep layout and execution caps aligned; measure total aliased peak, scan/prepare grids and tail state.
- **Required edge cases and failure behavior:** Outer vs internal chunk boundaries 2047/2048/2049, 4095/4096/4097, 8191/8192 and remainder 1, zero/no-op, recurrence/conv state carry and cancellation/restart. Compare chunked vs direct full synthetic reference including final state; no scratch alias overlap or change to residency budget.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Only promote if prompt latency improves without unintended residency loss.
- **PRE-LIVE test IDs:** [E07-V01](../tests/05-kernels.md#e07-v01). 
- **FINAL-LIVE test IDs:** [E07-V02](../tests/05-kernels.md#e07-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E08

**MoE internal prefill slice policy** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06), [T01](02-correctness.md#t01).
- **Code/area:** src/kernels/moe/moe_prefill.cu; src/model/workspace.cpp; tests/test_nvfp4_moe.cu; tests/test_hybrid_moe.cu.
- **Implementation:** Tune internal grouped GEMM slice independently (2048/4096/8192) and routing tile caps; keep workspace layout same source of truth, test offload boundary without changing ownership.
- **Required edge cases and failure behavior:** T35, 96/97,127/128/129,511/512/513,2047/2048/2049,4095/4096/4097 and tail; routing duplicates/distinct, all cache modes and full-resident, F01 repeated layer, buffer event reuse across slices, zero tokens. No incorrect weights/routes or OOB; layout and runtime slice use same cap and budget.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Promote only if prompt latency improves with preserved placement and correct routing.
- **PRE-LIVE test IDs:** [E08-V01](../tests/05-kernels.md#e08-v01). 
- **FINAL-LIVE test IDs:** [E08-V02](../tests/05-kernels.md#e08-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E09

**Shape-specific dense BF16/FP8 scheduling** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/kernels/linear/linear_bf16.cu; src/kernels/linear/fp8/shapes/; src/kernels/linear/fp8/fp8_launch.cuh.
- **Implementation:** Use model-free shape microbenchmarks, static inspection or pre-existing evidence to pick ONE candidate shape (record N,K,T,epilogue in child story E09-<shape>). Sweep row tiling/K split/warp/stage policy against existing kernel. Repeat independent child story for each additional shape; no global resweep in one change.
- **Required edge cases and failure behavior:** One shape child at a time: N/K/T boundaries and unsupported shape dispatch, T=1/2/3..16, non-multiple tiles/K tails, epilogues incl router/LM head, alignment/alias contract, zero/saturation/finite extremes, eager/graph. Shared scratch barriers and no restrict aliases. No generic performance conclusion from CTA count; retain original candidate selector.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Each child separately accepted/rejected with actual occupancy and whole-model evidence.
- **PRE-LIVE test IDs:** [E09-V01](../tests/05-kernels.md#e09-v01). 
- **FINAL-LIVE test IDs:** [E09-V02](../tests/05-kernels.md#e09-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E10A

**Repair experimental A8 coverage (F09)** · P2 · Conditional repair · NOT STARTED

- **Dependencies:** [QA01](01-foundation.md#qa01), [T03](02-correctness.md#t03).
- **Code/area:** src/kernels/linear/fp8/fp8_a8.cu; fp8_launch.cuh; fp8_shapes.h; src/kernels/linear/linear_fp8.cpp; src/model/forward.cpp.
- **Implementation:** Add/validate missing K=256,512,2048,4096,8192 (existing 384/640/2560/6144/10240). Reconcile all registry entries with quantizer; define explicit A16-only behavior for short/full heads. C++ RuntimeOptions path, not nonexistent CLI flag. Keep Auto A16.
- **Required edge cases and failure behavior:** Registry-driven enumeration of every advertised K including 256/512/2048/4096/8192 and existing widths; unknown K/shape, short/full head A16-only contract, missing values, zero scale/quantization extreme, T tails; forced A8 errors/fallback explicit before execution. Auto unchanged, compile all shapes and synthetic parity.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Required before any A8 experiment; no new precision default.
- **PRE-LIVE test IDs:** [E10A-V01](../tests/05-kernels.md#e10a-v01), [E10A-V02](../tests/05-kernels.md#e10a-v02). 
- **FINAL-LIVE test IDs:** None; no model-backed test in this story.
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E10B

**Selective A8 prefill evaluation** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06), [E10A](05-kernels.md#e10a).
- **Code/area:** src/kernels/linear/fp8/; src/model/forward.cpp.
- **Implementation:** Choose one measured hot projection/threshold at a time; evaluate explicit A8 vs A16 and quality, retain A16 default until passed.
- **Required edge cases and failure behavior:** Select one validated shape/threshold; test below/equal/above threshold, zero/near-zero scale, saturation and finite extremes, unsupported K fallback, graph/eager dispatch, A16 control untouched. Precision quality and actual throughput only final; never conflate microbench gain with model qualification.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Promote only if C-QUALITY and C-PERF, no global enablement by hardware support alone.
- **PRE-LIVE test IDs:** [E10B-V00](../tests/05-kernels.md#e10b-v00). 
- **FINAL-LIVE test IDs:** [E10B-V01](../tests/05-kernels.md#e10b-v01), [E10B-V02](../tests/05-kernels.md#e10b-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E14

**Retune existing auxiliary-stream overlap / targeted fusion** · P3 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/model/forward.cpp; src/model/step_graph.cpp; src/kernels/moe/moe_decode.cu.
- **Implementation:** Use model-free CUDA event/graph microbenchmarks and static review of existing shared/routed aux stream/event join; stage one plausible critical dependency/launch-gap candidate. One fusion/overlap change per child E14-<path>; no attempt to emulate unsupported PDL. Preserve event semantics.
- **Required edge cases and failure behavior:** Same-stream vs aux-stream, T1–8, repeated graph replay, delayed producer/consumer events, stream capture failure, zero contribution and cancellation/cleanup. Audit all synchronization edges, shared scratch lifetime and aliasing, no PDL emulation on SM89. Require deterministic numerical equivalence and no deadlocks before live critical-path proof.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Promote only if actual graph/eager critical-path improvement.
- **PRE-LIVE test IDs:** [E14-V01](../tests/05-kernels.md#e14-v01). 
- **FINAL-LIVE test IDs:** [E14-V02](../tests/05-kernels.md#e14-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

