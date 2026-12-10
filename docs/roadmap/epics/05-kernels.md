# Epic 05 — SM89 CUDA kernel performance

[Roadmap](../README.md) | [Tests](../tests/05-kernels.md) | [Execution](../execution.md)

**Scope:** [Functional-only test policy](../../reviews/FUNCTIONAL-TEST-SCOPE.md) supersedes all previous procedural handoffs. Baseline merged 0b9b3d4; preserve inherited architecture support and existing substantive fixes. All model loading/inference deferred until QA04; no separate procedural qualification or trust-chain implementation. See [current implementation handoff](../../reviews/FUNCTIONAL-TEST-next-handoff.md).

**Goal:** Profile first, test one kernel family/variant at a time; keep current schedules as controls.

Build normally and execute the applicable functional PRE-LIVE checks. FINAL-LIVE tests are deferred, not implementation prerequisites. A required functional failure blocks the affected change; optional candidates can be rejected. Reuse actual assertions/results, not repeated paperwork. No procedural test requirements.

### E03

**Qualify inherited Ada GR dispatch; optional threshold tuning** · P2 · Experiment · REBASELINED — NOT VERIFIED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/kernels/gr/gr.cu; tests/test_ple_and_kernels.cu.
- **Implementation:** Retain inherited dispatch_norm_down_cta: CtaRows=2 at T<=8 (special T1/T2), 4 at T9..16, and cluster path on supported devices. Actual Forward::gr_front on pre-SM90 fuses only T<=2, with unfused gr_norm + dense for T>=3. Validate actual dispatch and both paths; do not implement two-row kernel again. Only if model-free evidence justifies, prebuild one opt-in threshold/row-policy candidate (e.g. T3..8) with unchanged control, record launch shape/registers/spills and exact parity. No mandatory additional variant.
- **Functional edge cases:** T=0/17 reject, T1/2 fused, T3/8/9/16 default unfused on Ada and direct inherited CTA kernel when exercised, both injection modes, odd/tail supported sizes, zero/tiny RMS, finite extremes, pointer alignment/alias, eager/graph replay. Compare actual 128/64-CTA path to independent unfused reference; no shared scratch race, no cluster on SM89, no claim CTA count equals speed. Only selected threshold experiment opt-in.
- **Acceptance:** Inherited path C-NUM and launch/graph correctness; baseline throughput recorded in QA03. If an additional variant is selected, promote only with C-PERF and C-NUM; otherwise no extra implementation or improvement requirement.
- **PRE-LIVE tests:** [E03-V01](../tests/05-kernels.md#e03-v01)
- **FINAL-LIVE tests:** [E03-V02](../tests/05-kernels.md#e03-v02)

### E04

**Balanced QSA split partition and policy** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/kernels/qsa/attention.cu; src/kernels/qsa/qsa_common.cuh; src/model/workspace.cpp.
- **Implementation:** Implement balanced chunk ranges with no gaps/overlap and policy by selected keys, KV heads, width, merge cost, actual SM count. Compare 16/32/33/64 splits; update workspace sizing. Do not raise cap alone (65 chunks otherwise only 33 useful splits).
- **Functional edge cases:** Key counts 0/1/31/32/33/2047/2048/2049/2050/2051, odd chunk counts and split>chunks, width1–16, two KV heads, sparse duplicate/invalid index policy, all-masked case and zero denominator. Exact cover with no empty splits when possible, bounded workspace including merge, finite results and reference parity in K8V8/K8V4/BF16; avoid cap-only improvement.
- **Acceptance:** Promote measured context-aware split policy only.
- **PRE-LIVE tests:** [E04-V01](../tests/05-kernels.md#e04-v01)
- **FINAL-LIVE tests:** [E04-V02](../tests/05-kernels.md#e04-v02)

### E05

**Background GDN fold CTA sweep** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/model/step_graph.cpp; src/kernels/gdn/recurrent.cuh.
- **Implementation:** Compare 86/96/128 CTA grid-stride folds; measure actual concurrency with foreground (grid does not reserve SMs), event dependencies, state equivalence.
- **Functional edge cases:** Grid sizes 86/96/128, grid-stride tails, empty/rejected width, accept/reject/rollback state, repeated graph replay, background fold and foreground event ordering. No race on reusable shared scratch/state, no dropped/duplicated updates, prove actual overlap not assumed exclusive SM reservation; synthetic correctness before live timing.
- **Acceptance:** Select only measured improvement on verify critical path.
- **PRE-LIVE tests:** [E05-V01](../tests/05-kernels.md#e05-v01)
- **FINAL-LIVE tests:** [E05-V02](../tests/05-kernels.md#e05-v02)

### E06A

**Qualify inherited PRMT NVFP4 MoE up; optional residual tuning** · P2 · Experiment · REBASELINED — NOT VERIFIED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/kernels/moe/moe_decode.cu; src/kernels/common/nvfp4_codec.cuh; tests/test_nvfp4_moe.cu.
- **Implementation:** Use inherited PRMT software E2M1 unpack and register BF16 MMA on SM89, hardware NVFP4 on SM120a. Reuse upstream test_nvfp4_moe codec parity (256 byte patterns and quantization boundary cases) plus independent reference. Do not reimplement software decoding or expand packed experts. Only profile-supported residual up warp/tile/pipeline candidate may be staged before freeze; preserve upstream up/down controls independently.
- **Functional edge cases:** All 16 E2M1 codes, subnormal/zero/signed-zero and extreme legal scales, repeated and all-distinct routes, T1–8 and tile tails, zero expert contribution, shared/routed path, input alignment and aliasing, graph replay. Exact decode mapping, finite reference parity, no expanded global expert storage or resource overflow. Use independent CPU codec oracle.
- **Acceptance:** Inherited up/codec correctness accepted after synthetic tests; any justified opt-in residual up variant separately gated by C-PERF/C-MEM/C-NUM. No forced variant or duplicate codec work.
- **PRE-LIVE tests:** [E06A-V01](../tests/05-kernels.md#e06a-v01)
- **FINAL-LIVE tests:** [E06A-V02](../tests/05-kernels.md#e06a-v02)

### E06B

**Qualify inherited Ada MoE down/combine; optional residual tuning** · P2 · Experiment · REBASELINED — NOT VERIFIED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06), [E06A](05-kernels.md#e06a).
- **Code/area:** src/kernels/moe/moe_decode.cu; tests/test_nvfp4_moe.cu; src/model/forward.cpp.
- **Implementation:** Use inherited pre-SM90 use_par2 schedule (2 experts in flight, 8 warps/256 threads) rather than old 512-thread assumption; cluster-capable control retains DOWN_PAR=4 (16 warps/512 threads). Verify same/distinct routes and shared/residual combine in eager/graph. Only if synthetic evidence warrants, stage one isolated down/combine candidate (tile/partition/dedup/reduction), with current up and down control; do not recreate par2 or require separate up change.
- **Functional edge cases:** T1–8, maximum distinct routes vs duplicated routes, all shared contribution, residual injection on/off, cancellation and tails, reduction order and index bounds. Assert inherited SM89 256-thread dispatch vs retained 512-thread cluster-capable control; no duplicated schedule. Exact route identity/weight contribution once, no invalid scratch reuse or in-place restrict violation; preserve inherited up/down baseline; if a residual up variant was selected, keep it independently selectable.
- **Acceptance:** Inherited down/combine routing and numeric parity; optional residual variant must preserve contribution once and pass C-PERF/C-MEM. No mandatory new variant.
- **PRE-LIVE tests:** [E06B-V01](../tests/05-kernels.md#e06b-v01)
- **FINAL-LIVE tests:** [E06B-V02](../tests/05-kernels.md#e06b-v02)

### E07

**GDN internal prefill slice policy** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/kernels/gdn/prefill.cu; src/model/workspace.cpp; tests/test_ple_and_kernels.cu.
- **Implementation:** Benchmark internal caps 2048/4096/8192 separately from outer prefill chunk. Keep layout and execution caps aligned; measure total aliased peak, scan/prepare grids and tail state.
- **Functional edge cases:** Outer vs internal chunk boundaries 2047/2048/2049, 4095/4096/4097, 8191/8192 and remainder 1, zero/no-op, recurrence/conv state carry and cancellation/restart. Compare chunked vs direct full synthetic reference including final state; no scratch alias overlap or change to residency budget.
- **Acceptance:** Only promote if prompt latency improves without unintended residency loss.
- **PRE-LIVE tests:** [E07-V01](../tests/05-kernels.md#e07-v01)
- **FINAL-LIVE tests:** [E07-V02](../tests/05-kernels.md#e07-v02)

### E08

**MoE internal prefill slice policy** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06), [T01](02-correctness.md#t01).
- **Code/area:** src/kernels/moe/moe_prefill.cu; src/model/workspace.cpp; tests/test_nvfp4_moe.cu; tests/test_hybrid_moe.cu.
- **Implementation:** Tune internal grouped GEMM slice independently (2048/4096/8192) and routing tile caps; keep workspace layout same source of truth, test offload boundary without changing ownership.
- **Functional edge cases:** T35, 96/97,127/128/129,511/512/513,2047/2048/2049,4095/4096/4097 and tail; routing duplicates/distinct, all cache modes and full-resident, F01 repeated layer, buffer event reuse across slices, zero tokens. No incorrect weights/routes or OOB; layout and runtime slice use same cap and budget.
- **Acceptance:** Promote only if prompt latency improves with preserved placement and correct routing.
- **PRE-LIVE tests:** [E08-V01](../tests/05-kernels.md#e08-v01)
- **FINAL-LIVE tests:** [E08-V02](../tests/05-kernels.md#e08-v02)

### E09

**Retune only residual dense BF16/FP8 shape bottlenecks** · P2 · Experiment · REBASELINED — NOT VERIFIED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/kernels/linear/linear_bf16.cu; src/kernels/linear/fp8/shapes/; src/kernels/linear/fp8/fp8_launch.cuh.
- **Implementation:** Merged [2048,4096] GrWrite includes pre-SM90 512-CTA GemvPreSm90 at T1 and existing width-specific SIMT/K-split schedule. Do not duplicate it. Use actual SM89 model-free profile/static evidence to pick one remaining bottleneck (N,K,T,epilogue child E09-<shape>), compare against inherited exact schedule. No global resweep or mandatory change to already supplied shape.
- **Functional edge cases:** One shape child at a time: N/K/T boundaries and unsupported shape dispatch, T=1/2/3..16, inherited [2048,4096] GrWrite pre-SM90 512-CTA path, non-multiple tiles/K tails, epilogues incl router/LM head, alignment/alias contract, zero/saturation/finite extremes, eager/graph. Shared scratch barriers and no restrict aliases. No generic performance conclusion from CTA count; retain original candidate selector.
- **Acceptance:** Each child separately accepted/rejected with actual occupancy and whole-model evidence.
- **PRE-LIVE tests:** [E09-V01](../tests/05-kernels.md#e09-v01)
- **FINAL-LIVE tests:** [E09-V02](../tests/05-kernels.md#e09-v02)

### E10A

**Complete advertised A8 quantizer coverage (F09)** · P2 · Conditional repair · NOT STARTED

- **Dependencies:** [QA01](01-foundation.md#qa01), [T03](02-correctness.md#t03).
- **Code/area:** src/kernels/linear/fp8/fp8_a8.cu; fp8_launch.cuh; fp8_shapes.h; src/kernels/linear/linear_fp8.cpp; src/model/forward.cpp.
- **Implementation:** Keep inherited architecture capability guard (FP8 MMA requires SM89+; Ampere Auto/A16, forced A8 rejects). Quantizer still only implements K=384/640/2560/6144/10240; compare actual registry by (N,K,epilogue) and complete missing K=256/512/2048/4096/8192 only for advertised A8 paths, or explicitly remove unsupported entry from A8 capability. Full and short heads have A16-only contracts; check Forward full-vocab Auto override and forced-A8 draft path. Retain Auto A16 until selected experiment qualifies; no new generic hardware dispatch or nonexistent CLI flag.
- **Functional edge cases:** Actual advertised K and epilogue/shape list vs quantizer, SM86 forced A8 early reject, SM89+ supported forced path, A16-only full/short head explicit fallback/error (before execution), unknown K/epilogue, width tails, zero scale, finite/saturation extremes and mixed architecture selected device. No unsupported-K failure after admission, no Auto precision change; actual synthetic parity.
- **Acceptance:** Required before any A8 experiment; no new precision default.
- **PRE-LIVE tests:** [E10A-V01](../tests/05-kernels.md#e10a-v01), [E10A-V02](../tests/05-kernels.md#e10a-v02)
- **FINAL-LIVE tests:** None.

### E10B

**Selective A8 prefill evaluation after coverage repair** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06), [E10A](05-kernels.md#e10a).
- **Code/area:** src/kernels/linear/fp8/; src/model/forward.cpp.
- **Implementation:** Use inherited architecture-aware A8/A16 selector and E10A completed coverage. Choose one measured hot projection/threshold at a time; on SM89 compare explicit A8 vs A16 and quality, retain A16 Auto unless qualified. No repeated introduction of capability dispatch.
- **Functional edge cases:** Select one validated shape/threshold; test below/equal/above threshold, zero/near-zero scale, saturation and finite extremes, unsupported K fallback, graph/eager dispatch, A16 control untouched. Precision quality and actual throughput only final; never conflate microbench gain with model qualification.
- **Acceptance:** Promote only if C-QUALITY and C-PERF, no global enablement by hardware support alone.
- **PRE-LIVE tests:** [E10B-V00](../tests/05-kernels.md#e10b-v00)
- **FINAL-LIVE tests:** [E10B-V01](../tests/05-kernels.md#e10b-v01), [E10B-V02](../tests/05-kernels.md#e10b-v02)

### E14

**Retune existing auxiliary-stream overlap / targeted fusion** · P3 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06).
- **Code/area:** src/model/forward.cpp; src/model/step_graph.cpp; src/kernels/moe/moe_decode.cu.
- **Implementation:** Use model-free CUDA event/graph microbenchmarks and static review of existing shared/routed aux stream/event join; stage one plausible critical dependency/launch-gap candidate. One fusion/overlap change per child E14-<path>; no attempt to emulate unsupported PDL. Preserve event semantics.
- **Functional edge cases:** Same-stream vs aux-stream, T1–8, repeated graph replay, delayed producer/consumer events, stream capture failure, zero contribution and cancellation/cleanup. Audit all synchronization edges, shared scratch lifetime and aliasing, no PDL emulation on SM89. Require deterministic numerical equivalence and no deadlocks before live critical-path proof.
- **Acceptance:** Promote only if actual graph/eager critical-path improvement.
- **PRE-LIVE tests:** [E14-V01](../tests/05-kernels.md#e14-v01)
- **FINAL-LIVE tests:** [E14-V02](../tests/05-kernels.md#e14-v02)
