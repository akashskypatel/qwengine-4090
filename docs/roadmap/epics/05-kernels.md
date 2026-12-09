# Epic 05 — SM89 CUDA kernel performance

[Roadmap](../README.md) | [Execution and dependencies](../execution.md) | [Validation rules](../validation.md) | [Domain test specifications](../tests/05-kernels.md)

**Goal:** Profile first, test one kernel family/variant at a time; keep current schedules as controls.

**Suggested owner role:** CUDA performance (unassigned). All stories initially NOT STARTED; dependencies are completion/decision gates, not calendar commitments. For optional experiments a rejected candidate may satisfy a decision dependency only with the baseline retained and evidence recorded. See execution.md for status rules.

**Epic acceptance:** required stories pass their applicable tests and shared gates; optional/experimental stories have an explicit evidence-backed disposition or remain deferred; never infer hardware qualification from host tests.

### E03

**GR FuseRows=2 variant on 128 SMs** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA03](01-foundation.md#qa03).
- **Code/area:** src/kernels/gr/gr.cu; tests/test_ple_and_kernels.cu.
- **Implementation:** Introduce selectable FuseRows=2 alongside 4, handle T=1/2 explicit cases and T=3..16, injection both modes; dispatch by measured device/workload rather than SM89 alone. Capture CTA count, duplicate input reads, register/spill data.
- **Acceptance:** Keep only if C-PERF whole-step and C-NUM; no blanket claim 128 CTAs doubles speed.
- **Test IDs:** [E03-V01](../tests/05-kernels.md#e03-v01), [E03-V02](../tests/05-kernels.md#e03-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E04

**Balanced QSA split partition and policy** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA03](01-foundation.md#qa03).
- **Code/area:** src/kernels/qsa/attention.cu; src/kernels/qsa/qsa_common.cuh; src/model/workspace.cpp.
- **Implementation:** Implement balanced chunk ranges with no gaps/overlap and policy by selected keys, KV heads, width, merge cost, actual SM count. Compare 16/32/33/64 splits; update workspace sizing. Do not raise cap alone (65 chunks otherwise only 33 useful splits).
- **Acceptance:** Promote measured context-aware split policy only.
- **Test IDs:** [E04-V01](../tests/05-kernels.md#e04-v01), [E04-V02](../tests/05-kernels.md#e04-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E05

**Background GDN fold CTA sweep** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA03](01-foundation.md#qa03).
- **Code/area:** src/model/step_graph.cpp; src/kernels/gdn/recurrent.cuh.
- **Implementation:** Compare 86/96/128 CTA grid-stride folds; measure actual concurrency with foreground (grid does not reserve SMs), event dependencies, state equivalence.
- **Acceptance:** Select only measured improvement on verify critical path.
- **Test IDs:** [E05-V01](../tests/05-kernels.md#e05-v01), [E05-V02](../tests/05-kernels.md#e05-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E06A

**NVFP4 MoE up projection tuning** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA03](01-foundation.md#qa03).
- **Code/area:** src/kernels/moe/moe_decode.cu; src/kernels/common/nvfp4_codec.cuh; tests/test_nvfp4_moe.cu.
- **Implementation:** Isolate up kernel variant: evaluate register-only FP4 decode, warp counts, tile/pipeline choices and shared decoded weights only if profile warrants. Keep original packed E2M1+scales, no expanded experts. Inspect SASS and ptxas.
- **Acceptance:** One independently reviewable up variant; default changes only after C-PERF.
- **Test IDs:** [E06A-V01](../tests/05-kernels.md#e06a-v01), [E06A-V02](../tests/05-kernels.md#e06a-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E06B

**NVFP4 MoE down/combine tuning** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA03](01-foundation.md#qa03), [E06A](05-kernels.md#e06a).
- **Code/area:** src/kernels/moe/moe_decode.cu; tests/test_nvfp4_moe.cu; src/model/forward.cpp.
- **Implementation:** Using accepted up variant or unchanged baseline if rejected, sweep output tile/warp partition (current 512 threads/CTA), expert dedup across verify positions, reduction order and fused residual. Do not change up in same task.
- **Acceptance:** One isolated down/combine variant; preserve routing and shared-expert contribution.
- **Test IDs:** [E06B-V01](../tests/05-kernels.md#e06b-v01), [E06B-V02](../tests/05-kernels.md#e06b-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E07

**GDN internal prefill slice policy** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA03](01-foundation.md#qa03), [T06](03-memory.md#t06).
- **Code/area:** src/kernels/gdn/prefill.cu; src/model/workspace.cpp; tests/test_ple_and_kernels.cu.
- **Implementation:** Benchmark internal caps 2048/4096/8192 separately from outer prefill chunk. Keep layout and execution caps aligned; measure total aliased peak, scan/prepare grids and tail state.
- **Acceptance:** Only promote if prompt latency improves without unintended residency loss.
- **Test IDs:** [E07-V01](../tests/05-kernels.md#e07-v01), [E07-V02](../tests/05-kernels.md#e07-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E08

**MoE internal prefill slice policy** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA03](01-foundation.md#qa03), [T06](03-memory.md#t06), [T01](02-correctness.md#t01).
- **Code/area:** src/kernels/moe/moe_prefill.cu; src/model/workspace.cpp; tests/test_nvfp4_moe.cu; tests/test_hybrid_moe.cu.
- **Implementation:** Tune internal grouped GEMM slice independently (2048/4096/8192) and routing tile caps; keep workspace layout same source of truth, test offload boundary without changing ownership.
- **Acceptance:** Promote only if prompt latency improves with preserved placement and correct routing.
- **Test IDs:** [E08-V01](../tests/05-kernels.md#e08-v01), [E08-V02](../tests/05-kernels.md#e08-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E09

**Shape-specific dense BF16/FP8 scheduling** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA03](01-foundation.md#qa03).
- **Code/area:** src/kernels/linear/linear_bf16.cu; src/kernels/linear/fp8/shapes/; src/kernels/linear/fp8/fp8_launch.cuh.
- **Implementation:** Use profile to pick ONE hot shape (record N,K,T,epilogue in child story E09-<shape>). Sweep row tiling/K split/warp/stage policy against existing kernel. Repeat independent child story for each additional shape; no global resweep in one change.
- **Acceptance:** Each child separately accepted/rejected with actual occupancy and whole-model evidence.
- **Test IDs:** [E09-V01](../tests/05-kernels.md#e09-v01), [E09-V02](../tests/05-kernels.md#e09-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E10A

**Repair experimental A8 coverage (F09)** · P2 · Conditional repair · NOT STARTED

- **Dependencies:** [QA01](01-foundation.md#qa01), [T03](02-correctness.md#t03).
- **Code/area:** src/kernels/linear/fp8/fp8_a8.cu; fp8_launch.cuh; fp8_shapes.h; src/kernels/linear/linear_fp8.cpp; src/model/forward.cpp.
- **Implementation:** Add/validate missing K=256,512,2048,4096,8192 (existing 384/640/2560/6144/10240). Reconcile all registry entries with quantizer; define explicit A16-only behavior for short/full heads. C++ RuntimeOptions path, not nonexistent CLI flag. Keep Auto A16.
- **Acceptance:** Required before any A8 experiment; no new precision default.
- **Test IDs:** [E10A-V01](../tests/05-kernels.md#e10a-v01), [E10A-V02](../tests/05-kernels.md#e10a-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E10B

**Selective A8 prefill evaluation** · P2 · Experiment · NOT STARTED

- **Dependencies:** [QA03](01-foundation.md#qa03), [E10A](05-kernels.md#e10a).
- **Code/area:** src/kernels/linear/fp8/; src/model/forward.cpp.
- **Implementation:** Choose one measured hot projection/threshold at a time; evaluate explicit A8 vs A16 and quality, retain A16 default until passed.
- **Acceptance:** Promote only if C-QUALITY and C-PERF, no global enablement by hardware support alone.
- **Test IDs:** [E10B-V01](../tests/05-kernels.md#e10b-v01), [E10B-V02](../tests/05-kernels.md#e10b-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### E14

**Retune existing auxiliary-stream overlap / targeted fusion** · P3 · Experiment · NOT STARTED

- **Dependencies:** [QA03](01-foundation.md#qa03), [T03](02-correctness.md#t03).
- **Code/area:** src/model/forward.cpp; src/model/step_graph.cpp; src/kernels/moe/moe_decode.cu.
- **Implementation:** Profile existing shared/routed aux stream/event join; isolate remaining critical dependency or launch gap. One fusion/overlap change per child E14-<path>; no attempt to emulate unsupported PDL. Preserve event semantics.
- **Acceptance:** Promote only if actual graph/eager critical-path improvement.
- **Test IDs:** [E14-V01](../tests/05-kernels.md#e14-v01), [E14-V02](../tests/05-kernels.md#e14-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

