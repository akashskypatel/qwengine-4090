# Epic 07 — Optional multimodal qualification and media

[Roadmap](../README.md) | [Execution and dependencies](../execution.md) | [Validation rules](../validation.md) | [Domain test specifications](../tests/07-multimodal.md)

**Goal:** Qualify requested media behavior explicitly and optimize vision only when measurements justify it.

**Suggested owner role:** Multimodal / platform (unassigned). All stories initially NOT STARTED; dependencies are completion/decision gates, not calendar commitments. For optional experiments a rejected candidate may satisfy a decision dependency only with the baseline retained and evidence recorded. See execution.md for status rules.

**Epic acceptance:** required stories pass their applicable tests and shared gates; optional/experimental stories have an explicit evidence-backed disposition or remain deferred; never infer hardware qualification from host tests.

### MM01

**Supply or document transcription/FFmpeg contract (F11)** · P2 · Optional · NOT STARTED

- **Dependencies:** [T07](03-memory.md#t07), [T08](03-memory.md#t08), [QA01](01-foundation.md#qa01).
- **Code/area:** src/serve/media_loader.cpp; scripts/install.sh; README.md.
- **Implementation:** Package or document supported qwengine-transcribe helper version, ffmpeg/ffprobe, PATH/env discovery without developer absolute paths, capability report, errors/timeouts, optional GPU memory budget. Missing/failing audio helper must not silently omit requested audio. Text-only remains supported.
- **Acceptance:** Audio/video feature exposed only when dependencies and resource policy qualified.
- **Test IDs:** [MM01-V01](../tests/07-multimodal.md#mm01-v01), [MM01-V02](../tests/07-multimodal.md#mm01-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### MM02

**Vision weight residency** · P3 · Experiment · NOT STARTED

- **Dependencies:** [QA03](01-foundation.md#qa03), [T07](03-memory.md#t07), [T08](03-memory.md#t08).
- **Code/area:** src/model/vision_weights.cpp; src/model/vision_runner.cpp; src/model/runtime.cpp.
- **Implementation:** Opt-in device-resident vision weights if ledger allows (~851.8 MiB source estimate); compare existing streamed double buffer on repeated media. No expert eviction by default.
- **Acceptance:** Promote only for qualified multimodal profile with C-PERF and C-MEM.
- **Test IDs:** [MM02-V01](../tests/07-multimodal.md#mm02-v01), [MM02-V02](../tests/07-multimodal.md#mm02-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### MM03

**Tensor Core vision attention** · P3 · Experiment · NOT STARTED

- **Dependencies:** [QA03](01-foundation.md#qa03), [T07](03-memory.md#t07).
- **Code/area:** src/kernels/vision/vision_ops.cu; src/model/vision_runner.cpp; tests/test_vision_mrope.cu.
- **Implementation:** Separate experimental kernel, full-frame attention semantics preserved, BF16 reference, tile/resource sweeps only after profiling vision bottleneck.
- **Acceptance:** Promote only on qualified media workload, not a prerequisite for text.
- **Test IDs:** [MM03-V01](../tests/07-multimodal.md#mm03-v01), [MM03-V02](../tests/07-multimodal.md#mm03-v02).
- **Fail/stop:** Any applicable test FAIL or shared mandatory gate failure blocks completion. Missing required environment/fixture is BLOCKED. For experiments, absent significant benefit => REJECTED, retain control; no default change. See individual tests for specific fail conditions.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

