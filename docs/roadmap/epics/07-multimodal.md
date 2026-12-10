# Epic 07 — Optional multimodal qualification and media

[Roadmap](../README.md) | [Execution and dependencies](../execution.md) | [Validation rules](../validation.md) | [Domain test specifications](../tests/07-multimodal.md)

**Active baseline:** merged fork `0b9b3d4322f37c30a1ed979563d4670958eb2c56` (upstream `683d4fbe6715b3053f495cac34aac71e48eeb11a`). [Rebaseline decisions](../../reviews/UPSTREAM-4090-rebaseline.md) and [integration handoff](../../reviews/UPSTREAM-4090-next-handoff.md). Source presence is not build or runtime qualification. Historical T00 and review evidence are immutable, not current candidate evidence. QA01-MERGE must pass before further implementation turns; all real model loading/inference remains FINAL-LIVE after QA04. Do not reimplement inherited features; repair only demonstrated residual defects.

**Rebaseline:** Upstream's text/native Ada support does not implement audio helper, vision admission or native media portability. Keep these tasks and model-free fixtures; actual media weights remain deferred.

**Goal:** Qualify requested media behavior explicitly and optimize vision only when measurements justify it.

**Suggested owner role:** Multimodal / platform (unassigned). Live story status is authoritative in [backlog](../backlog.md); inherited source is not automatically BUILD VERIFIED. **Implementation dependencies are BUILD VERIFIED gates, not live qualification decisions.** All model loading, actual inference, full-model benchmarks and model-backed tests are FINAL-LIVE only, after [QA04](01-foundation.md#qa04). PRE-LIVE work uses source review, host/build checks and synthetic/model-free GPU kernels. Any profiling used to choose candidate implementations before freeze must be synthetic or pre-existing evidence. See [execution rules](../execution.md) and [live qualification](../live-qualification.md).

**Epic acceptance:** first complete all in-scope implementation and PRE-LIVE tests; mark BUILD VERIFIED, not DONE/ACCEPTED. Only after QA04 opens FINAL-LIVE may the associated model-backed tests determine DONE/ACCEPTED/REJECTED. No new substantive implementation may occur inside the live window; failure requiring code changes closes the window and returns to build verification. Synthetic GPU results do not establish model qualification.


**Mandatory edge-case implementation contract:** The task-specific edge cases below are acceptance requirements, not suggestions. Implement them against the actual production interfaces (or a real shared contract with injected dependencies), add independently named assertions and negative cases to the linked test IDs or explicit child tests, and record expected vs actual results. For PRE-LIVE use synthetic/mock inputs; do not load actual models. Model-backed cases remain FINAL-LIVE after QA04. Check [review carry-forward register](../../reviews/carry-forward.md) and [review workflow](../../reviews/README.md); unresolved applicable findings block BUILD VERIFIED. No test may pass on missing assertions, intermittent failure, or a different artifact. Do not weaken thresholds or label a correctness failure environmental without causal evidence.

### MM01

**Supply or document transcription/FFmpeg contract (F11)** · P2 · Optional · NOT STARTED

- **Dependencies:** [T07](03-memory.md#t07), [T08](03-memory.md#t08), [QA01](01-foundation.md#qa01).
- **Code/area:** src/serve/media_loader.cpp; scripts/install.sh; README.md.
- **Implementation:** Package or document supported qwengine-transcribe helper version, ffmpeg/ffprobe, PATH/env discovery without developer absolute paths, capability report, errors/timeouts, optional GPU memory budget. Missing/failing audio helper must not silently omit requested audio. Text-only remains supported.
- **Required edge cases and failure behavior:** Missing/incorrect version helper, ffmpeg/ffprobe absent, empty valid transcript vs error, corrupt/zero-duration media, invalid path, Unicode/space quoting, timeout/exit signal/cancel/cleanup, concurrent requests, no silent omission of requested audio. Mock subprocess before freeze; real transcription model final only and budget accounted.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Audio/video feature exposed only when dependencies and resource policy qualified.
- **PRE-LIVE test IDs:** [MM01-V00](../tests/07-multimodal.md#mm01-v00), [MM01-V01](../tests/07-multimodal.md#mm01-v01). 
- **FINAL-LIVE test IDs:** [MM01-V02](../tests/07-multimodal.md#mm01-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### MM02

**Vision weight residency** · P3 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06), [T07](03-memory.md#t07), [T08](03-memory.md#t08).
- **Code/area:** src/model/vision_weights.cpp; src/model/vision_runner.cpp; src/model/runtime.cpp.
- **Implementation:** Opt-in device-resident vision weights if ledger allows (~851.8 MiB source estimate); compare existing streamed double buffer on repeated media. No expert eviction by default.
- **Required edge cases and failure behavior:** Zero/insufficient/exact vision residency budget, multiple frames, repeated mixed text/vision, failed/partial load, stage scratch reuse, delayed DMA/consumer events and cleanup. Same packed/precision weights and encoder outputs with synthetic buffers; no expert eviction by default. Real image latency/quality final only.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Promote only for qualified multimodal profile with C-PERF and C-MEM.
- **PRE-LIVE test IDs:** [MM02-V00](../tests/07-multimodal.md#mm02-v00). 
- **FINAL-LIVE test IDs:** [MM02-V01](../tests/07-multimodal.md#mm02-v01), [MM02-V02](../tests/07-multimodal.md#mm02-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

### MM03

**Tensor Core vision attention** · P3 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06), [T07](03-memory.md#t07).
- **Code/area:** src/kernels/vision/vision_ops.cu; src/model/vision_runner.cpp; tests/test_vision_mrope.cu.
- **Implementation:** Separate experimental kernel, full-frame attention semantics preserved, BF16 reference, tile/resource sweeps using model-free synthetic vision profiling or prior evidence before freeze.
- **Required edge cases and failure behavior:** Patch counts 0/1/tile±1/8192, odd grid and multiple frames, full-frame mask semantics, finite/extreme QKV, empty attention normalization, shared scratch reuse and MRoPE state; independent BF16/CPU oracle and bounded fixture parsing. No unsafe frame splitting or quality/default promotion until real fixture final tests. Review carry-forward: test nonzero K, multiple Q/indexer heads, nonrotary components and untouched sentinel regions; enforce checked input buffer lengths and full-frame grid/merge contract. Real model parity remains FINAL-LIVE.
- **Build readiness:** implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes. Retain opt-in variants and unchanged controls; do not require actual-model evidence before freeze.
- **Final acceptance:** Promote only on qualified media workload, not a prerequisite for text.
- **PRE-LIVE test IDs:** [MM03-V00](../tests/07-multimodal.md#mm03-v00). 
- **FINAL-LIVE test IDs:** [MM03-V01](../tests/07-multimodal.md#mm03-v01), [MM03-V02](../tests/07-multimodal.md#mm03-v02).
- **Fail/stop:** Any applicable PRE-LIVE failure blocks BUILD VERIFIED. FINAL-LIVE tests remain DEFERRED-LIVE until QA04 and do not block build readiness. At final qualification, FAIL blocks DONE/ACCEPTED; absent significant benefit => REJECTED, retain control; missing eligible hardware/fixture => BLOCKED. No default change or live qualification during implementation.
- **Evidence/rollback:** Link task commit/PR, raw test logs, baseline/candidate manifests, measured outputs and decision; revert isolated change or leave candidate disabled if it fails. No unrelated changes.

