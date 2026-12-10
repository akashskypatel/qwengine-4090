# Epic 07 — Optional multimodal qualification and media

[Roadmap](../README.md) | [Tests](../tests/07-multimodal.md) | [Execution](../execution.md)

**Scope:** [Functional-only test policy](../../reviews/FUNCTIONAL-TEST-SCOPE.md) supersedes all previous procedural handoffs. Baseline merged 0b9b3d4; preserve inherited architecture support and existing substantive fixes. All model loading/inference deferred until QA04; no separate procedural qualification or trust-chain implementation. See [current implementation handoff](../../reviews/FUNCTIONAL-TEST-next-handoff.md).

**Goal:** Qualify requested media behavior explicitly and optimize vision only when measurements justify it.

Build normally and execute the applicable functional PRE-LIVE checks. FINAL-LIVE tests are deferred, not implementation prerequisites. A required functional failure blocks the affected change; optional candidates can be rejected. Reuse actual assertions/results, not repeated paperwork. No procedural test requirements.

### MM01

**Supply or document transcription/FFmpeg contract (F11)** · P2 · Optional · NOT STARTED

- **Dependencies:** [T07](03-memory.md#t07), [T08](03-memory.md#t08), [QA01](01-foundation.md#qa01).
- **Code/area:** src/serve/media_loader.cpp; scripts/install.sh; README.md.
- **Implementation:** Package or document supported qwengine-transcribe helper version, ffmpeg/ffprobe, PATH/env discovery without developer absolute paths, capability report, errors/timeouts, optional GPU memory budget. Missing/failing audio helper must not silently omit requested audio. Text-only remains supported.
- **Functional edge cases:** Missing/incorrect version helper, ffmpeg/ffprobe absent, empty valid transcript vs error, corrupt/zero-duration media, invalid path, Unicode/space quoting, timeout/exit signal/cancel/cleanup, concurrent requests, no silent omission of requested audio. Mock subprocess before freeze; real transcription model final only and budget accounted.
- **Acceptance:** Audio/video feature exposed only when dependencies and resource policy qualified.
- **PRE-LIVE tests:** [MM01-V01](../tests/07-multimodal.md#mm01-v01)
- **FINAL-LIVE tests:** [MM01-V02](../tests/07-multimodal.md#mm01-v02)

### MM02

**Vision weight residency** · P3 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06), [T07](03-memory.md#t07), [T08](03-memory.md#t08).
- **Code/area:** src/model/vision_weights.cpp; src/model/vision_runner.cpp; src/model/runtime.cpp.
- **Implementation:** Opt-in device-resident vision weights if ledger allows (~851.8 MiB source estimate); compare existing streamed double buffer on repeated media. No expert eviction by default.
- **Functional edge cases:** Zero/insufficient/exact vision residency budget, multiple frames, repeated mixed text/vision, failed/partial load, stage scratch reuse, delayed DMA/consumer events and cleanup. Same packed/precision weights and encoder outputs with synthetic buffers; no expert eviction by default. Real image latency/quality final only.
- **Acceptance:** Promote only for qualified multimodal profile with C-PERF and C-MEM.
- **PRE-LIVE tests:** [MM02-V00](../tests/07-multimodal.md#mm02-v00)
- **FINAL-LIVE tests:** [MM02-V01](../tests/07-multimodal.md#mm02-v01), [MM02-V02](../tests/07-multimodal.md#mm02-v02)

### MM03

**Tensor Core vision attention** · P3 · Experiment · NOT STARTED

- **Dependencies:** [QA02](01-foundation.md#qa02), [T03](02-correctness.md#t03), [T06](03-memory.md#t06), [T07](03-memory.md#t07).
- **Code/area:** src/kernels/vision/vision_ops.cu; src/model/vision_runner.cpp; tests/test_vision_mrope.cu.
- **Implementation:** Separate experimental kernel, full-frame attention semantics preserved, BF16 reference, tile/resource sweeps using model-free synthetic vision profiling or prior evidence before freeze.
- **Functional edge cases:** Patch counts 0/1/tile±1/8192, odd grid and multiple frames, full-frame mask semantics, finite/extreme QKV, empty attention normalization, shared scratch reuse and MRoPE state; independent BF16/CPU oracle and bounded fixture parsing. No unsafe frame splitting or quality/default promotion until real fixture final tests. Review carry-forward: test nonzero K, multiple Q/indexer heads, nonrotary components and untouched sentinel regions; enforce checked input buffer lengths and full-frame grid/merge contract. Real model parity remains FINAL-LIVE.
- **Acceptance:** Promote only on qualified media workload, not a prerequisite for text.
- **PRE-LIVE tests:** [MM03-V00](../tests/07-multimodal.md#mm03-v00)
- **FINAL-LIVE tests:** [MM03-V01](../tests/07-multimodal.md#mm03-v01), [MM03-V02](../tests/07-multimodal.md#mm03-v02)
