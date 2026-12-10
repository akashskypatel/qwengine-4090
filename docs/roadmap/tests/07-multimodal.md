# Test specifications — Optional multimodal qualification and media

**Active baseline:** merged fork `0b9b3d4322f37c30a1ed979563d4670958eb2c56` (upstream `683d4fbe6715b3053f495cac34aac71e48eeb11a`). [Rebaseline decisions](../../reviews/UPSTREAM-4090-rebaseline.md) and [integration handoff](../../reviews/UPSTREAM-4090-next-handoff.md). Source presence is not build or runtime qualification. Historical T00 and review evidence are immutable, not current candidate evidence. QA01-MERGE must pass before further implementation turns; all real model loading/inference remains FINAL-LIVE after QA04. Do not reimplement inherited features; repair only demonstrated residual defects.

**Rebaseline:** Upstream's text/native Ada support does not implement audio helper, vision admission or native media portability. Keep these tasks and model-free fixtures; actual media weights remain deferred.

[Roadmap](../README.md) | [Domain tasks](../epics/07-multimodal.md) | [Shared validation protocol](../validation.md)

These are planned tests, not results. All start NOT RUN. **PRE-LIVE** cases are model-free and run during implementation/build verification. **FINAL-LIVE** cases are intentionally deferred until QA04 freezes the entire selected implementation scope; do not execute a model-dependent test earlier. See [live qualification](../live-qualification.md). Each test requires the pinned source and input fixtures, exact command/config/seed, actual observed values and exit status in its evidence record. Host/build tests may use mocks; physical GPU tests must actually execute on the named environment. C-NUM, C-DIST, C-QUALITY, C-MEM and C-PERF are defined in [validation.md](../validation.md). Fail conditions are disjunctive; all pass conditions must hold. Missing evidence/fixtures/hardware in an eligible phase => BLOCKED, never PASS. Before QA04, FINAL-LIVE remains DEFERRED-LIVE, not a failure or prerequisite for build readiness.

## MM01 — Supply or document transcription/FFmpeg contract (F11)

### MM01-V00

- **Phase:** PRE-LIVE. Model-free synthetic or mocked inputs only.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Verify media dependencies without model. Test helper discovery with stub subprocess/transcript, generated media and synthetic inputs; do not launch transcription model or encoder.
- **PASS:** Correct explicit unavailable/error and cleanup, no silent omission; helper model execution deferred.
- **FAIL:** Actual transcription/vision model load, missing explicit error or leaked subprocess.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### MM01-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** Mock present/absent helper, missing ffmpeg/ffprobe, nonzero exit, timeout, empty valid transcript, video with requested audio; verify capability and errors.
- **PASS:** Absent/failure explicit unavailable/error, valid empty distinct from failure, no silent audio omission; correct paths and cleanup.
- **FAIL:** Silent success with missing audio, unbounded subprocess or incorrect availability.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### MM01-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU/model.
- **Procedure / input:** Versioned audio/video fixtures with known transcript and interleaved MRoPE; test optional helper resource contention.
- **PASS:** Expected transcript contribution present, model/tool behavior correct, C-MEM; failure requests explicit and service remains healthy.
- **FAIL:** No audio despite requested modality, unqualified fixture skip or OOM.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## MM02 — Vision weight residency

### MM02-V00

- **Phase:** PRE-LIVE. Model-free synthetic or mocked inputs only.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Verify resident vs streamed vision layout with synthetic weights. Allocate synthetic vision blocks sized by layout, exercise DMA/aliasing and resident/streamed synthetic encoder kernel parity; build opt-in candidate.
- **PASS:** Exact plan, no wrong bytes/race or expert placement change; no real vision weights.
- **FAIL:** Layout/parity error, model load or hidden default.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### MM02-V01

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Same images across streamed vs resident weights, repeated image/text requests, capacity rejection.
- **PASS:** C-NUM/MRoPE parity, no stage alias corruption, admitted bytes exact, same expert count.
- **FAIL:** Vision parity, memory or residency failure.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### MM02-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Measure image TTFT, repeated-media latency, PCIe volume and text control.
- **PASS:** C-PERF media latency and C-MEM; no text p95 regression; otherwise retain streaming.
- **FAIL:** No end-to-end benefit or pressure on experts.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## MM03 — Tensor Core vision attention

### MM03-V00

- **Phase:** PRE-LIVE. Model-free synthetic or mocked inputs only.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Verify vision attention on synthetic patch tensors. Compile selected kernel; compare full-frame synthetic attention vs BF16 reference at patch tails/cap; use sanitizer where available.
- **PASS:** C-NUM and no unsafe splitting or workspace overflow; candidate disabled by default.
- **FAIL:** Numerical/spatial mismatch, OOB or real encoder load.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### MM03-V01

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Versioned vision fixtures and varied patch counts incl tails/8192; compare full-frame original encoder and new attention.
- **PASS:** C-NUM/C-QUALITY, no unsafe splitting or MRoPE change, no sanitizer errors.
- **FAIL:** Wrong spatial attention, fixture skip or precision failure.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### MM03-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Measure encoder time and end-to-end image TTFT plus memory peaks.
- **PASS:** C-PERF multimodal request latency and C-MEM, no text regression.
- **FAIL:** Kernel-only win, capacity loss or quality failure.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

