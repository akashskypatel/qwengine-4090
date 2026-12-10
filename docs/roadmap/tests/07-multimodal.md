# Test specifications — Optional multimodal qualification and media

[Roadmap](../README.md) | [Domain tasks](../epics/07-multimodal.md) | [Functional acceptance gates](../validation.md) | [Scope decisions](../../reviews/FUNCTIONAL-TEST-SCOPE.md)

Only substantive functional, numerical, memory, platform and performance tests below are required. PRE-LIVE uses model-free host/synthetic GPU inputs. FINAL-LIVE actual model loading/inference remains deferred until QA04. Reuse a single actual result for overlapping assertions; no duplicate run merely for a test ID. Record command/config, observed result and relevant error or metrics once. A failed or missing required functional assertion is not a pass. Optional experiments run only if selected.

## MM01 — Supply or document transcription/FFmpeg contract (F11)

### MM01-V01

- **Phase:** PRE-LIVE.
- **Environment:** Host, stub helper/generated media.
- **Procedure / input:** Actual media loader/subprocess discovery with generated media and stub transcript: present/absent helper, ffmpeg/ffprobe, invalid/corrupt media, spaces/Unicode, nonzero child, timeout/cancel, valid empty transcript vs failure, video with requested audio, cleanup. No actual transcription model.
- **PASS:** Correct transcript/capability/error and cleanup; no silent omission or orphan child.
- **FAIL:** Missing requested audio hidden, wrong args, timeout leak or invalid media accepted.

### MM01-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU/model.
- **Procedure / input:** Versioned audio/video fixtures with known transcript and interleaved MRoPE; test optional helper resource contention.
- **PASS:** Expected transcript contribution present, model/tool behavior correct, C-MEM; failure requests explicit and service remains healthy.
- **FAIL:** No audio despite requested modality, unqualified fixture skip or OOM.

## MM02 — Vision weight residency

### MM02-V00

- **Phase:** PRE-LIVE.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Verify resident vs streamed vision layout with synthetic weights. Allocate synthetic vision blocks sized by layout, exercise DMA/aliasing and resident/streamed synthetic encoder kernel parity; build opt-in candidate.
- **PASS:** Exact plan, no wrong bytes/race or expert placement change; no real vision weights.
- **FAIL:** Layout/parity error, model load or hidden default.

### MM02-V01

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Same images across streamed vs resident weights, repeated image/text requests, capacity rejection.
- **PASS:** C-NUM/MRoPE parity, no stage alias corruption, admitted bytes exact, same expert count.
- **FAIL:** Vision parity, memory or residency failure.

### MM02-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Measure image TTFT, repeated-media latency, PCIe volume and text control.
- **PASS:** C-PERF media latency and C-MEM; no text p95 regression; otherwise retain streaming.
- **FAIL:** No end-to-end benefit or pressure on experts.

## MM03 — Tensor Core vision attention

### MM03-V00

- **Phase:** PRE-LIVE.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Verify vision attention on synthetic patch tensors. Compile selected kernel; compare full-frame synthetic attention vs BF16 reference at patch tails/cap; use sanitizer where available.
- **PASS:** C-NUM and no unsafe splitting or workspace overflow; candidate disabled by default.
- **FAIL:** Numerical/spatial mismatch, OOB or real encoder load.

### MM03-V01

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Versioned vision fixtures and varied patch counts incl tails/8192; compare full-frame original encoder and new attention.
- **PASS:** C-NUM/C-QUALITY, no unsafe splitting or MRoPE change, no sanitizer errors.
- **FAIL:** Wrong spatial attention, fixture skip or precision failure.

### MM03-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Measure encoder time and end-to-end image TTFT plus memory peaks.
- **PASS:** C-PERF multimodal request latency and C-MEM, no text regression.
- **FAIL:** Kernel-only win, capacity loss or quality failure.
