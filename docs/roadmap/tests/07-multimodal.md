# Test specifications — Optional multimodal qualification and media

[Roadmap](../README.md) | [Domain tasks](../epics/07-multimodal.md) | [Shared validation protocol](../validation.md)

These are planned tests, not results. All start NOT RUN. Each test requires the pinned source and input fixtures, exact command/config/seed, actual observed values and exit status in its evidence record. Host/build tests may use mocks; physical GPU tests must actually execute on the named environment. C-NUM, C-DIST, C-QUALITY, C-MEM and C-PERF are defined in [validation.md](../validation.md). Fail conditions are disjunctive; all pass conditions must hold. Missing evidence/fixtures/hardware => BLOCKED, never PASS.

## MM01 — Supply or document transcription/FFmpeg contract (F11)

### MM01-V01

- **Environment:** host.
- **Procedure / input:** Mock present/absent helper, missing ffmpeg/ffprobe, nonzero exit, timeout, empty valid transcript, video with requested audio; verify capability and errors.
- **PASS:** Absent/failure explicit unavailable/error, valid empty distinct from failure, no silent audio omission; correct paths and cleanup.
- **FAIL:** Silent success with missing audio, unbounded subprocess or incorrect availability.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### MM01-V02

- **Environment:** GPU/model.
- **Procedure / input:** Versioned audio/video fixtures with known transcript and interleaved MRoPE; test optional helper resource contention.
- **PASS:** Expected transcript contribution present, model/tool behavior correct, C-MEM; failure requests explicit and service remains healthy.
- **FAIL:** No audio despite requested modality, unqualified fixture skip or OOM.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## MM02 — Vision weight residency

### MM02-V01

- **Environment:** GPU.
- **Procedure / input:** Same images across streamed vs resident weights, repeated image/text requests, capacity rejection.
- **PASS:** C-NUM/MRoPE parity, no stage alias corruption, admitted bytes exact, same expert count.
- **FAIL:** Vision parity, memory or residency failure.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### MM02-V02

- **Environment:** GPU.
- **Procedure / input:** Measure image TTFT, repeated-media latency, PCIe volume and text control.
- **PASS:** C-PERF media latency and C-MEM; no text p95 regression; otherwise retain streaming.
- **FAIL:** No end-to-end benefit or pressure on experts.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## MM03 — Tensor Core vision attention

### MM03-V01

- **Environment:** GPU.
- **Procedure / input:** Versioned vision fixtures and varied patch counts incl tails/8192; compare full-frame original encoder and new attention.
- **PASS:** C-NUM/C-QUALITY, no unsafe splitting or MRoPE change, no sanitizer errors.
- **FAIL:** Wrong spatial attention, fixture skip or precision failure.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### MM03-V02

- **Environment:** GPU.
- **Procedure / input:** Measure encoder time and end-to-end image TTFT plus memory peaks.
- **PASS:** C-PERF multimodal request latency and C-MEM, no text regression.
- **FAIL:** Kernel-only win, capacity loss or quality failure.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

