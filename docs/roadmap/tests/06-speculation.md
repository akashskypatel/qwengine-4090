# Test specifications — Speculation, draft heads and L2

[Roadmap](../README.md) | [Domain tasks](../epics/06-speculation.md) | [Functional acceptance gates](../validation.md) | [Scope decisions](../../reviews/FUNCTIONAL-TEST-SCOPE.md)

Only substantive functional, numerical, memory, platform and performance tests below are required. PRE-LIVE uses model-free host/synthetic GPU inputs. FINAL-LIVE actual model loading/inference remains deferred until QA04. Reuse a single actual result for overlapping assertions; no duplicate run merely for a test ID. Record command/config, observed result and relevant error or metrics once. A failed or missing required functional assertion is not a pass. Optional experiments run only if selected.

## E02A — Allow narrower Auto DFlash widths (F08)

### E02A-V01

- **Phase:** PRE-LIVE.
- **Environment:** Host.
- **Procedure / input:** Actual speculation controller with synthetic logits/probabilities, 100 two-of-seven observations, widths1..8, zero/full acceptance, all rejected, early EOS, lookup/no-spec/MTP/forced DFlash, near-zero residual probability and independent seeded C-DIST reference. Fix placement/spec control for comparison.
- **PASS:** Auto chooses width2 or documented best admissible/probe choice; exact proposed/emitted counts, valid probabilities/distribution, forced modes unchanged, no out-of-range width.
- **FAIL:** Pinned Auto wrong choice, biased distribution, count/width error or changed forced mode.

### E02A-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Opt-in candidate across widths 1..8 in eager execution, greedy and sampled references.
- **PASS:** C-NUM/stable greedy, C-DIST, valid accepted counts and no out-of-range graph request; no default change yet.
- **FAIL:** Distribution/acceptance invariant violation or crash.

## E02B — Warm graph widths and calibrate speculation

### E02B-V00

- **Phase:** PRE-LIVE.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Verify graph width coverage and budget with synthetic graph. Capture/replay synthetic graphs at widths 1..8, mocked graph allocation and cache-key invalidation for device/config/seed/revision; build runner and controller.
- **PASS:** All width graphs dispatch and fit mocked/synthetic ledger; no stale graph use; forced modes preserved.
- **FAIL:** Invalid graph, unplanned allocation, or actual model load.

### E02B-V01

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Exercise all supported widths graph and eager, cold/warm capture, forced DFlash/lookup/MTP/none; check graph admission ledger.
- **PASS:** C-NUM/C-DIST, correct width dispatch, first-capture memory within C-MEM, forced mode unchanged.
- **FAIL:** Missing width, late OOM, invalid reuse or distribution drift.

### E02B-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Paired code/prose/tool/multilingual benchmark incl low acceptance and hybrid; compare fixed-full and adaptive widths; report TTFT, p95 and accepted tok/s.
- **PASS:** C-PERF accepted output, no control regression; calibration invalidates on config change.
- **FAIL:** Worse wall-clock throughput, quality regression or invalid calibration; reject combined E02A/B default.

## E11A — Smaller draft vocabulary only if head is hot

### E11A-V01

- **Phase:** PRE-LIVE.
- **Environment:** host/GPU.
- **Procedure / input:** Validate map cardinality, uniqueness/range, special IDs, 512 supplement interaction, 16K/24K/32K/49K registry/allocator; compare target verification logits.
- **PASS:** All intended special tokens present, no OOV/duplicate/out-of-range ID, exact layout, target head unchanged and C-NUM/C-DIST.
- **FAIL:** Lost control token, invalid supplement or wrong verification distribution.

### E11A-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Multilingual/code/prose/tool prompts, low acceptance; collect head time, L2 behavior, accepted tok/s and C-QUALITY.
- **PASS:** C-PERF end-to-end and quality/coverage gate, no reduced-head default on nominal fit alone.
- **FAIL:** Lower acceptance offsets head win, language/tool regression, or no evidence.

## E11B — L2 cache hint and interference study

### E11B-V01

- **Phase:** PRE-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Use inherited QWENGINE_L2_HINTS=0 and guarded pre-SM90 prefetch implementation; compare current/no-hint/one selected policy at equal shape, context and weights; no new compatibility guard required.
- **PASS:** C-NUM and C-DIST where applicable; compile and run valid SM89 hints, no correctness dependency on cache residency.
- **FAIL:** Unsupported PTX, stale data or output mismatch.

### E11B-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Capture L2 hit rate, DRAM traffic, interference from full head, experts and state across code/prose.
- **PASS:** C-PERF with supporting counters; no regression across draft/target control paths.
- **FAIL:** Cache nominal-fit-only argument, traffic win without wall-clock gain or regression.
