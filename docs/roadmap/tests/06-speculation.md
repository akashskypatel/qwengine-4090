# Test specifications — Speculation, draft heads and L2

[Roadmap](../README.md) | [Domain tasks](../epics/06-speculation.md) | [Shared validation protocol](../validation.md)

These are planned tests, not results. All start NOT RUN. Each test requires the pinned source and input fixtures, exact command/config/seed, actual observed values and exit status in its evidence record. Host/build tests may use mocks; physical GPU tests must actually execute on the named environment. C-NUM, C-DIST, C-QUALITY, C-MEM and C-PERF are defined in [validation.md](../validation.md). Fail conditions are disjunctive; all pass conditions must hold. Missing evidence/fixtures/hardware => BLOCKED, never PASS.

## E02A — Allow narrower Auto DFlash widths (F08)

### E02A-V01

- **Environment:** host.
- **Procedure / input:** Feed 100 observations with two of seven drafts accepted; compare expected_value for widths and choices, adjacent probes, forced modes and lookup.
- **PASS:** Auto chooses 2 in deterministic repro or documented best admissible/probe choice; forced DFlash retains existing full-width semantics; no out-of-range width.
- **FAIL:** Auto permanently pins width 7 despite preferred 2, forced semantics changed or invalid width.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E02A-V02

- **Environment:** GPU.
- **Procedure / input:** Opt-in candidate across widths 1..8 in eager execution, greedy and sampled references.
- **PASS:** C-NUM/stable greedy, C-DIST, valid accepted counts and no out-of-range graph request; no default change yet.
- **FAIL:** Distribution/acceptance invariant violation or crash.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## E02B — Warm graph widths and calibrate speculation

### E02B-V01

- **Environment:** GPU.
- **Procedure / input:** Exercise all supported widths graph and eager, cold/warm capture, forced DFlash/lookup/MTP/none; check graph admission ledger.
- **PASS:** C-NUM/C-DIST, correct width dispatch, first-capture memory within C-MEM, forced mode unchanged.
- **FAIL:** Missing width, late OOM, invalid reuse or distribution drift.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E02B-V02

- **Environment:** GPU.
- **Procedure / input:** Paired code/prose/tool/multilingual benchmark incl low acceptance and hybrid; compare fixed-full and adaptive widths; report TTFT, p95 and accepted tok/s.
- **PASS:** C-PERF accepted output, no control regression; calibration invalidates on config change.
- **FAIL:** Worse wall-clock throughput, quality regression or invalid calibration; reject combined E02A/B default.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## E11A — Smaller draft vocabulary only if head is hot

### E11A-V01

- **Environment:** host/GPU.
- **Procedure / input:** Validate map cardinality, uniqueness/range, special IDs, 512 supplement interaction, 16K/24K/32K/49K registry/allocator; compare target verification logits.
- **PASS:** All intended special tokens present, no OOV/duplicate/out-of-range ID, exact layout, target head unchanged and C-NUM/C-DIST.
- **FAIL:** Lost control token, invalid supplement or wrong verification distribution.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E11A-V02

- **Environment:** GPU.
- **Procedure / input:** Multilingual/code/prose/tool prompts, low acceptance; collect head time, L2 behavior, accepted tok/s and C-QUALITY.
- **PASS:** C-PERF end-to-end and quality/coverage gate, no reduced-head default on nominal fit alone.
- **FAIL:** Lower acceptance offsets head win, language/tool regression, or no evidence.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## E11B — L2 cache hint and interference study

### E11B-V01

- **Environment:** GPU.
- **Procedure / input:** Run default and no-hint/selected hint variants at equal weights/context and compare outputs.
- **PASS:** C-NUM and C-DIST where applicable; compile and run valid SM89 hints, no correctness dependency on cache residency.
- **FAIL:** Unsupported PTX, stale data or output mismatch.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E11B-V02

- **Environment:** GPU.
- **Procedure / input:** Capture L2 hit rate, DRAM traffic, interference from full head, experts and state across code/prose.
- **PASS:** C-PERF with supporting counters; no regression across draft/target control paths.
- **FAIL:** Cache nominal-fit-only argument, traffic win without wall-clock gain or regression.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

