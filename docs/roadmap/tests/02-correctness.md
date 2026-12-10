# Test specifications — MoE staging, cache and launch correctness

**Active baseline:** merged fork `0b9b3d4322f37c30a1ed979563d4670958eb2c56` (upstream `683d4fbe6715b3053f495cac34aac71e48eeb11a`). [Rebaseline decisions](../../reviews/UPSTREAM-4090-rebaseline.md) and [integration handoff](../../reviews/UPSTREAM-4090-next-handoff.md). Source presence is not build or runtime qualification. Historical T00 and review evidence are immutable, not current candidate evidence. QA01-MERGE must pass before further implementation turns; all real model loading/inference remains FINAL-LIVE after QA04. Do not reimplement inherited features; repair only demonstrated residual defects.

**Rebaseline:** F01/F02 are not fixed by native Ada support; expert_offload.cu and runtime.cpp are unchanged. F06's original ungated local launch is corrected in source; T03 is now a required regression/capability check, not a compulsory PDL abstraction rewrite.

[Roadmap](../README.md) | [Domain tasks](../epics/02-correctness.md) | [Shared validation protocol](../validation.md)

These are planned tests, not results. All start NOT RUN. **PRE-LIVE** cases are model-free and run during implementation/build verification. **FINAL-LIVE** cases are intentionally deferred until QA04 freezes the entire selected implementation scope; do not execute a model-dependent test earlier. See [live qualification](../live-qualification.md). Each test requires the pinned source and input fixtures, exact command/config/seed, actual observed values and exit status in its evidence record. Host/build tests may use mocks; physical GPU tests must actually execute on the named environment. C-NUM, C-DIST, C-QUALITY, C-MEM and C-PERF are defined in [validation.md](../validation.md). Fail conditions are disjunctive; all pass conditions must hold. Missing evidence/fixtures/hardware in an eligible phase => BLOCKED, never PASS. Before QA04, FINAL-LIVE remains DEFERRED-LIVE, not a failure or prerequisite for build readiness.

## T01 — Repair double-buffer ownership and ordering (F01)

### T01-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** Replay distinct layers 27,28 with sequence 27->27->27->28, core [12,28), depth=3; simulate delayed writer, repeated call, sequential path, reset and wraparound.
- **PASS:** Every hit is valid and matches requested identity; no overwrite while producer or consumer live; pre-fix stale-tag trace fails on old algorithm.
- **FAIL:** Any stale tag, wrong identity, missing event dependency or state-machine violation.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### T01-V02

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** GPU.
- **Procedure / input:** Cache mode, 900 MiB pool, distinct 27/28 expert tensors, T=97 and 128, 27 resident layers; compare each output to direct/single-buffer reference; perturb timing, run >=100 repetitions and multiple chunks; test T=96 boundary.
- **PASS:** All layer outputs pass C-NUM and stable greedy parity; zero wrong layers, races, memcheck/synccheck failures; sequential prefill control passes.
- **FAIL:** Any incorrect layer result, mismatch beyond C-NUM, race, hang or regression.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### T01-V03

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU/model.
- **Procedure / input:** Run full depth-2 and depth-3 looped prefill+decode, non-looped controls, full-resident and offloaded configs; compare with lookahead disabled/direct reference.
- **PASS:** Same resolved model/adapter, stable greedy tokens exact, C-NUM logits, no wrong-weight result; graph status accurately reported.
- **FAIL:** Mismatch, skipped loop-offload fixture or CUDA error.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## T02 — Unify expert-cache capacity and minimum admission (F02)

### T02-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** For 0,63,64,65 slots test exact layout size, +/-1 byte and alignment padding. At 64 slots verify 113246976-byte round-trip; exercise admitted pool 0..108 MiB and exact minimum.
- **PASS:** capacity(bytes_for_slots(n))=n for tested n; capacity below exact minimum <64; no constructor growth; all-pinned promotion returns decline; mode/zero semantics explicit.
- **FAIL:** Off-by-one, allocation beyond admitted budget, victim throw for optional promotion, ambiguous zero handling.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### T02-V02

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** GPU.
- **Procedure / input:** Route 8 tokens to 64 distinct experts in Cache mode at minimum viable pool; compare to direct reference; test preloaded hits/misses and a tiny Hybrid pool with all slots pinned.
- **PASS:** All 64 slots available and no no-unpinned-slot error; C-NUM output; Hybrid declines promotion without wrong output or deadlock.
- **FAIL:** Self-eviction, allocation growth, no-victim failure, bad output or hang.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## T03 — Verify inherited capability-aware PDL and launch ordering (F06)

### T03-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host/build.
- **Procedure / input:** Verify inherited core/common/local MoE and GR launch-config paths. Mock current device capability/selection including query failure/switch, explicit PDL true/false, compile SM89 and retained SM120a/SM86 targets (selected multiarch only). Inspect device instructions and actual attribute counts.
- **PASS:** SM89/pre-Hopper attr count 0, guarded instructions absent; retained SM120a true=1/false=0 for dependent MoE, cluster attrs only supported; actual runtime device/compile dispatch consistent; no duplicate ungated path. No mandatory API rewrite.
- **FAIL:** Unexpected attribute, lost opt-out, compile failure or duplicate ungated path.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### T03-V02

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** GPU.
- **Procedure / input:** Exercise inherited eager and captured MoE route/up/down T1..8 and GR/aux joins on 4090, repeated graph replay vs ordinary stream reference; retained Blackwell opt-in/out hardware only when available.
- **PASS:** All applicable widths C-NUM, zero launch/graph errors; trace confirms no PDL on SM89. Blackwell support only qualified if hardware test run.
- **FAIL:** Any launch failure, ordering error, parity failure or claim of untested Blackwell behavior.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

