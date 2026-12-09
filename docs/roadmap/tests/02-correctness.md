# Test specifications — MoE staging, cache and launch correctness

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

## T03 — Centralize PDL gating (F06)

### T03-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host/build.
- **Procedure / input:** Instrument launch-config construction for target 89 and 120a with per-call true/false; compile both targets when toolchains available.
- **PASS:** 89 true/false attribute count 0; 120a true count 1, false count 0; guarded instructions compile; no unguarded alternative MoE path.
- **FAIL:** Unexpected attribute, lost opt-out, compile failure or duplicate ungated path.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### T03-V02

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** GPU.
- **Procedure / input:** Exercise eager and captured MoE route/up/down on 4090 T=1..8, compare ordinary stream reference; on Blackwell rerun opt-in/opt-out control when available.
- **PASS:** All applicable widths C-NUM, zero launch/graph errors; trace confirms no PDL on SM89. Blackwell support only qualified if hardware test run.
- **FAIL:** Any launch failure, ordering error, parity failure or claim of untested Blackwell behavior.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

