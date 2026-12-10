# Test specifications — MoE staging, cache and launch correctness

[Roadmap](../README.md) | [Domain tasks](../epics/02-correctness.md) | [Functional acceptance gates](../validation.md) | [Scope decisions](../../reviews/FUNCTIONAL-TEST-SCOPE.md)

Only substantive functional, numerical, memory, platform and performance tests below are required. PRE-LIVE uses model-free host/synthetic GPU inputs. FINAL-LIVE actual model loading/inference remains deferred until QA04. Reuse a single actual result for overlapping assertions; no duplicate run merely for a test ID. Record command/config, observed result and relevant error or metrics once. A failed or missing required functional assertion is not a pass. Optional experiments run only if selected.

## T01 — Repair double-buffer ownership and ordering (F01)

### T01-V01

- **Phase:** PRE-LIVE.
- **Environment:** host.
- **Procedure / input:** Replay distinct layers 27,28 with sequence 27->27->27->28, core [12,28), depth=3; simulate delayed writer, repeated call, sequential path, reset and wraparound.
- **PASS:** Every hit is valid and matches requested identity; no overwrite while producer or consumer live; pre-fix stale-tag trace fails on old algorithm.
- **FAIL:** Any stale tag, wrong identity, missing event dependency or state-machine violation.

### T01-V02

- **Phase:** PRE-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Cache mode, 900 MiB pool, distinct 27/28 expert tensors, T=97 and 128, 27 resident layers; compare each output to direct/single-buffer reference; perturb timing, run >=100 repetitions and multiple chunks; test T=96 boundary.
- **PASS:** All layer outputs pass C-NUM and stable greedy parity; zero wrong layers, races, memcheck/synccheck failures; sequential prefill control passes.
- **FAIL:** Any incorrect layer result, mismatch beyond C-NUM, race, hang or regression.

### T01-V03

- **Phase:** FINAL-LIVE.
- **Environment:** GPU/model.
- **Procedure / input:** Run full depth-2 and depth-3 looped prefill+decode, non-looped controls, full-resident and offloaded configs; compare with lookahead disabled/direct reference.
- **PASS:** Same resolved model/adapter, stable greedy tokens exact, C-NUM logits, no wrong-weight result; graph status accurately reported.
- **FAIL:** Mismatch, skipped loop-offload fixture or CUDA error.

## T02 — Unify expert-cache capacity and minimum admission (F02)

### T02-V01

- **Phase:** PRE-LIVE.
- **Environment:** host.
- **Procedure / input:** For 0,63,64,65 slots test exact layout size, +/-1 byte and alignment padding. At 64 slots verify 113246976-byte round-trip; exercise admitted pool 0..108 MiB and exact minimum.
- **PASS:** capacity(bytes_for_slots(n))=n for tested n; capacity below exact minimum <64; no constructor growth; all-pinned promotion returns decline; mode/zero semantics explicit.
- **FAIL:** Off-by-one, allocation beyond admitted budget, victim throw for optional promotion, ambiguous zero handling.

### T02-V02

- **Phase:** PRE-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Route 8 tokens to 64 distinct experts in Cache mode at minimum viable pool; compare to direct reference; test preloaded hits/misses and a tiny Hybrid pool with all slots pinned.
- **PASS:** All 64 slots available and no no-unpinned-slot error; C-NUM output; Hybrid declines promotion without wrong output or deadlock.
- **FAIL:** Self-eviction, allocation growth, no-victim failure, bad output or hang.

## T03 — Verify inherited capability-aware PDL and launch ordering (F06)

### T03-V01

- **Phase:** PRE-LIVE.
- **Environment:** host/build.
- **Procedure / input:** Verify inherited core/common/local MoE and GR launch-config paths. Mock current device capability/selection including query failure/switch, explicit PDL true/false, compile SM89 and retained SM120a/SM86 targets (selected multiarch only). Inspect device instructions and actual attribute counts.
- **PASS:** SM89/pre-Hopper attr count 0, guarded instructions absent; retained SM120a true=1/false=0 for dependent MoE, cluster attrs only supported; actual runtime device/compile dispatch consistent; no duplicate ungated path. No mandatory API rewrite.
- **FAIL:** Unexpected attribute, lost opt-out, compile failure or duplicate ungated path.

### T03-V02

- **Phase:** PRE-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Exercise inherited eager and captured MoE route/up/down T1..8 and GR/aux joins on 4090, repeated graph replay vs ordinary stream reference; retained Blackwell opt-in/out hardware only when available.
- **PASS:** All applicable widths C-NUM, zero launch/graph errors; trace confirms no PDL on SM89. Blackwell support only qualified if hardware test run.
- **FAIL:** Any launch failure, ordering error, parity failure or claim of untested Blackwell behavior.
