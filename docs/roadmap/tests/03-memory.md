# Test specifications — Unified memory and feature admission

[Roadmap](../README.md) | [Domain tasks](../epics/03-memory.md) | [Functional acceptance gates](../validation.md) | [Scope decisions](../../reviews/FUNCTIONAL-TEST-SCOPE.md)

Only substantive functional, numerical, memory, platform and performance tests below are required. PRE-LIVE uses model-free host/synthetic GPU inputs. FINAL-LIVE actual model loading/inference remains deferred until QA04. Reuse a single actual result for overlapping assertions; no duplicate run merely for a test ID. Record command/config, observed result and relevant error or metrics once. A failed or missing required functional assertion is not a pass. Optional experiments run only if selected.

## T04 — Resolve loop metadata before placement (F03)

### T04-V01

- **Phase:** PRE-LIVE.
- **Environment:** Host and synthetic allocator/GPU.
- **Procedure / input:** Using production metadata resolver and actual state/workspace layout and synthetic allocations, default depth 0 resolves to 3, explicit 1/2/3, core [12,28) and nondefault ranges/ranks; missing/malformed/invalid metadata and overflow; 32K/128K/256K, K8V8, mocked budget boundary and partial allocation cleanup. No adapter weight load.
- **PASS:** Resolved config shared across planner and allocator, actual requested bytes equal exact layout (historical missing-state regression arithmetic retained as sanity check), invalid or inadmissible cases reject before allocation; no leak.
- **FAIL:** Wrong depth/shape/layout, overflow, late allocation or cleanup failure.

### T04-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Start constrained 4090 with default depth 3 then explicit 2/3; record plan/allocation and constrained rejection.
- **PASS:** Actual requested allocator bytes equal planned layout; no late OOM for admitted cases; impossible request rejected before model load.
- **FAIL:** Undercounted state, late allocation failure or inconsistent loop parameters.

## T05 — Expose exact optional-weight and draft-head byte plans (F04)

### T05-V01

- **Phase:** PRE-LIVE.
- **Environment:** Host and synthetic allocations/GPU.
- **Procedure / input:** Production layout/allocator with synthetic tensors for 32K/49K draft heads (rows*(2048+2+4), 64.1875/96.28125 MiB), FP8/BF16 DFlash/MTP and actual arena/temp lifetimes; two selector codebooks=254279680 bytes before alignment, both host/device/auto, invalid and forced-insufficient override, embed=0 fallback, missing/invalid sidecar, allocation/registration failure and cleanup. Compare actual requests and simultaneous peaks.
- **PASS:** Exact planned/actual allocation sizes and lifetimes for both domains, no force past budget, no leaked temporary, invalid input safely rejected.
- **FAIL:** Byte/phase discrepancy, late admission failure, unsafe mapping or leak.

### T05-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** After freeze trace actual supported head sizes and DFlash FP8/BF16 with admitted host/device selector placement; compare allocation lifetimes and exact phase ledger, both host and device bytes.
- **PASS:** Per-component allocated bytes equal plan; peak phase covers measured allocator requests; all temporary buffers released.
- **FAIL:** Unaccounted allocation, underestimated phase or memory leak.

## T06 — Unify device admission and placement (F02/F03/F04)

### T06-V01

- **Phase:** PRE-LIVE.
- **Environment:** Host and synthetic allocation/GPU.
- **Procedure / input:** Exercise actual shared admission and allocator using mocked budgets/synthetic buffers. Near each layer/cache/embedding/codebook/reserve boundary ±1; 0/40/auto and excess explicit layers, forced 0/1/auto/invalid placement, device and pinned budgets, MTP/DFlash/loop/vision, K8V8/K8V4, 32K/64K/128K/256K and chunks512/2048/4096. Overflow, aliasing, first graph capture, competing allocation, partial failure/cleanup.
- **PASS:** Largest feasible prefix; explicit impossible requests rejected before large allocation with deficit/phase; actual synthetic allocations equal exact plan, max phase + reserve <= available, no hidden downgrade/growth.
- **FAIL:** Over-admission, budget overflow, late OOM, hidden allocation/placement change or leak.

### T06-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** After freeze test admitted 32K/64K/128K/256K on 4090, include upstream 64K/2048, 128K k8v4/2048, 256K k8v8/512 as explicit candidates. Controlled competing allocation, display-attached reserve, first graph capture, actual embedding/codebook placement and host bytes.
- **PASS:** Admitted configs run without OOM; measured free VRAM respects declared reserve at sampling points, all planned allocator bytes accounted; infeasible configs fail early; external changes reported cleanly.
- **FAIL:** Late OOM, hidden cache growth, inaccurate placement, or false guarantee against external allocators.

## T07 — Admit vision scratch independent of text chunk (F05)

### T07-V01

- **Phase:** PRE-LIVE.
- **Environment:** Host and synthetic GPU.
- **Procedure / input:** Production vision capacity/preprocessor and synthetic encoder/patch buffers, ctx32768, chunk512/1024, 256/4096/8192/16384 patches, cap±1, custom pixel cap, text-only, invalid/overflow/odd grid, patch-buffer mismatch and multiple frames. Test resize/reject before scheduling, actual alias/scratch bounds, MRoPE Q/K/indexer, nonrotary and untouched sentinel rows.
- **PASS:** Exact shared capacity/layout (62.380/120.311 MiB illustrative reference where applicable), admitted patch count within cap, correct resize/reject before scheduling, no frame splitting, OOB or corrupt MRoPE output.
- **FAIL:** Incorrect cap/layout, unsafe dimensions/alias, wrong output or oversize scheduled.

### T07-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Real versioned vision fixture at 256/4096/8192 patches and boundary over cap; compare encoder/MRoPE against reference, test text after vision and repeated frames.
- **PASS:** All admitted frames C-NUM/reference parity, no late workspace failure; over-cap response explicit; no alias corruption; memory gate passes.
- **FAIL:** Skipped fixture, wrong MRoPE, capacity error after admission, OOM or corruption.

## T08 — Declare host memory and registration failure contract (F10)

### T08-V01

- **Phase:** PRE-LIVE.
- **Environment:** Host and synthetic CUDA.
- **Procedure / input:** Exercise actual allocation/registration/map/DMA failure paths with synthetic embedding/expert/vision/PLE/codebook buffers, null mapping and partial startup, below-one-layer pool, zero/exact pinned budget, T>96 prefill, six lazy snapshot slots, both selector buffers, release/reload. Check actual selected memory kinds and cleanup.
- **PASS:** Safe bounded fallback or early rejection; exact actual memory kind/bytes, no null UVA, leak or double unregister.
- **FAIL:** Unsafe late fallback, false pin report, over-budget allocation or resource leak.

### T08-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Force failure/limited pinned budget; exercise T>96 long prefill in Cache/Hybrid, vision stream, six lazy snapshot slots and PLE warm/cold reads.
- **PASS:** Supported fallback C-NUM and correct tokens; unsupported request rejected before scheduling; bounded host use and accurate counters; no CUDA faults.
- **FAIL:** Null-UVA error, silent audio/vision downgrade (if requested), late OOM or increasing pinned usage.

## E01 — Qualify existing embedding residency under unified admission

### E01-V01

- **Phase:** PRE-LIVE.
- **Environment:** host/GPU.
- **Procedure / input:** Exercise existing QWENGINE_EMBED_VRAM auto/0/1/invalid with ledger budgets around exact embedding allocation; hold DFlash codebook placement and expert count fixed. Host vs device gather, repeated/edge text/media positions.
- **PASS:** No eviction of expert layer to admit embedding, exact selected BF16 rows, correct rejection if reserve unavailable.
- **FAIL:** Incorrect row, extra offload or admission failure.

### E01-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Paired 32K/64K then 128K if admitted, explicitly fixed spec/drafter/codebook and resident expert count, existing host/device options; PCIe traffic and peak phase.
- **PASS:** C-PERF (primary end-to-end latency or accepted tok/s), C-MEM and C-NUM pass; otherwise REJECTED with evidence.
- **FAIL:** Any correctness/memory regression or statistically unsupported improvement.

## E13 — K8V4 long-context profile and quality

### E13-V01

- **Phase:** PRE-LIVE.
- **Environment:** host.
- **Procedure / input:** Check per-token KV bytes 1032/804; 256K savings 570 MiB (10) and 627 MiB (11); indexer separate.
- **PASS:** Exact byte counts and no extra MTP cache in DFlash mode; context limit enforced.
- **FAIL:** Wrong cache count/bytes or invalid context admitted.

### E13-V02

- **Phase:** FINAL-LIVE.
- **Environment:** GPU.
- **Procedure / input:** Compare long-context retrieval/coding/tool calls and sampled quality; measure actual expert count, latency and FP4 conversion overhead.
- **PASS:** C-QUALITY and C-MEM; either an additional resident layer/new qualified profile or C-PERF; no >3% p95 regression on comparable control unless explicitly documented opt-in tradeoff.
- **FAIL:** Quality loss outside bound, late OOM or no capacity/performance benefit; reject experiment.
