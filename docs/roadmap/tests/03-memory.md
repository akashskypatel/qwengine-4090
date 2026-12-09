# Test specifications — Unified memory and feature admission

[Roadmap](../README.md) | [Domain tasks](../epics/03-memory.md) | [Shared validation protocol](../validation.md)

These are planned tests, not results. All start NOT RUN. **PRE-LIVE** cases are model-free and run during implementation/build verification. **FINAL-LIVE** cases are intentionally deferred until QA04 freezes the entire selected implementation scope; do not execute a model-dependent test earlier. See [live qualification](../live-qualification.md). Each test requires the pinned source and input fixtures, exact command/config/seed, actual observed values and exit status in its evidence record. Host/build tests may use mocks; physical GPU tests must actually execute on the named environment. C-NUM, C-DIST, C-QUALITY, C-MEM and C-PERF are defined in [validation.md](../validation.md). Fail conditions are disjunctive; all pass conditions must hold. Missing evidence/fixtures/hardware in an eligible phase => BLOCKED, never PASS. Before QA04, FINAL-LIVE remains DEFERRED-LIVE, not a failure or prerequisite for build readiness.

## T04 — Resolve loop metadata before placement (F03)

### T04-V00

- **Phase:** PRE-LIVE. Model-free synthetic or mocked inputs only.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Verify resolved layout with synthetic adapter metadata. Instantiate state/workspace allocations with synthetic metadata only, mocked free budgets; exercise depth 0/1/2/3, rank/core and cleanup; no real adapter weight load.
- **PASS:** Exact requested bytes equal resolved layouts; no unadmitted allocation; invalid metadata rejected.
- **FAIL:** Layout drift, late failure, real adapter/model load.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### T04-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** Default depth 3 core [12,28), explicit depths 1/2/3, supported nondefault core/ranks, invalid ranges; calculate 32K/128K/256K K8V8 state.
- **PASS:** Byte plan equals state/workspace layouts exactly; source-derived missing 423.33/1245.33/2341.33 MiB state reproduced within 0.02 MiB; invalid adapter rejected.
- **FAIL:** Any drift in resolved depth/range/rank, invalid input accepted or nonzero layout discrepancy.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### T04-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Start constrained 4090 with default depth 3 then explicit 2/3; record plan/allocation and constrained rejection.
- **PASS:** Actual requested allocator bytes equal planned layout; no late OOM for admitted cases; impossible request rejected before model load.
- **FAIL:** Undercounted state, late allocation failure or inconsistent loop parameters.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## T05 — Expose exact optional-weight and draft-head byte plans (F04)

### T05-V00

- **Phase:** PRE-LIVE. Model-free synthetic or mocked inputs only.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Verify optional allocations using synthetic tensors. Exercise exact draft/DFlash/MTP/BF16 weight layouts and phase allocation/free using synthetic shapes or mocked allocation trace; no actual checkpoint/drafter weights.
- **PASS:** Exact 32K/49K and FP8/BF16 planned vs requested bytes and phase maxima; temporaries released.
- **FAIL:** Byte mismatch, leak or checkpoint load.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### T05-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** Assert head rows*(2048+2+4), 32768=64.1875 MiB, 49152=96.28125 MiB; derive DFlash FP8 ~498.90 MiB, BF16 copies ~1008.90 MiB, temporary ~121.25 MiB; validate sidecar/missing/invalid vocab cases.
- **PASS:** Exact head bytes and exact allocation layout equality; displayed rounded DFlash values agree within 0.02 MiB; no steady/temporary double count.
- **FAIL:** Any mismatch or unsupported sidecar silently changes plan.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### T05-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Allocate supported 32K/49K head and FP8/BF16 DFlash on sufficient-budget host; trace allocation lifetimes and frees.
- **PASS:** Per-component allocated bytes equal plan; peak phase covers measured allocator requests; all temporary buffers released.
- **FAIL:** Unaccounted allocation, underestimated phase or memory leak.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## T06 — Unify device admission and placement (F02/F03/F04)

### T06-V00

- **Phase:** PRE-LIVE. Model-free synthetic or mocked inputs only.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Verify admission and allocation enforcement without checkpoint. Build allocator/runtime; use synthetic device allocations and mocked phase ledger for exact boundaries, explicit counts, reserve and external change; guard against entering actual loader.
- **PASS:** Expected resident counts/rejections and reserve invariant; synthetic actual allocation calls match planned bytes; no loader called.
- **FAIL:** Unaccounted allocation, invalid admission or real model load.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### T06-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** Mock free budgets near each 432 MiB layer boundary; 0/40/auto layers, MTP, DFlash, loop, K8V8/K8V4, 32K/128K/256K, explicit cache minimum; check arithmetic overflow and phase lifetimes.
- **PASS:** Selected largest feasible prefix under policy; explicit impossible rejected with exact deficit/phase; max phase + reserve <= available; 100% allocation entries accounted.
- **FAIL:** Any over-admission, inconsistent reservation, silent downgrade or budget overflow.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### T06-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Test 32K/128K/256K on 4090 with display attached and controlled competing allocation, including first graph width capture and first request; compare source subtotals only as sanity check.
- **PASS:** Admitted configs run without OOM; measured free VRAM respects declared reserve at sampling points, all planned allocator bytes accounted; infeasible configs fail early; external changes reported cleanly.
- **FAIL:** Late OOM, hidden cache growth, inaccurate placement, or false guarantee against external allocators.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## T07 — Admit vision scratch independent of text chunk (F05)

### T07-V00

- **Phase:** PRE-LIVE. Model-free synthetic or mocked inputs only.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Verify vision capacity and preprocessing synthetically. Exercise synthetic frames, patch tensors and scratch planning for chunk 512/1024, 256/4096/8192/16384 patches; use synthetic encoder tensors if invoking kernels, no actual vision model weights.
- **PASS:** Admission/capacity exact, resize/reject before schedule, alias bounds and synthetic parity pass.
- **FAIL:** Late capacity failure, unsafe split, real encoder checkpoint load.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### T07-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** At ctx=32768 test text chunk 512/1024, 256x256 (256 patches), 1024x1024 (4096 patches), cap 8192 and 16384 patch input, custom pixel cap, text-only.
- **PASS:** Vision reserve >= exact 62.380/120.311 MiB illustrative cases within 0.02 MiB where applicable; admitted patch count <= cap; oversize explicitly resized/rejected before encode; text-only rejects vision.
- **FAIL:** Late capacity failure, unsafe split, independent contradictory pixel limit, or unnecessary text-only reserve.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### T07-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Real versioned vision fixture at 256/4096/8192 patches and boundary over cap; compare encoder/MRoPE against reference, test text after vision and repeated frames.
- **PASS:** All admitted frames C-NUM/reference parity, no late workspace failure; over-cap response explicit; no alias corruption; memory gate passes.
- **FAIL:** Skipped fixture, wrong MRoPE, capacity error after admission, OOM or corruption.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## T08 — Declare host memory and registration failure contract (F10)

### T08-V00

- **Phase:** PRE-LIVE. Model-free synthetic or mocked inputs only.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Verify pin failure and fallback with synthetic buffers. Use fabricated embedding/expert/vision/PLE buffers and fault-injected registration/short pool; exercise lazy snapshots and T>96 staging under synthetic dispatch.
- **PASS:** Accurate memory kind and cleanup; no null UVA or unsafe fallback; all budget checks pass.
- **FAIL:** Wrong memory kind, late fault, leak or real checkpoint load.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### T08-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** Inject registration failures for embedding/expert/vision and lazy snapshot; mocked pool below one expert layer and host RAM limits; check cleanup and diagnostics.
- **PASS:** Each failure chooses a documented safe fallback or early explicit rejection; correct actual memory kind, no leaked registration/handle, no null device pointer passed.
- **FAIL:** Late unsafe fallback, false pinned log, resource leak or omitted diagnostic.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### T08-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Force failure/limited pinned budget; exercise T>96 long prefill in Cache/Hybrid, vision stream, six lazy snapshot slots and PLE warm/cold reads.
- **PASS:** Supported fallback C-NUM and correct tokens; unsupported request rejected before scheduling; bounded host use and accurate counters; no CUDA faults.
- **FAIL:** Null-UVA error, silent audio/vision downgrade (if requested), late OOM or increasing pinned usage.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## E01 — Optional embedding residency at short context

### E01-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host/GPU.
- **Procedure / input:** Boundary budgets around embedding bytes; host vs device gather for text and media positions.
- **PASS:** No eviction of expert layer to admit embedding, exact selected BF16 rows, correct rejection if reserve unavailable.
- **FAIL:** Incorrect row, extra offload or admission failure.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E01-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Paired short-context coding/prose latency, repeated turns, capture PCIe read volume and peak phase.
- **PASS:** C-PERF (primary end-to-end latency or accepted tok/s), C-MEM and C-NUM pass; otherwise REJECTED with evidence.
- **FAIL:** Any correctness/memory regression or statistically unsupported improvement.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## E13 — K8V4 long-context profile and quality

### E13-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** Check per-token KV bytes 1032/804; 256K savings 570 MiB (10) and 627 MiB (11); indexer separate.
- **PASS:** Exact byte counts and no extra MTP cache in DFlash mode; context limit enforced.
- **FAIL:** Wrong cache count/bytes or invalid context admitted.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E13-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Compare long-context retrieval/coding/tool calls and sampled quality; measure actual expert count, latency and FP4 conversion overhead.
- **PASS:** C-QUALITY and C-MEM; either an additional resident layer/new qualified profile or C-PERF; no >3% p95 regression on comparable control unless explicitly documented opt-in tradeoff.
- **FAIL:** Quality loss outside bound, late OOM or no capacity/performance benefit; reject experiment.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

