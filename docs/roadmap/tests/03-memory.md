# Test specifications — Unified memory and feature admission

**Active baseline:** merged fork `0b9b3d4322f37c30a1ed979563d4670958eb2c56` (upstream `683d4fbe6715b3053f495cac34aac71e48eeb11a`). [Rebaseline decisions](../../reviews/UPSTREAM-4090-rebaseline.md) and [integration handoff](../../reviews/UPSTREAM-4090-next-handoff.md). Source presence is not build or runtime qualification. Historical T00 and review evidence are immutable, not current candidate evidence. QA01-MERGE must pass before further implementation turns; all real model loading/inference remains FINAL-LIVE after QA04. Do not reimplement inherited features; repair only demonstrated residual defects.

**Rebaseline:** Upstream adds embedding controls and host/device DFlash2 selector-codebook placement; the fork's planner remains unchanged. Count both memory domains and actual load peaks. The 24g installer tier is a starting configuration, not admission proof.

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
- **Procedure / input:** Synthetic exact draft/DFlash/MTP/BF16 layout and alloc/free phases; both selector-codebook placements and explicit auto/0/1/invalid, inherited embed=0 fallback and failure cleanup; no real weights.
- **PASS:** Exact 32K/49K and FP8/BF16 planned vs requested bytes and phase maxima; temporaries released.
- **FAIL:** Byte mismatch, leak or checkpoint load.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### T05-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** Assert short head rows*(2048+2+4) (32768=64.1875 MiB, 49152=96.28125 MiB). Derive actual DFlash FP8/BF16 arenas and temp lifetimes from merged layouts, include two [248320,256] BF16 codebooks=254279680 bytes before alignment; reconcile device and pinned-host modes. Do not enforce pre-merge 498.90/1008.90 MiB device-only totals.
- **PASS:** Exact layout/phase equality for both domains, correct codebook placement and derived head bytes, no force past admitted budget or steady/temporary double count.
- **FAIL:** Any mismatch or unsupported sidecar silently changes plan.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### T05-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** After freeze trace actual supported head sizes and DFlash FP8/BF16 with admitted host/device selector placement; compare allocation lifetimes and exact phase ledger, both host and device bytes.
- **PASS:** Per-component allocated bytes equal plan; peak phase covers measured allocator requests; all temporary buffers released.
- **FAIL:** Unaccounted allocation, underestimated phase or memory leak.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

## T06 — Unify device admission and placement (F02/F03/F04)

### T06-V00

- **Phase:** PRE-LIVE. Model-free synthetic or mocked inputs only.
- **Environment:** host/build or synthetic GPU as applicable on selected platform.
- **Procedure / input:** Synthetic admission and phase allocation with explicit layer and embedding/codebook overrides, reserve/external change and exact pinned/device budgets, including forced codebook VRAM=1 insufficient headroom; no real loader.
- **PASS:** Expected resident counts/rejections and reserve invariant; synthetic actual allocation calls match planned bytes; no loader called.
- **FAIL:** Unaccounted allocation, invalid admission or real model load.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### T06-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** Mock free budgets near each expert layer, embedding and selector-codebook boundary ±1; 0/40/auto layers, forced 0/1/auto/invalid placement, MTP/DFlash/loop/vision, K8V8/K8V4 and 32K/64K/128K/256K, chunks512/2048/4096, cache minimum; overflow and phase lifetimes.
- **PASS:** Selected largest feasible prefix under policy; explicit impossible rejected with exact deficit/phase; max phase + reserve <= available; 100% allocation entries accounted.
- **FAIL:** Any over-admission, inconsistent reservation, silent downgrade or budget overflow.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### T06-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** After freeze test admitted 32K/64K/128K/256K on 4090, include upstream 64K/2048, 128K k8v4/2048, 256K k8v8/512 as explicit candidates. Controlled competing allocation, display-attached reserve, first graph capture, actual embedding/codebook placement and host bytes.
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
- **Procedure / input:** Synthetic embedding/expert/vision/PLE/codebook buffers and fault-injected allocate/register/device pointer/short pool; exercise lazy snapshots, T>96 staging and both codebook buffers, exact cleanup.
- **PASS:** Accurate memory kind and cleanup; no null UVA or unsafe fallback; all budget checks pass.
- **FAIL:** Wrong memory kind, late fault, leak or real checkpoint load.
- **Evidence:** compile/link logs, executed assertions and synthetic inputs, manifest and revision; PASS / FAIL / BLOCKED / N/A with approved scope reason.

### T08-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host.
- **Procedure / input:** Inject registration/null mapping failures for embedding/expert/vision/DFlash selector codebooks and lazy snapshot; below-one-layer pool, host/pinned limits and partial startup cleanup.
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

## E01 — Qualify existing embedding residency under unified admission

### E01-V01

- **Phase:** PRE-LIVE. Synthetic or mocked inputs only; no real checkpoint, drafter, adapter, vision/audio model load or end-to-end inference.
- **Environment:** host/GPU.
- **Procedure / input:** Exercise existing QWENGINE_EMBED_VRAM auto/0/1/invalid with ledger budgets around exact embedding allocation; hold DFlash codebook placement and expert count fixed. Host vs device gather, repeated/edge text/media positions.
- **PASS:** No eviction of expert layer to admit embedding, exact selected BF16 rows, correct rejection if reserve unavailable.
- **FAIL:** Incorrect row, extra offload or admission failure.
- **Evidence:** raw logs and assertions, observed vs expected metrics, manifest and revision; mark actual outcome PASS / FAIL / BLOCKED / N/A (with approved scope reason).

### E01-V02

- **Phase:** FINAL-LIVE. Deferred until QA04 PASS; run only in the final live qualification window.
- **Environment:** GPU.
- **Procedure / input:** Paired 32K/64K then 128K if admitted, explicitly fixed spec/drafter/codebook and resident expert count, existing host/device options; PCIe traffic and peak phase.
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

