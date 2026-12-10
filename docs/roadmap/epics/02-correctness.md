# Epic 02 — MoE staging, cache and launch correctness

[Roadmap](../README.md) | [Tests](../tests/02-correctness.md) | [Execution](../execution.md)

**Scope:** [Functional-only test policy](../../reviews/FUNCTIONAL-TEST-SCOPE.md) supersedes all previous procedural handoffs. Baseline merged 0b9b3d4; preserve inherited architecture support and existing substantive fixes. All model loading/inference deferred until QA04; no separate procedural qualification or trust-chain implementation. See [current implementation handoff](../../reviews/FUNCTIONAL-TEST-next-handoff.md).

**Goal:** Eliminate conditional wrong-weight execution and admission/launch defects without scheduling changes.

Build normally and execute the applicable functional PRE-LIVE checks. FINAL-LIVE tests are deferred, not implementation prerequisites. A required functional failure blocks the affected change; optional candidates can be rejected. Reuse actual assertions/results, not repeated paperwork. No procedural test requirements.

### T01

**Repair double-buffer ownership and ordering (F01)** · P0 · Required · NOT STARTED

- **Dependencies:** None.
- **Code/area:** src/model/expert_offload.cu; src/model/expert_offload.h; src/model/forward.cpp; tests/test_hybrid_moe.cu; tests/test_loop.cu.
- **Implementation:** Model each buffer as invalid/producing/ready/consuming with actual layer identity and completion events. Invalidate before overwrite, wait for previous DMA producer and compute consumer, then publish new tag; prevent duplicate/stale hits. Disable lookahead for nonsequential loop order until real successor support is proven. Do not change scheduling or precision.
- **Functional edge cases:** Use actual production staging and two events per buffer (writer complete and last consumer complete), not copied stock simulation. Test sequential, repeated same layer, nonsequential backtrack/jump, 27→27→27→28 with explicit successor/no-lookahead, both buffers invalid/ready/producing/consuming, stale/duplicate tags, delayed producer and delayed consumer, reset and exception cleanup. Check T=0/1/96/97/128 plus multi-chunk, 0/27/40 residency where applicable; distinct sentinel expert layer weights and actual output identity; every load and reuse is exact. No overwrite or event reuse before both dependencies, no incorrect fallback. Use deterministic synthetic tests of producer/consumer ordering; sanitizer where useful, not a standalone procedural gate.
- **Acceptance:** Correct weights for every requested layer under all permitted schedules; loop+offload remains disabled/unqualified until GPU tests pass.
- **PRE-LIVE tests:** [T01-V01](../tests/02-correctness.md#t01-v01), [T01-V02](../tests/02-correctness.md#t01-v02)
- **FINAL-LIVE tests:** [T01-V03](../tests/02-correctness.md#t01-v03)

### T02

**Unify expert-cache capacity and minimum admission (F02)** · P1 · Required · NOT STARTED

- **Dependencies:** None.
- **Code/area:** src/model/expert_offload.cu; src/model/expert_offload.h; src/model/runtime.cpp; include/qwengine/types.h; tests/test_hybrid_moe.cu.
- **Implementation:** Replace conservative inverse with exact aligned layout round-trip; compute minimum width-8 capacity from 8x8 distinct routes. Constructor must never increase admitted bytes. Explicit cache zero/small budget must be rejected or documented deterministic fallback; opportunistic Hybrid promotion declines when all slots pinned. Feed exact minimum to T06.
- **Functional edge cases:** One shared production byte-layout/capacity calculation; exact roundtrip including 0,1,63,64,65 slots, ±1 byte, alignment, huge/overflow requests. At 113246976 bytes admit 64, never grow allocation in ctor; below minimum deterministic documented reject/fallback by mode. Width 8 × 8 distinct experts, repeated routes, cache hits/misses, all slots pinned, zero-size CPU pool, promotion decline, eviction generation and cleanup. Use exact 452987904-byte layer layout. Test real allocator/cache implementation.
- **Acceptance:** No self-eviction for legal verify width; every cache allocation fits budget; documented zero semantics.
- **PRE-LIVE tests:** [T02-V01](../tests/02-correctness.md#t02-v01), [T02-V02](../tests/02-correctness.md#t02-v02)
- **FINAL-LIVE tests:** None.

### T03

**Verify inherited capability-aware PDL and launch ordering (F06)** · P1 · Required · REBASELINED — NOT VERIFIED

- **Dependencies:** None.
- **Code/area:** src/core/device.h; src/core/device.cu; src/core/pdl.cuh; src/kernels/common/pdl.cuh; src/kernels/moe/moe_decode.cu; src/kernels/gr/gr.cu; CMakeLists.txt.
- **Implementation:** Use inherited capability-aware launch helpers and local MoE pdl && current_device_supports_pdl() condition. Verify all applicable call sites, per-device capability and per-call opt-out, and Ada ordinary-stream ordering. Do not add a redundant PDL API or emulate PDL on Ada. Make minimal corrections only if tests find a bypass or target-specific compile/ordering failure.
- **Functional edge cases:** PDL requested true/false, SM89 and retained SM120a, SM86 if selected; unavailable capability query => safe policy, invalid/masked or switched device, mixed-target binaries only when selected. Inspect actual launch attributes and generated instructions; eager/captured MoE T1–8, GR cluster-vs-CTA choice, aux joins and repeated launches. SM89 emits no PDL attributes/instructions; preserve Blackwell opt-out. 
- **Acceptance:** T03-V01/V02 pass on applicable targets; inherited source verified with no unguarded alternative or ordering regression. No unnecessary launch-helper rewrite.
- **PRE-LIVE tests:** [T03-V01](../tests/02-correctness.md#t03-v01), [T03-V02](../tests/02-correctness.md#t03-v02)
- **FINAL-LIVE tests:** None.
