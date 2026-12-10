# RTX 4090 engineering roadmap — functional scope

Merged source 0b9b3d4; upstream 683d4fb. Current policy: substantive functional/numerical/resource/platform/performance tests only. Historical reviews and upstream rebaseline are reference material; the functional-test scope and current epic/test documents supersede their procedural requirements. [Functional-test scope](../reviews/FUNCTIONAL-TEST-SCOPE.md). T00 historical reference accepted; **QA01 next**, merged functional integration; QA04 CLOSED. [Current implementation handoff](../reviews/FUNCTIONAL-TEST-next-handoff.md). [Upstream source rebaseline](../reviews/UPSTREAM-4090-rebaseline.md) explains inherited features; do not duplicate them.

## Delivery boundary

**All selected substantive implementation and build verification precede any actual model loading or inference.** PRE-LIVE: ordinary builds, actual host tests and synthetic GPU tests. QA04 is a human-controlled milestone, not a test or a verification framework. FINAL-LIVE: real checkpoint/drafter/adapter/vision/audio loads, inference, model-backed tests, benchmarks, quality and soak. Fix substantive failures before continuing live. No procedural-only tests or test-framework remediation epics.

## Active documents

- [Backlog](backlog.md) — remaining stories and test IDs
- [Execution](execution.md) — dependency and phase rules
- [Validation](validation.md) — actual numerical, resource, quality and performance acceptance
- [Traceability](traceability.md) — source defects and substantive requirements
- [Final live tests](live-qualification.md) — only after QA04
- [Functional findings and current handoff](../reviews/README.md)

## Epics and tests

| Epic | Goal | Tracking IDs | Functional test specifications |
| --- | --- | ---: | --- |
| [Baseline, harness and evidence](epics/01-foundation.md) | Establish reproducible reference measurements, executable tests and evidence contracts before modifying hot paths. | 5 | [3 pre-live / 4 final-live](tests/01-foundation.md) |
| [MoE staging, cache and launch correctness](epics/02-correctness.md) | Eliminate conditional wrong-weight execution and admission/launch defects without scheduling changes. | 3 | [6 pre-live / 1 final-live](tests/02-correctness.md) |
| [Unified memory and feature admission](epics/03-memory.md) | Use exact layout-derived peak and persistent byte budgets for 24 GiB instead of inconsistent fixed estimates; keep packed experts and host PLE. | 7 | [7 pre-live / 7 final-live](tests/03-memory.md) |
| [Linux deployment, GPU selection and CPU portability](epics/04-deployment.md) | Install the intended fork, select consistent build/runtime device, preserve portable deployment behavior. | 5 | [6 pre-live / 4 final-live](tests/04-deployment.md) |
| [SM89 CUDA kernel performance](epics/05-kernels.md) | Profile first, test one kernel family/variant at a time; keep current schedules as controls. | 11 | [12 pre-live / 11 final-live](tests/05-kernels.md) |
| [Speculation, draft heads and L2](epics/06-speculation.md) | Improve accepted output per wall-clock second while preserving target distribution and explicit mode semantics. | 4 | [4 pre-live / 5 final-live](tests/06-speculation.md) |
| [Optional multimodal qualification and media](epics/07-multimodal.md) | Qualify requested media behavior explicitly and optimize vision only when measurements justify it. | 3 | [3 pre-live / 5 final-live](tests/07-multimodal.md) |
| [Native Windows 4090 deployment](epics/08-windows.md) | Native Windows is an intended user deployment target, independently gated from Linux tuning. WSL does not satisfy it. | 6 | [6 pre-live / 6 final-live](tests/08-windows.md) |
| [Qualification and deferred architecture](epics/09-release.md) | Publish only measured profiles; optional architectural work remains separate from single-session release. | 5 | [3 pre-live / 5 final-live](tests/09-release.md) |

**Total:** 49 stable tracking IDs (T00 historical, QA04 milestone, A04 deferred RFC; 46 test-bearing stories), 98 functional specifications (50 PRE-LIVE / 48 FINAL-LIVE). Of the previous 120, 9 retired and 13 consolidated; no new mandatory child test IDs. Optional/experimental tests apply only to selected features or variants. One actual run may satisfy several IDs if it exercises the same requirements.

## Release scope

Correctness of production offload/cache, exact memory admission, host/vision capacity, selected device/runtime and native Windows remain required. Upstream PDL/bootstrap/GR/PRMT/down-schedule support is inherited and needs only relevant functional regression, not duplicate implementation. Optional experiments require measured benefit with unchanged correctness. Upstream benchmark figures are external reference data. WSL does not qualify native Windows. All unresolved substantive findings remain assigned in [carry-forward](../reviews/carry-forward.md).
