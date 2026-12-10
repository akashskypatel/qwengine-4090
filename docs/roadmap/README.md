# RTX 4090 engineering roadmap — Agile EPIC plan

**Status:** Rebaselined against merged fork [0b9b3d4](https://github.com/akashskypatel/qwengine-4090/commit/0b9b3d4322f37c30a1ed979563d4670958eb2c56), upstream [683d4fb](https://github.com/satellitedown/qwengine/commit/683d4fbe6715b3053f495cac34aac71e48eeb11a). T00 historical BUILD VERIFIED; QA01 IN REVIEW; QA01-MERGE next; QA04 CLOSED. [Rebaseline report](../reviews/UPSTREAM-4090-rebaseline.md) records source-backed deleted/modified/retained requirements. [Historical audit](https://github.com/akashskypatel/qwengine-4090/blob/a433fb1c7d74f99a70e6f701436b9d7cc94641db/qwengine-4090.md), audited source d6bbfc889f06817074a512d6c706abfb8ef38c0e, remains historical traceability, not current implementation baseline. No merged build or live qualification claimed.

**Outcome:** correct, reproducible and measured Qwen4-35B-A3B NVFP4 single-request inference on a physical 24 GiB RTX 4090, with separately qualified native Windows deployment. Keep SM89 compatibility, packed NVFP4 weights, A16 baseline, and host PLE. Do not claim any measured speed until tests execute. Linux baseline/optimization does not require completion of Windows; native Windows is a separate intended deployment gate. WSL is distinct. No new checkpoint/revision or broad precision change without evidence.

## Mandatory delivery sequence

**All substantive implementation and build verification must be complete before any actual model loading or inference.** Every live test, including the stock smoke and corrected baseline, is deferred to the final phase. Use host/synthetic CUDA tests and model-free microbenchmarks during implementation; stage all selected opt-in variants without promoting them. [QA04](epics/01-foundation.md#qa04) is the sole gate opening the final live qualification window. See [live qualification register](live-qualification.md) for the complete deferred queue and failure/re-freeze rule.

## Start here

- [Independent reviews, active handoffs and carry-forward findings](../reviews/README.md) — required reading before implementation; each epic now lists task-specific mandatory edge cases.

- [Current model-free upstream integration handoff](../reviews/UPSTREAM-4090-next-handoff.md) — first next turn.
- [Execution order, dependency gates and story status](execution.md)
- [Complete backlog and dependency register](backlog.md)
- [Validation protocol, numeric pass/fail thresholds and evidence contract](validation.md)
- [Audit-to-task traceability, scope and risks](traceability.md)
- [Final live qualification — freeze gate and deferred test register](live-qualification.md)

## Epics and test specifications

| Epic | Goal | Stories | Tests |
| --- | --- | ---: | --- |
| [Baseline, harness and evidence](epics/01-foundation.md) | Establish reproducible reference measurements, executable tests and evidence contracts before modifying hot paths. | 5 | [8 pre-live / 5 final-live](tests/01-foundation.md) |
| [MoE staging, cache and launch correctness](epics/02-correctness.md) | Eliminate conditional wrong-weight execution and admission/launch defects without scheduling changes. | 3 | [6 pre-live / 1 final-live](tests/02-correctness.md) |
| [Unified memory and feature admission](epics/03-memory.md) | Use exact layout-derived peak and persistent byte budgets for 24 GiB instead of inconsistent fixed estimates; keep packed experts and host PLE. | 7 | [12 pre-live / 7 final-live](tests/03-memory.md) |
| [Linux deployment, GPU selection and CPU portability](epics/04-deployment.md) | Install the intended fork, select consistent build/runtime device, preserve portable deployment behavior. | 5 | [8 pre-live / 4 final-live](tests/04-deployment.md) |
| [SM89 CUDA kernel performance](epics/05-kernels.md) | Profile first, test one kernel family/variant at a time; keep current schedules as controls. | 11 | [13 pre-live / 11 final-live](tests/05-kernels.md) |
| [Speculation, draft heads and L2](epics/06-speculation.md) | Improve accepted output per wall-clock second while preserving target distribution and explicit mode semantics. | 4 | [5 pre-live / 5 final-live](tests/06-speculation.md) |
| [Optional multimodal qualification and media](epics/07-multimodal.md) | Qualify requested media behavior explicitly and optimize vision only when measurements justify it. | 3 | [4 pre-live / 5 final-live](tests/07-multimodal.md) |
| [Native Windows 4090 deployment](epics/08-windows.md) | Native Windows is an intended user deployment target, independently gated from Linux tuning. WSL does not satisfy it. | 6 | [9 pre-live / 6 final-live](tests/08-windows.md) |
| [Qualification and deferred architecture](epics/09-release.md) | Publish only measured profiles; optional architectural work remains separate from single-session release. | 5 | [4 pre-live / 7 final-live](tests/09-release.md) |

**Total:** 49 stable top-level story IDs (some narrowed to inherited verification; including QA04 and optional/deferred work), 120 retained top-level test specifications (69 PRE-LIVE, 51 FINAL-LIVE), plus QA01 child tests including QA01-MERGE U-01..U-04, nine domains. Each story has priority, scope, prerequisite IDs, source areas, build-readiness and final acceptance, phase-specific test IDs, fail/stop and evidence/rollback. Test specs contain inputs, environment, procedure, PASS and FAIL. E09/E14 require separate child stories per shape/path if repeated. A04 is an RFC only, not an implementation monolith.

## Release boundaries

F01/F02 offload ownership/cache budget, F03/F04/T04–T06 admission (including new DFlash selector codebooks), F05/T07 vision and F10/T08 host memory remain required. F06/T03 source gating and F07/T09 fork bootstrap/cuBLAS link inherited/fixed in merge; verify rather than recreate. T10 mixed-device consistency still required. E01/E03/E06 inherited paths require validation; further tuning only if justified. F09 hardware A8 gate exists but missing quantizer K coverage remains, keep Auto A16 until qualified. F08 width controller unchanged. F11 optional audio remains explicit. Upstream profile/benchmark data external only; 64K/2048, 128K k8v4/2048 and 256K k8v8/512 are comparison configurations, not fork guarantees.

No dates, individual assignees, hardware results or issue numbers were invented. All live cases remain DEFERRED-LIVE until the final freeze gate passes. Suggested owner roles and thresholds are planning decisions subject to maintainer review before experiments. See execution.md.
