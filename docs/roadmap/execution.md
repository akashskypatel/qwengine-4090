# Execution, dependency gates and Agile workflow

[Roadmap](README.md) | [Backlog](backlog.md) | [Validation](validation.md)

## Milestones / waves (dependency-driven, not sprint dates)

| Gate | Stories / work | Exit criteria |
| --- | --- | --- |
| G0 Reference | T00, QA01, QA02 | Pinned reproducers and runnable evidence harness; if no GPU, hardware subtests BLOCKED. Safe source/host work may proceed. |
| G1 Correctness | T01, T02, T03; parallel T04, T05 | F01/F02 corrected and independently validated on GPU before affected configs qualify; host contracts exact; no SM89 PDL leak. |
| G2 Admission | T06 after T02/T04/T05, then T07 and T08 | Complete ledger, vision admission, host registration policy, early rejection, no hidden allocations. |
| G3 Deployment (parallel) | T09 then T10 | Correct fork origin, selected device and compile target, pre-allocation guard. |
| G4 Corrected reference | QA03 after G1–G3 and QA01/QA02 | Real 4090 reference, measured per-profile reserve and raw results; no unqualified feature silently advertised. |
| G5 Experiments | E01, E13, E02A/B, E03–E09, E10A/B, E11A/B, E14 | One candidate per change. Each ACCEPTED only on evidence or REJECTED/DEFERRED; unchanged control available. A8 repair E10A may be implemented before G4, but not enabled globally. |
| G6 Release | E12 after G4 | Integrated release re-run, measured defaults; no need to implement every E task. Windows claims require W06, media claims require applicable tests. |
| W Native Windows | W01–W04 in dependency order, W05, W06 | W06 real native 4090 evidence; not WSL or Linux cross-compile. Independent of most kernel optimization. |
| O Optional | DEP01–03, MM01–03, A01–04 | Separate qualification/decision; no dependency on these for base Linux text release unless support advertised. |

Dependencies in backlog.md are normative. G0 host reference capture is sufficient to start independent host remediation, but T00 remains BLOCKED for a missing required hardware smoke until hardware evidence exists; record a partial evidence gate G0-host and do not mark T00 DONE. T01–T10 can be implemented/tested at host level while hardware gates are blocked; a dependent may be developed against a pinned reviewed interface, but not marked qualified/DONE until prerequisites are satisfied. QA03 may be executed using a qualified native Windows build (W06 is not dependent on QA03); if no Linux hardware, defer Linux qualification rather than treating Windows as equivalent. Required platform-specific tests apply to the claimed platform. E06B may use accepted E06A or unchanged baseline after evidence-backed rejection; E02B tests combined candidate, E02A cannot become default independently.

## Status contract

- NOT STARTED / READY / IN PROGRESS / IN REVIEW / BLOCKED / DONE (required implementation).
- EXPERIMENT: NOT STARTED / IN PROGRESS / IN REVIEW / ACCEPTED / REJECTED / DEFERRED; failed correctness must be fixed or candidate reverted/disabled; rejection is a valid decision, not a passed improvement.
- Test: NOT RUN / PASS / FAIL / BLOCKED / N/A. N/A requires scope justification and approval, not absence of fixture/hardware. A missing required test blocks DONE/ACCEPTED. No default promotion if hardware unavailable.
- One story = narrow independently testable change; split larger work into child IDs before coding, with explicit deps/test IDs. No unrelated refactors, no combining up/down, GDN/MoE slices, A8 repair/performance, vision residency/attention, or Windows file/host/CPU/process/build.

## Definition of ready / done

Ready: owner/role, pinned input revision, dependency decision, scope/paths, test data and expected assertions known; if hardware absent identify BLOCKED tests, not phantom PASS. Done: code review, linked commit/PR, every applicable test PASS with raw evidence, required shared regression gates, docs/flags/memory contract updated, rollback clear, no open correctness defect. Record current status in backlog.md (one source of truth) with evidence links. Local branch/PR strategy is maintainer choice; no assignees or sprint dates prescribed.

## Work item evidence template

```yaml
task_id: T01
status: IN_REVIEW
baseline_commit: <sha>
candidate_commit: <sha>
depends_on: []
tests:
  - id: T01-V01
    result: NOT_RUN
    evidence: null
    observed: null
    expected: <test pass parameters>
    reason: null
platform: <native-linux|native-windows|wsl|host-only>
decision: <pending|done|accepted|rejected|deferred|blocked>
rollback: <commit/flag>
reviewer: <reviewer>
```

Commit evidence paths or link immutable artifacts (avoid checkpoint weights, secrets, oversized profiler traces in Git). For each decision state what was tested vs not, compare baseline/candidate, and note platform/feature limits. Rebaseline when driver/toolkit, model, adapter, clocks, policy or OS changes. An implementation agent may work on one ready story at a time; an independent reviewer checks code, test evidence and integration, not just procedural status.
