# Independent reviews and implementation handoffs

This directory is the durable review authority for the RTX 4090 roadmap. Every subsequent independent review and next implementation handoff must be committed here on the working branch. Do not leave substantive findings only in chat or an implementation agent's summary. Use unique task/revision filenames, preserve history, link source SHA and evidence, severity, exact code paths, test pass/fail criteria and dispositions. Update carry-forward register with open/assigned/closed state and evidence. Keep remediation turns independently reviewable. No actual model loading or inference until QA04 PASS.

| Review / reference | Disposition |
| --- | --- |
| [Original roadmap and audit](../roadmap/README.md) | F01–F11 + implementation and final-live gates |
| T00 / T00-R01 (reviewed 252c6f7) | Accepted with assigned follow-ups; [evidence](../../evidence/T00-R01/summary.md) and [carry-forward](carry-forward.md) |
| QA01 (reviewed 6728af6) | Changes requested; original eight findings preserved in [carry-forward](carry-forward.md) and [R01A review](QA01-R01A-review.md) |
| [QA01-R01A review](QA01-R01A-review.md) | Partial core source acceptance; QA01 parent IN REVIEW; R01B/C/D required |
| [Original B/C/D implementation handoff](QA01-next-handoff.md) | Historical detailed acceptance criteria, still normative where not superseded |
| [QA01-R01B review](QA01-R01B-review.md) | Core oracle and synthetic numerical evidence accepted; bounded fixture/mock follow-up required |
| [R01B follow-up criteria](QA01-R01B-next-handoff.md) | B2-01..04 and C-08 remain normative |
| [QA01-R01D review](QA01-R01D-review.md) | Production reduction/alias repair accepted; 200 fixed trials, zero failures; strict runner follow-ups in C |
| [R01D follow-up criteria](QA01-R01D-next-handoff.md) | C-09a..c remain normative; production repair accepted |
| [QA01-R01B-R02 review](QA01-R01B-R02-review.md) | Checked fixture arithmetic, bounded parser, distinct mock identity accepted; residual C obligations |
| [Original R01C child criteria](QA01-R01C-handoff.md) | C-01..10 remain normative; C-B/C-C unchanged |
| [QA01-R01C-A review](QA01-R01C-A-review.md) | Core freeze closure, parser, skip mechanism accepted; exact registry/ledger/default host dispatch incomplete |
| [C-A-R02 criteria](QA01-R01C-A-R02-handoff.md) | CA2-01..04 remain normative where not superseded |
| [QA01-R01C-A-R02 review](QA01-R01C-A-R02-review.md) | Scoped repairs accepted for progression; C-B integration findings B-11a/b/c mandatory |
| [B1/B2 original criteria](QA01-R01C-B-handoff.md) | Original B1/B2 requirements and B-11a/b/c remain normative |
| [QA01-R01C-B1 review](QA01-R01C-B1-review.md) | Partial acceptance: observed identity and bounded reader accepted; independent trust/complete plan and actual consumed bytes incomplete |
| [B1-R02 original criteria](QA01-R01C-B1-R02-handoff.md) | Retained; pre-merge candidate manifest equality superseded by merged identity amendment |
| [Upstream 4090 rebaseline](UPSTREAM-4090-rebaseline.md) | Remote merge verified; all nine epics updated, obsolete implementation proposals removed; current candidate unverified |
| [Current implementation handoff](UPSTREAM-4090-next-handoff.md) | QA01-MERGE next, then B1-R02 (amended stock vs candidate identity), B2/C-C/consolidated QA01 |

[Carry-forward findings register](carry-forward.md) | [Roadmap backlog](../roadmap/backlog.md) | [Execution policy](../roadmap/execution.md).

Review focus: actual code/design/architecture and test completeness, not merely procedural defects. Explicitly distinguish observations from causal hypotheses, past evidence from independently rerun results, PASS from BLOCKED/DEFERRED-LIVE, and measured hardware evidence from synthetic. Do not record intermittent numerical failures as successful qualification. Each review/handoff states what was verified and any limitations; do not silently waive earlier findings. 
