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
| [Current implementation handoff](QA01-R01B-next-handoff.md) | R01D next (P0), B-R02 then C; consolidated QA01 only after all pass |

[Carry-forward findings register](carry-forward.md) | [Roadmap backlog](../roadmap/backlog.md) | [Execution policy](../roadmap/execution.md).

Review focus: actual code/design/architecture and test completeness, not merely procedural defects. Explicitly distinguish observations from causal hypotheses, past evidence from independently rerun results, PASS from BLOCKED/DEFERRED-LIVE, and measured hardware evidence from synthetic. Do not record intermittent numerical failures as successful qualification. Each review/handoff states what was verified and any limitations; do not silently waive earlier findings. 
