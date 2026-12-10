# Active substantive carry-forward findings

[Scope decision](FUNCTIONAL-TEST-SCOPE.md) supersedes older procedural findings. Historical review reports and [previous full register](https://github.com/akashskypatel/qwengine-4090/blob/8cf279ee38e99cafc8c2b794039a58a31ece892f/docs/reviews/carry-forward.md) are preserved, not active requirements. Do not implement remaining test-framework hardening or create follow-up turns for it.

| Finding / source | Owner | Functional requirement |
| --- | --- | --- |
| T00 R00-01 | QA02 | OPEN: remove unsafe profiler default /mnt/data/qwen4/nvfp4; safe --help/-h, required --model-dir, reject invalid/missing arguments before loader, actual errors nonzero. |
| F01 | T01 | OPEN: actual staging buffer layer identity, producer/consumer events, 27→27→27→28 and T96/97 boundaries; independent distinct-weight parity. |
| F02 / T00 expert layout | T02 | OPEN: exact 64-slot/113246976-byte minimum, actual allocator no hidden growth, 452987904-byte layer, all-pinned decline, correct cache modes. |
| F03/F04 | T04/T05/T06 | OPEN: shared resolved loop metadata, exact optional weight/device/host phase bytes incl DFlash codebooks, explicit admission before load. |
| F05 / R01B MRoPE coverage | T07/MM03 | OPEN: independent vision capacity and patch buffer/grid/alias checks; nonzero K, multiple Q/indexer heads, nonrotary/sentinel rows; real encoder parity only after QA04. |
| F06 | T03 | SOURCE ADDRESSED by merged capability guards; actual synthetic launch/graph and opt-out regression. |
| F07 / missing cuBLAS link | T09/T10 | SOURCE ADDRESSED bootstrap and link; actual clean install/update/dependency behavior; mixed UUID/visible ordinal/architecture early mismatch remains open. |
| F08 | E02A/B | OPEN: adaptive width 2-of-7, accepted-token distribution and graph admission. |
| F09 | E10A/B | OPEN missing quantizer K/epilogue contract; hardware capability guard inherited, Auto A16. |
| F10 / upstream codebook placement | T08/T06/T05/E01 | OPEN: safe actual host/device budget, forced placement early refusal, registration/null mapped pointer failure, partial load and cleanup, bounded staging. |
| F11 | MM01 | OPEN: no silent omission of requested audio, explicit dependency/helper error. |
| T00-R01 R01-03 | W01/T09 | OPEN: actual Windows loader/installer path handling, reserved names incl extensions/trailing spaces/dots/case collisions; not historical manifest-checker selftests. |
| R01A/R01D | QA01 | Accepted production loop reduction WAR/alias repair (66188a0), actual prior 0/100 idle + 0/100 contention vs 34/100 stock contention; preserve ordinary loop numerical regression, no mandatory historical 400-trial rerun or runner selftests. |
| R01B/R01B-R02 | QA01/T07 | Accepted independent synthetic MRoPE oracle and bounded malformed fixture parsers; keep actual numerical/finite/overflow/cap/read failures and role separation. No extra digest/generator/sidecar/provenance tests. |
| QA01 R01/R02/R03 and B-11a | QA01 | Actual default mixed suite stays model-free even with contaminated environment; no real mock PASS; absent/invalid fixture nonpassing. **Existing gate hardcoded CLOSED; successful explicitly selected real tests must be reachable after QA04.** Simplify actual gate/outcomes, test positive/negative using safe stub before QA04. No custom ledger/authorization framework. |
| Merged upstream source | QA01 | NEXT: normal SM89 build and real functional synthetic regression incl new codec assertions, preserved fork paths. No independent archive/extraction/tool/plan verification turn. |
| Native file safety | W01/W05 | Actual safe bounded Windows file/fixture reads, valid/invalid path and correct errors/cleanup; no mandated cryptographic consumed-byte authentication, provenance or same-size replacement test for QA fixtures. |

**Retired by scope, not claimed fixed:** all independent artifact/source/tool/reference/plan identity enforcement, exact CTest registry/property/inventory validation, strict qualification runners, cryptographic fixture provenance and byte-authentication, artificial assertion counts, custom ledger matrices, repetition-script/verdict selftests and freeze-token/manifest verification from R00/R01, R01C, CA2, B-11, B1R2, B2 and C-C. Prior accepted substantive code remains; no procedural gap blocks progression. A normal test cannot hide an actual failure or report zero meaningful assertions as passing; simply execute the required real functional assertions and use their actual outcome. Source/build/settings recorded normally.

QA04 remains the only sequencing milestone: all selected implementation, builds and actual applicable functional PRE-LIVE tests complete before real model use.
