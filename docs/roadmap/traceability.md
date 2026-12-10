# Traceability, scope and risks

[Roadmap](README.md) | [Updated review](https://github.com/akashskypatel/qwengine-4090/blob/a433fb1c7d74f99a70e6f701436b9d7cc94641db/qwengine-4090.md) | [Backlog](backlog.md)

## Test sequencing

Substantive correctness/safety/quality/performance acceptance retained. [Functional-test scope](../reviews/FUNCTIONAL-TEST-SCOPE.md) removes procedural and duplicate test obligations; historical audit maps defects, not mandatory procedural work. All actual model tests remain FINAL-LIVE after QA04.

## Independent findings

| Finding | Required / conditional work | Qualification evidence |
| --- | --- | --- |
| F01 wrong expert layer on looped offloaded prefill | [T01](epics/02-correctness.md#t01) (P0), [A02](epics/09-release.md#a02) deferred | T01-V01..V03; exact layer identity, producer+consumer completion; no loop-offload release until GPU passes |
| F02 63 vs 64 slots and pool budget growth | [T02](epics/02-correctness.md#t02), [T06](epics/03-memory.md#t06) | T02-V01..V02, T06-V01..V02; 113246976-byte round-trip and 64 distinct routes |
| F03 loop adapter metadata | [T04](epics/03-memory.md#t04), [T06](epics/03-memory.md#t06) | T04-V01..V02, shared plan/allocation, resolved rank/core/depth |
| F04 draft head, DFlash weight and load peaks | [T05](epics/03-memory.md#t05), [T06](epics/03-memory.md#t06) | T05-V01/V02, 32K/49K, FP8/BF16, host/device selector codebooks, exact layout/phase peaks |
| F05 vision scratch admission | [T07](epics/03-memory.md#t07), [QA01](epics/01-foundation.md#qa01) | T07-V01..V02; real fixture, low text chunks, 8192/16384 cap |
| F06 SM89 PDL attribute — inherited source fix | [T03](epics/02-correctness.md#t03) | T03-V01..V02; verify actual capability and per-call opt-out, no redundant PDL rewrite |
| F07 wrong repo / mixed GPU — fork bootstrap source fixed, device residual | [T09](epics/04-deployment.md#t09), [T10](epics/04-deployment.md#t10) | T09/T10 verify inherited bootstrap/toolkit/pins, complete UUID/remap/early mismatch |
| F08 pinned full Auto DFlash width | [E02A](epics/06-speculation.md#e02a), [E02B](epics/06-speculation.md#e02b) | deterministic 2-of-7 repro, warmed width and accepted tokens/s |
| F09 incomplete A8 widths | [E10A](epics/05-kernels.md#e10a), [E10B](epics/05-kernels.md#e10b) | inherited hardware gate; missing quantizer widths/registry/head contract before opt-in evaluation |
| F10 host memory registration | [T08](epics/03-memory.md#t08), [A01](epics/09-release.md#a01), [DEP03](epics/04-deployment.md#dep03), [W02](epics/08-windows.md#w02) | injected failures, T>96 prefill, actual memory kinds, host budget |
| F11 absent/failing audio helper | [MM01](epics/07-multimodal.md#mm01), [W04](epics/08-windows.md#w04) | explicit unavailable/failure, no silent audio omission |

## Roadmap coverage

| Independent review turn | Plan ID(s) |
| --- | --- |
| T00 (historical only) | [T00](epics/01-foundation.md#t00) — closed; current production regressions T01/T02 |
| T01 | [T01](epics/02-correctness.md#t01) |
| T02 | [T02](epics/02-correctness.md#t02) |
| T03 | [T03](epics/02-correctness.md#t03) |
| T04 | [T04](epics/03-memory.md#t04) |
| T05 | [T05](epics/03-memory.md#t05) |
| T06 | [T06](epics/03-memory.md#t06) |
| T07 | [T07](epics/03-memory.md#t07) |
| T08 | [T08](epics/03-memory.md#t08) |
| T09 | [T09](epics/04-deployment.md#t09) |
| T10 | [T10](epics/04-deployment.md#t10) |
| E01 | [E01](epics/03-memory.md#e01) |
| E02 | [E02A](epics/06-speculation.md#e02a), [E02B](epics/06-speculation.md#e02b) |
| E03 | [E03](epics/05-kernels.md#e03) |
| E04 | [E04](epics/05-kernels.md#e04) |
| E05 | [E05](epics/05-kernels.md#e05) |
| E06 | [E06A](epics/05-kernels.md#e06a), [E06B](epics/05-kernels.md#e06b) |
| E07 | [E07](epics/05-kernels.md#e07) |
| E08 | [E08](epics/05-kernels.md#e08) |
| E09 | [E09](epics/05-kernels.md#e09) |
| E10 | [E10A](epics/05-kernels.md#e10a), [E10B](epics/05-kernels.md#e10b) |
| E11 | [E11A](epics/06-speculation.md#e11a), [E11B](epics/06-speculation.md#e11b) |
| E12 | [E12](epics/09-release.md#e12) |
| KV compression profile | [E13](epics/03-memory.md#e13) |
| Existing shared/routed overlap or targeted fusion | [E14](epics/05-kernels.md#e14) |
| CPU ISA portability, AVX2, WSL | [DEP01](epics/04-deployment.md#dep01), [DEP02](epics/04-deployment.md#dep02), [DEP03](epics/04-deployment.md#dep03) |
| Optional multimodal | [MM01](epics/07-multimodal.md#mm01), [MM02](epics/07-multimodal.md#mm02), [MM03](epics/07-multimodal.md#mm03) |
| Native Windows | [W01](epics/08-windows.md#w01), [W02](epics/08-windows.md#w02), [W03](epics/08-windows.md#w03), [W04](epics/08-windows.md#w04), [W05](epics/08-windows.md#w05), [W06](epics/08-windows.md#w06) |
| Bounded staging, looped graph, non-prefix placement, concurrency | [A01](epics/09-release.md#a01), [A02](epics/09-release.md#a02), [A03](epics/09-release.md#a03), [A04](epics/09-release.md#a04) |
| Integrated implementation/build freeze before any model load | [QA04](epics/01-foundation.md#qa04), QA04-V01/V02 |
| Expanded test and evidence coverage | [QA01](epics/01-foundation.md#qa01), [QA02](epics/01-foundation.md#qa02), [QA03](epics/01-foundation.md#qa03) |

## Risk register

| Risk | Impact / disposition | Trigger / mitigation |
| --- | --- | --- |
| Wrong layer weights in looped staging | Critical correctness | F01 sequence; block affected support until T01 test passes; safe sequential/no-lookahead fallback |
| Actual 24 GiB available lower than physical | High | Complete ledger and measured configurable reserve; external VRAM race explicit error; no unconditional fit promise |
| Host page/pin pressure, WDDM or WSL | High | Separate host ledger, fault injection, PLE cold/warm, early reject or bounded staging; qualify each OS |
| Numeric/quality drift | High | Preserve target distribution, A16/K8V8 controls, versioned fixture and C-NUM/C-DIST/C-QUALITY |
| False utilization or microbench win | Medium | 64/128 CTAs not exclusive SM assignment, QSA cap alone creates empties at 2051 keys, L2 nominal fit not residency; C-PERF end-to-end |
| No GPU, model, compiler or fixtures | High | Host and synthetic GPU tests allowed; real-model tests intentionally DEFERRED-LIVE until QA04, then missing hardware/fixtures BLOCKED; no speed claim |
| Optional architecture scope creep | Medium | Separate A/MM/DEP tracks, E09/E14 children; A04 RFC only; one active request is not continuous batching |
| Source/revision divergence | Medium | Pin audit and baseline; read current files before implementation, rebaseline if drift; preserve manifest and upstream attribution |

## Decisions and non-goals

Do not rewrite the engine, expand NVFP4 experts to FP8/BF16, globally enable A8, assume a 4090 needs CPU AVX512, change checkpoint without separate approval, claim PDL driver behavior beyond capability gating, or promise all 40 layers fit every context. Do not implement speculative larger contexts beyond model limit. Use explicit SM89 control. Inherited architecture lists may be selected only with verified compile/device compatibility; no unverified fatbin support claim. Default to evidence-backed safe existing behavior when experiments fail. Priorities, proposed quantitative gates, and directory organization are maintainer-reviewable planning choices. Source-derived byte estimates from the independent audit are regression arithmetic, not measured VRAM.

**Current scope authority:** [Functional-test scope](../reviews/FUNCTIONAL-TEST-SCOPE.md). No procedural tests, historical QA01 child gate, separate stock inference smoke or QA04 test IDs.
