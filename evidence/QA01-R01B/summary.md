# QA01-R01B Evidence Summary — Independent model-free MRoPE reference, bounded fixture, mock loader boundary, independent subcase dispatch

- **Task:** QA01-R01B (QA01 independent review returned **CHANGES REQUESTED**; this is the second fix turn, R01B only)
- **Implementation commit:** `fc4dd7e7ff29f3ab15f633830443b2b8fc2d7944` (branch `traycer/qwengine-4090-dapper-sparrow`, parent `789ee89` = review docs)
- **Run ID:** `20261210T011258Z`
- **Platforms:** `windows-host` (host-only Python tooling + source archive) and `linux-x86_64-wsl2` (dev build + CUDA qualification on RTX 4090)
- **Phase:** PRE-LIVE. QA04 freeze respected throughout: no model, adapter, drafter, or vision weights fetched, opened, or loaded; no inference started. The real-artifact boundary was exercised in **negative/mock mode** with synthetic paths and an instrumented mock loader.

## Scope: R01B only

The QA01 independent review returned CHANGES REQUESTED, split into fix turns. **This run addresses R01B only** (scope R04/R08 + the A-02/A-03 fixture/callback portion, requirements B-01..B-06). R01C and R01D are later turns and are **not** implemented here.

| Turn | Review items | Status |
|---|---|---|
| R01A | R01 structural phase isolation, R02 per-subcase fixture resolution, R03 accurate outcome tracking | Done (commit `df1cc83`) |
| **R01B** | **R04 independent deterministic versioned model-free MRoPE reference, R08 bounded fixture validation + runner fixture supply, A-02/A-03 mock loader boundary + independent embed/MRoPE dispatch** | **This run** |
| R01C | R05 anchored `^PRE_LIVE$`, R06 exact phase labels, R07 command/subcase validation + approved exclusion manifest + executed-vs-required reconciliation + `--no-tests=error` + mandatory source/reference/artifact binding | Not implemented (later turn) |
| R01D | Loop shared-memory reduction WAR / restrict alias correctness, deterministic synthetic regression (D-01..D-04) | Not implemented (independently eligible later turn) |

## Verdicts

| Item | Verdict | Basis |
|---|---|---|
| B-01 (independent deterministic reference + provenance) | **PASS** | `qa01_mrope_reference.py`: deterministic (no RNG), documented-config-only math (never the kernels), 52588-byte QWMO v1 fixture, sha256 `426e1636…` byte-identical across Windows host + WSL2 + sessions; provenance sidecar (generator sha256 `1d9dda6a…`, seed, format, config, case table); reference selftest 15/15 |
| B-02 (real kernels on synthetic tensors) | **PASS** | `vision_mrope.mrope_parity` PASS: qsa_grid / indexer_split (62+2, alt 63) / decode_delta (0,-34,+5) on RTX 4090; all errors 0.00178–0.00195 < 0.01; all outputs asserted finite; first block 0.00000 vs straddling last block 0.00182 (ring_mrope block-completion verified) |
| B-03 (robust bounded parser) | **PASS** | `qa01_mrope_oracle.h` pure-host bounded parser; guard selftest rejects all 11 malformed classes with exact diagnostic + rc=1, host-only (no CUDA allocation, no loader callback); valid fixture passes |
| B-04 (injectable mock loader boundary) | **PASS** | Mock reached exactly once AFTER fixture validation (`QA01-MOCK-CALLS=1` + PASS); zero callbacks on malformed oracle / absent oracle / no allow flag; fake model dir never opened; no real loader invoked |
| B-05 (independent dispatch) | **PASS** | Default + valid oracle + contaminated env => `executed: embed_inject, mrope_parity` PASS, zero FINAL_LIVE markers; embed_inject alone => independent PASS (no fixture); missing oracle => parity BLOCKED, aggregate not PASS |
| B-06 (build + register + run; vision_mrope no longer BLOCKED) | **PASS** | Build exit 0; 3 new registrations; **suite-level `vision_mrope` PASSED (exit 0)** with the supplied oracle where R01A left it BLOCKED (exit 2); 16/16 PRE_LIVE pass; runner exit 0 |
| R01A regression (19 guard cases) | **PASS** | Guard selftest 36/36 (R01A's 19 + 17 new) |
| QA04 freeze | **Respected** | No real artifact loaded; boundary exercised negative/mock-only |
| QA01-V02 (live qualification) | **DEFERRED-LIVE** | Unchanged — post-QA04, SM89, real fixtures |
| T00-V02 | **DEFERRED-LIVE** | Unchanged |

**No consolidated PASS is claimed.** R01D (loop correctness) is not complete, so per the handoff closing rule QA01 stays **IN REVIEW** and this run is returned for independent review on its own.

## R01B acceptance (reviewer wording, B-01..B-06)

> B-01 reproducible nonempty fixture with exact dimensions and provenance; CPU vs independently expected simple cases exact/tolerance. B-02 existing errors <0.01, all finite, correct block completion and exact positions. B-03 explicit nonzero fail/blocked, no CUDA allocation or loader callback, bounded memory; valid synthetic fixture passes parser. B-04 valid mock called exactly once AFTER fixture validation, executed assertion and PASS; invalid/unauthorized zero callbacks with correct nonzero/deferred status; no real loader invoked. B-05 embed and synthetic parity execute; FINAL_LIVE callback count zero; embed independent PASS, missing required parity BLOCKED, aggregate not PASS. B-06 correct per-subcase actual outcomes; vision_mrope no longer BLOCKED with supplied synthetic oracle; no model load.

All six clauses are proven by the guard selftest (36/36), the `vision_mrope` / `vision_mrope.embed_inject` / `vision_mrope.mrope_parity` / `qa01_mrope_reference_selftest` CTest entries (all PASS), and the recorded raw outputs (`vision-mrope-focus.log`, `guard-selftest-standalone.log`, `run-console.log`).

## R01B implementation overview (commit `fc4dd7e`)

- **`tests/qa01_mrope_reference.py` (new, B-01):** independent, deterministic, model-free MRoPE reference + synthetic oracle fixture generator. Format **QWMO v1** (little-endian): 148-byte global header (magic `QWMO`, version, rotary_dim=64, n_pairs=32, inv_freq f32[32], n_cases) + per-case 36-byte header + payload. 6 deterministic cases: `qsa_grid` id=1 (T=64, grid 2×4×8), `indexer_split` id=2 (split=62) and id=3 (split=63, alternate unaligned), `decode_delta` ids 4/5/6 (logical_pos=64, delta 0/-34/+5). Reference math from the documented configuration only (theta=1e7, axis=f%3 round-robin, angle=float32(float32(pos)·inv_freq)); **never from the kernels under test**. `<out>.provenance.json` sidecar records generator sha256, seed, format, config, case table, fixture sha256/bytes. 11 `--negative` modes (bad-magic, truncated, trailing-bytes, zero-seq, short-seq, rotary-dim, grid-mismatch, overflow-seq, overflow-pos, nonfinite-ref, inv-freq-tamper) + a 15-check `--selftest`.
- **`tests/qa01_mrope_oracle.h` (new, B-03):** pure-host, bounded parser/validator. Validates magic/version/rotary_dim/n_pairs/inv_freq-formula (1e-6 relative)/case-shape/grid-product/position-range/finite-reference/case_id-uniqueness/exact-size (no trailing bytes) **before any large allocation** (seq_len bounds checked before payload sizing; 64 MiB file cap; every read bounds-checked). Throws `std::runtime_error` with an explicit grep-able diagnostic per rejected class. Self-contained includes.
- **`tests/test_vision_mrope.cu` (restructured, B-02/B-04/B-05):** `mrope_parity` now checks `qsa_qk_norm_rope` 3D MRoPE, decode `rope_delta`, and `indexer_prepare` ring_mrope against the independent oracle (real kernels, synthetic tensors, err<0.01, explicit whole-buffer finiteness assertions — the tolerance check alone cannot catch NaN). The circular pre-R01B decode assertion (expected angles from the kernel's own `kQsaRopeInvFreqBits`) is replaced by the fixture. Per-subcase independent outcomes (per-subcase try/catch, no `stop_early`); oracle parsed host-only before any CUDA context; GPU availability explicit (`cudaGetDeviceCount` → BLOCKED, never a silent skip). `vision_weights` gets exactly ONE artifact access point (`load_vision_artifacts`) with a host-only **mock loader mode** (`QWENGINE_QA01_MOCK_LOADER=1`) proving the boundary is reached exactly once and only after fixture validation, never opening a file.
- **`tests/CMakeLists.txt`:** register `vision_mrope.embed_inject` + `vision_mrope.mrope_parity` (independent PRE_LIVE entries, B-05) and `qa01_mrope_reference_selftest`; guard selftest gains `--generator`.
- **`tests/qa01_test_inventory.json`:** 3 new entries; `mrope_parity` fixtures → `QWENGINE_VISION_MROPE_ORACLE`; new env vars documented.
- **`tests/qa01_guard_selftest.py`:** B-03 (11 parser rejections), B-04 (4 mock-boundary cases), B-05 (independent dispatch) cases; G/H switch to the oracle fixture; `GUARD_ENV_VARS` += the 2 new vars; `--generator` arg; docstring updated.
- **`tests/qa01_pre_live.sh`:** step 3 fixture supply (generate oracle into `$BUILD_DIR/qa01-fixtures/`, verify nonempty, log sha256, export `QWENGINE_VISION_MROPE_ORACLE`; failure → BLOCKED exit 2); unset list += the 2 new vars; steps renumbered. Additive only — the runner integrity logic (reference identity, inventory, filtered ctest) is untouched (R01C scope).

## Test results summary

- **Windows host** (`windows-host/fc4dd7e/20261210T011258Z/`): MRoPE reference selftest **15/15** (rc=0); inventory selftest **11/11** (rc=0); fixture provenance (generator sha256 `1d9dda6a…`, fixture sha256 `426e1636…`, 52588 bytes). Source archive `b115dacc…` created here.
- **WSL2** (`linux-x86_64-wsl2/fc4dd7e/20261210T011258Z/`):
  - **Build PASS** — exit 0; compile-check (`test_vision_mrope`) built+linked cleanly first, then full dev build (`DEV_BUILD_DONE`, `QA01_R01B_WSL_BUILD_DONE`); 8 test executables hashed fail-closed; archive sha256 re-verified.
  - **Fixture supply PASS** — oracle 52588 bytes, sha256 `426e1636…` (byte-identical to the Windows host), exported.
  - **Inventory gate PASS** — 20 registered tests (17 PRE_LIVE, 3 FINAL_LIVE), exact name-set match incl. the 3 new registrations.
  - **Official runner (primary result, `run-console.log`):** **16/16 PRE_LIVE tests passed (100%)**; **runner exit 0** — this **resolves the R01A interim state** (exit 8 / `vision_mrope` BLOCKED). `loop` PASSED (0.93 s) this run.
  - **Guard selftest (R01B acceptance):** **36/36** as the ctest entry (6.96 s) and standalone (`GUARD_SELFTEST_STANDALONE_EXIT=0`).
  - **vision_mrope focus (`vision-mrope-focus.log`):** suite PASS with oracle; `--subcase mrope_parity` PASS (all 6 cases, errors 0.00178–0.00195); `--subcase embed_inject` PASS; missing-oracle default dispatch BLOCKED (rc=2) — the old/new contrast.
- **`t00_repro`:** PASS-BY-REFERENCE to `evidence/T00-R01/` run `20261209T210246Z` (not re-run per the carried-forward disposition; excluded via the explicit audited filter `-E '^t00_repro$'`).
- **FINAL_LIVE subcases:** not run (DEFERRED-LIVE until after QA04); the vision_weights boundary proven in negative/mock mode only.

## Key findings and disclosures

1. **The R01A interim BLOCKED state is resolved, not special-cased.** With the independent oracle supplied by runner step 3, `vision_mrope` PASSes (exit 0). The missing-mandatory-fixture path still BLOCKS (exit 2, never PASS) — proven separately in `vision-mrope-focus.log` (default dispatch without the oracle). The R03 contract is intact.
2. **No circular oracle (R04).** The expected cos/sin are derived only from the documented configuration, never from the kernels. The generator's double-precision inv_freq differs from the kernel's HF float32 table by ≤1 ulp in 15/32 entries; the resulting ~2.3e-6 cos/sin deviation is absorbed by the parser's 1e-6 relative tolerance and is orders of magnitude below the 0.01 parity tolerance. The observed max_err (~0.0018–0.00195) is dominated by BF16 output quantization (~0.008 limit), consistent with the pre-R01B PyTorch-golden parity — i.e. the independent reference agrees with the kernels to the same accuracy the real golden did.
3. **`loop` passed this run; the flake is NOT fixed.** `loop` PASSED (0.93 s) under the same 2072 MiB-free GPU pressure as R01A. The pre-existing `workspace_entry` numerical transient (R01A: 10/30 standalone) did not reproduce. R01B did not touch the loop kernel; the root cause (shared-scratch WAR / restrict alias) is **QA01-R01D scope**. A single PASS does not retire the flake — it remains an open pre-existing follow-up, disclosed honestly.
4. **The legacy golden parser is retained but fenced.** `GoldenFixture`/`load_golden`/`compare_bf16` are kept ONLY for the FINAL_LIVE `vision_weights` real-mode path; hardening them to the bounded style is deferred. The model-free `mrope_parity` path never touches them. Recorded, not silent.
5. **Registry numbering quirk persists (pre-existing).** The runner log's "Test #N"/"N/16" is ctest's internal display ID, which differs from the registry position after the excluded FINAL_LIVE entries (e.g. `vision_mrope.embed_inject` is registry #12, display "8/16 Test #11"). Same quirk as R01A finding #5; `tests.json` uses run order, `ctest-list.txt` uses registry positions.
6. **Header self-containment fixed pre-qualification.** `qa01_mrope_oracle.h` initially used `std::memcpy` without `<cstring>` (it compiled only via transitive inclusion through `qa01_guards.h`). Fixed by adding the include and amending the commit (`5cb3864` → `fc4dd7e`) before the evidence run; the compile-check passed on both trees.

## Decisions and deviations

1. **`loop` recorded as PASS for this run with the transient fully disclosed** — never hidden, never claimed fixed (R01D scope).
2. **No synthetic PyTorch-parity golden was fabricated.** The R01B fixture is an INDEPENDENT documented-config reference, not a kernel-derived golden (which would be circular) and not a real encoder file (R08: the runner supplies only a generated/versioned synthetic fixture; the final path is separate from `QWENGINE_VISION_GOLDEN`).
3. **`t00_repro` not re-run** (carried forward); excluded via the explicit, recorded filter; PASS-BY-REFERENCE.
4. **Archive export pins `git -c core.autocrlf=false`** (carried forward) for pure-LF blob bytes; the sha256 is re-verified fail-closed in build step 0.
5. **Toolchain reused** (T00-R01 private CUDA 13.4 toolkit + venv), re-verified fail-closed (carried forward deviation).
6. **Runner exit 0 is reported as-is.** Every eligible PRE_LIVE test passed; no BLOCKED/FAIL remains in the filtered run.
7. **Commit history:** single clean unpushed commit `fc4dd7e` (amended once for the `<cstring>` fix while unpushed/unreviewed). Not pushed (no directive to push).

## Evidence index

- `windows-host/fc4dd7e/20261210T011258Z/` — manifest.json, qa01-mrope-reference-selftest.log, qa01-inventory-selftest.log, qa01-mrope-fixture-generation.log, qa01_mrope_oracle_v1.bin.provenance.json
- `linux-x86_64-wsl2/fc4dd7e/20261210T011258Z/` — manifest.json, tests.json, build-console.log, run-console.log, metadata.log, config-dev.txt, compile-check.log, build-run.log, hashes-dev-tests.txt, ctest-list.txt, qa01-pre-live-run.log, guard-selftest-standalone.log, vision-mrope-focus.log, gpu-before.log, gpu-after.log, qa01r01b-build.sh, qa01r01b-run.sh (reproduction scripts)
- Referenced, not duplicated: `evidence/QA01-R01A/` (R01A baseline), `evidence/T00-R01/` (t00_repro PASS-BY-REFERENCE), `tests/qa01_test_inventory.json` (required-test inventory), `docs/reviews/QA01-next-handoff.md` (B-01..B-06 spec).

## Still deferred

- **R01C (R05/R06/R07 + A-03/A-04/A-05 tooling):** anchored `^PRE_LIVE$`, exact phase labels, command/subcase validation, approved exclusion manifest, executed-vs-required reconciliation, `--no-tests=error`, mandatory source/reference/artifact binding, loop `rc="any"` guard-selftest fix + `SKIP_RETURN_CODE`.
- **R01D (D-01..D-04):** loop shared-memory reduction WAR / restrict alias correctness + deterministic synthetic regression (independently eligible P0).
- **Consolidated QA01 model-free regression** after all turns (R01A + R01B + R01C + R01D) with strict inventory + artifact/reference binding.
- **QA01-V02 / T00-V02:** FINAL-LIVE qualification with real fixtures on SM89, post-QA04.
- **FINAL_LIVE subcases:** `text_and_spec.frontend`, `loop.loop_weights_real`, `vision_mrope.vision_weights` (boundary proven in negative/mock mode; real loads after freeze).