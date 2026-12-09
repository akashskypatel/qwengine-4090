# QA01 Evidence Summary — Make host/GPU/fixture test outcomes explicit

- **Task:** QA01 (+ T00 independent-review disposition follow-ups R01-01..R01-06)
- **Implementation commit:** `9ac0fd96f848a689105efb9177aa76628541c44c` (branch `traycer/qwengine-4090-dapper-sparrow`, parent `252c6f7` = T00-R01)
- **Run ID:** `20261209T214517Z`
- **Platforms:** `windows-host` (host-only Python tooling) and `linux-x86_64-wsl2` (dev build + CUDA qualification on RTX 4090)
- **Phase:** PRE-LIVE. QA04 freeze respected: no model fetched, opened, or loaded; no inference started.

## Verdicts

| Test | Verdict | Basis |
|---|---|---|
| QA01-V00 (isolation) | **PASS** | Allowlist + negative guards prove no checkpoint/weights load; every mandatory model-free subcase executed and listed; FINAL_LIVE subcases explicitly DEFERRED-LIVE; no blanket ctest (see below) |
| QA01-V01 (fixtures) | **PASS** | Missing fixture → visible SKIP/BLOCKED; malformed fixture → nonzero; valid synthetic fixture assertions execute; seven original suites remain registered; real model-backed fixture assertions are FINAL-LIVE per spec |
| QA01-V02 (live qualification) | **DEFERRED-LIVE** | Post-QA04, SM89, real fixtures (unchanged) |
| T00-V02 | **DEFERRED-LIVE** | Unchanged by T00-R01/QA01 |

## T00 review disposition — follow-up coverage

The T00 independent review returned APPROVED WITH FOLLOW-UPS. Each follow-up and where it is satisfied:

### R01-01 — Pinned source identity before stock reconstruction
`tests/qa01_reference_check.py` (git mode) verifies `HEAD == pinned commit` and (with `--require-clean`) that no **tracked** file is modified, BEFORE any candidate build. Negative proof: the reference selftest's modified-tracked-tree case fails closed (14/14, `windows-host/qa01-reference-selftest.log`, `linux-x86_64-wsl2` test #16). Real positive run on the QA01 tree: `windows-host/qa01-reference-check-real.log` (all six checks ok) executed before the archive was transferred to WSL2. On WSL2 the extracted tree is a pure archive export (not a git tree by design); the archive sha256 is re-verified fail-closed in build step 0 before configuring (`build-console.log`, `metadata.log`).

### R01-02 — Reference-manifest identity + checksum validation
`qa01_reference_check.py` (manifest mode) verifies the T00-R01 `reference-manifest.json` checksum of `runtime-manifest.json` and the checkpoint `repo_id`/`revision`. Unexpected checkpoint identity cannot pass: negative selftest cases (wrong checksum, unexpected repo_id, unexpected revision, swapped/missing runtime-manifest) all fail closed. Real run verified checksum `8bb1e76e942f8ad7bcf37a1a90997b03bde93a22df2777e01f325a987a2f0471` and `satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated @ e0eb70d3...` (`qa01-reference-check-real.log`).

### R01-03 — Windows path hazards: RECORDED ONLY (no implementation)
Recorded under W01 (`docs/roadmap/epics/08-windows.md`) and cross-referenced from T09 (`docs/roadmap/epics/04-deployment.md`): Windows-safe paths, reserved device names, trailing-dot normalization, case-insensitive collisions. No production code was touched for these in QA01; downstream QA02/T09/T02 findings are preserved.

### R01-04 — Required tests can never silently disappear
- `tests/qa01_test_inventory.json` is the required-test inventory (17 tests with phase labels).
- `tests/qa01_inventory_check.py` compares the live CTest registry against the inventory (labels parsed from the ctest json-v1 `properties` schema — see deviations). Run as runner step 4 (gate) and as CTest test #14. Result: PASS, 17 tests (14 PRE_LIVE, 3 FINAL_LIVE).
- Missing Python infrastructure → explicit BLOCKED: `tests/CMakeLists.txt` registers a BLOCKED-stub CTest test when `find_package(Python3)` fails (`qa01_blocked_test.cmake`), and `qa01_pre_live.sh` exits 2 (BLOCKED) when python3 is absent — never a silent pass with tests absent.
- Negative proof: 11-case inventory selftest (missing required test, unclassified registry test, missing/wrong label, malformed JSON, empty inventory → all fail closed).
- Live fail-closed demonstration: `linux-x86_64-wsl2/qa01-pre-live-run-attempt2-inventory-gate.log` — the gate refused to proceed on a registry/inventory mismatch and no test ran (root cause and fix documented under Deviations #6).

### R01-05 — Validation command repaired; filtered runs only
- `docs/roadmap/validation.md` malformed PRE_LIVE CTest command repaired (command fixed; orphaned duplicate block removed; QA01 mechanism paragraph added).
- `qa01_pre_live.sh` enforces the order: infrastructure → env hygiene (every `QWENGINE_*` model/artifact var unset) → reference identity (when arguments given) → inventory check → **only** the filtered command `ctest --test-dir <build> -L '^PRE_LIVE' --output-on-failure` (plus the recorded `-E '^t00_repro$'` exclusion). Never unrestricted CTest before QA04. Labels and isolation were verified before the filtered run (inventory gate + guard selftest).

### R01-06 — Model-free negative artifact verification
`tests/qa01_artifact_check.py` verifies build-artifact hashes (hashes-file and JSON-manifest modes) fail-closed. 10-case selftest: missing artifact, hash mismatch, unhashable (directory), empty required list, malformed line, missing root → explicit per-artifact diagnostics, nonzero; post-capture tampering detected. **No compiler-version or unrelated tool failure is used as evidence** (selftest asserts the failure reason names the artifact, not the environment). The WSL build additionally hashes all 8 test executables fail-closed (`hashes-dev-tests.txt`).

## QA01 implementation overview (commit `9ac0fd9`)

- **Classification:** CMake `PRE_LIVE` / `FINAL_LIVE` labels; mixed suites expose independently selectable model-free subcases via `--subcase` dispatch (`tests/qa01_guards.h` shared gate + dispatch): `loop` (workspace_entry/mixer_cd/state_multi_pass PRE_LIVE; loop_weights_real FINAL_LIVE), `vision_mrope` (embed_inject + fixture-gated mrope_parity PRE_LIVE; vision_weights FINAL_LIVE), `text_and_spec` (PRE_LIVE contracts; frontend FINAL_LIVE). The original seven suites remain registered (ctest registry: 8 suite tests + 3 FINAL_LIVE subcase tests + 6 Python tests = 17).
- **Fail-closed no-real-model guard:** real artifact loads require `QWENGINE_ALLOW_FINAL_LIVE=1` AND an explicit env path (`QWENGINE_MODEL_DIR` / `QWENGINE_LOOP_ADAPTER_DIR` / `QWENGINE_TOKENIZER_DIR` / `QWENGINE_VISION_GOLDEN`). Path without the allow flag → refused nonzero before any file opens; no path → visible `SKIP(DEFERRED-LIVE)`. All guard/fixture failure paths are host-only (no CUDA context): `test_loop_weights_real` owns its stream, created only after the sidecar check. Developer absolute paths removed from qualification sources.
- **Runner:** `tests/qa01_pre_live.sh` operationalizes the validation.md boundary (see R01-05).
- **Docs:** backlog T00 → BUILD VERIFIED with disposition; validation.md repaired; R01-03 recorded under W01/T09.

## Acceptance criteria

- **Build readiness** ("implementation/code review complete, selected artifacts built and every applicable PRE-LIVE test passes; do not require actual-model evidence before freeze"): 256/256 targets built on WSL2 from the identity-verified archive; 13/13 eligible PRE_LIVE tests passed (the 14th PRE_LIVE test, `t00_repro`, is PASS-BY-REFERENCE per the review disposition — see Deviations #3); no actual-model evidence required or produced.
- **Final acceptance** ("Host tests can run without a CUDA device; fixture-backed qualification reports actual executed assertions, never a green skipped test"): pure-host targets (`text_and_spec`, `t00_repro`), all six Python tests, and the full 10-case guard selftest run without any CUDA context; every executed test reports its actual assertions (verbose log), and the only non-executed items carry visible, recorded statuses (`SKIP(fixture)`, `SKIP(DEFERRED-LIVE)`, DEFERRED-LIVE) — never a green "pass" for an unexecuted test.

## Test results summary

- **Windows host** (`windows-host/9ac0fd9/20261209T214517Z/`): real reference verification PASS (6/6 checks); inventory selftest 11/11; reference selftest 14/14; artifact selftest 10/10; t00 manifest regression 30/30.
- **WSL2** (`linux-x86_64-wsl2/9ac0fd9/20261209T214517Z/`): build PASS (256/256, hashes fail-closed); inventory gate PASS (17 tests); **13/13 PRE_LIVE tests passed in 9.98 s** on the RTX 4090 (CUDA_VISIBLE_DEVICES=0, 2072 MiB free before and after — sequential, no growth; the RTX 3080 cannot execute sm_89 and was never used). A physical GPU was never a reason to defer: every eligible model-free test, including all synthetic CUDA kernel suites (nvfp4_moe, ple_and_kernels, dflash2, loop, hybrid_moe, vision_mrope), executed with recorded assertion output.
- **Verbose re-run** of the identical audited allowlist (`qa01-pre-live-verbose.log`): 13/13 again; 4 visible SKIP lines recorded — `SKIP(DEFERRED-LIVE)` for frontend, loop_weights_real, vision_weights; `SKIP(fixture)` for mrope_parity (fixture unavailable on every host checked; no circular self-derived substitute fabricated).
- **t00_repro:** PASS-BY-REFERENCE to `evidence/T00-R01/` run `20261209T210246Z` (not re-run per review disposition).
- **FINAL_LIVE subcases:** not run (DEFERRED-LIVE until after QA04).

## Decisions and deviations

1. **No synthetic PyTorch-parity golden fixture was fabricated.** The fixture is unavailable on every host checked (filesystem, data mounts, git history). Deriving one from the kernel's own internals would be circular (the parity test would then compare the kernel against itself). `mrope_parity` therefore stays fixture-gated: explicit `SKIP(fixture)` when absent, FAIL when malformed (both proven by the guard selftest). When a golden fixture is provided post-freeze, its identity must be pinned in the manifest (unversioned fixtures are a QA01-V01 FAIL condition).
2. **`text_and_spec.frontend` = FINAL_LIVE.** The tokenizer fixture is a model-repo artifact; per QA01-V01, "real model-backed fixture assertions are FINAL-LIVE". Path only via `QWENGINE_TOKENIZER_DIR`, no developer fallback.
3. **`t00_repro` not re-run in QA01.** The T00 review disposition requires not repeating stock CUDA builds / F01-F02 reproductions unless an implementation change demands it; QA01 changed none of their behavior. Excluded via the explicit, recorded filter `-E '^t00_repro$'` (never silent); recorded PASS-BY-REFERENCE to T00-R01 evidence.
4. **Archive export pins `git -c core.autocrlf=false`.** This Windows host has `core.autocrlf=true`, and `git archive` smudges text files to CRLF (verified: a default archive contained CRLF shell scripts, which break bash with `set: pipefail: invalid option name` — the first WSL attempt). The QA01 export therefore produces pure LF blob bytes (the exact committed tree). Recorded as a deviation; affected only the export step, not the committed content (blobs were always LF).
5. **`--require-clean` semantics: tracked-file modifications only** (`git status --porcelain --untracked-files=no`). Untracked files (evidence collected during the run, build artifacts) do not modify the pinned source; the authoritative build input is the sha256-verified archive export, checked separately. Pinned by a dedicated selftest case; modified-tracked-file negatives still fail closed.
6. **Two failed WSL attempts were root-caused and fixed** (both preserved/documented rather than hidden):
   - Attempt 1 (superseded commit `a176a63`): CRLF-smudged archive broke the runner's `set -euo pipefail` → fixed by Deviation #4 (LF export).
   - Attempt 2 (superseded commit `e770d6f`): the inventory checker read a nonexistent top-level `labels` key — ctest json-v1 carries labels under `properties` (`[{"name":"LABELS","value":[...]}]`). The labels were always set correctly in CMake (verified in `CTestTestfile.cmake`); the checker's parsing was wrong, and the gate correctly failed closed on the phantom mismatch (refused to run any test). Fixed to parse the json-v1 `properties` schema; selftest updated to the real schema. The fail-closed log is preserved as `qa01-pre-live-run-attempt2-inventory-gate.log`.
7. **Commit history:** the implementation commit was amended twice during evidence capture (`a176a63` → `e770d6f` → `9ac0fd9`) to fold in Deviation #5 and Deviation #6's fixes. All identity references (archive, logs, manifests) were regenerated from the final commit; no pushed ref ever contained an intermediate commit.
8. **WSL toolchain reuse:** the build reuses the T00-R01 private CUDA toolkit (`~/qwengine-t00/.cuda-toolkit/nvidia/cu13`, CUDA 13.4) and venv, re-verified fail-closed before use — recorded in the WSL manifest as a deviation from a from-scratch host.

## Evidence index

- `windows-host/9ac0fd9/20261209T214517Z/` — manifest.json, tests.json, qa01-reference-check-real.log, qa01-inventory-selftest.log, qa01-reference-selftest.log, qa01-artifact-selftest.log, t00-manifest-selftest-rerun.log
- `linux-x86_64-wsl2/9ac0fd9/20261209T214517Z/` — manifest.json, tests.json, build-console.log, build-run.log, run-console.log, metadata.log, config-dev.txt, ctest-list.txt, hashes-dev-tests.txt, gpu-before.log, gpu-after.log, qa01-pre-live-run.log, qa01-pre-live-verbose.log, qa01-pre-live-run-attempt2-inventory-gate.log, qa01-wsl-build.sh, qa01-wsl-run.sh (reproduction scripts)
- Referenced, not duplicated: `evidence/T00-R01/` (reference manifest + t00_repro PASS), `tests/qa01_test_inventory.json` (required-test inventory).

## Still deferred (unchanged)

- **QA01-V02 / T00-V02:** FINAL-LIVE qualification with real fixtures on SM89, post-QA04.
- **FINAL_LIVE subcases:** `text_and_spec.frontend`, `loop.loop_weights_real`, `vision_mrope.vision_weights` (guards proven in negative mode now; real loads after freeze).
- **R01-03 items:** Windows path-hazard implementations remain W01/T09 scope.
