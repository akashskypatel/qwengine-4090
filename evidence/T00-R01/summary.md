# T00-R01 — Independent Review Remediation summary

- **Task:** T00-R01 (remediation of T00 independent review, disposition
  "Changes requested")
- **Run:** 20261209T210246Z
- **Base:** T00 evidence commit `cad08f6` on `traycer/qwengine-4090-dapper-sparrow`
- **Result: all four review findings resolved; returned for independent review**
- **Freeze:** no model fetched/loaded/opened, no inference, no unrestricted
  CTest anywhere in this remediation. T00-V02 remains **DEFERRED-LIVE**.
  Downstream production fixes (T01/T02/T09/QA02) were explicitly **not**
  implemented — only recorded as requirements.

## R00-01 — Safe verification procedure

- **Entry-point audit** (done before any diagnostic was run):
  `linux-x86_64-wsl2/20261209T210246Z/entry-point-audit.md` statically
  classifies every executable's invocations (SAFE vs UNSAFE with respect to
  Engine/ModelRuntime construction). Key finding: the original procedure's
  **no-args `qwengine-profile` invocation was the only path that could
  construct a real ModelRuntime** (hardcoded developer default
  `/mnt/data/qwen4/nvfp4`, `apps/profile/qwengine_profile.cpp` L370/L413). It
  is removed from the procedure and was not repeated.
- **Corrected procedure** (same file, "Corrected pre-live verification
  procedure"): inspect entry points first → run only audited-safe usage-level
  diagnostics (`qwengine`, `qwengine-serve`, `qwengine-bench` `--help`; all
  exit 0 in `entry-diagnostics.log`) → capture true exit statuses (no
  pipeline-masked `$?`) → fail-closed metadata/hashing. The rule is also
  recorded permanently in `docs/roadmap/validation.md`.
- **Exit-status evidence correction:**
  `evidence/T00/linux-x86_64-wsl2/e9089fd/20261209T201344Z/CORRECTION-R00-01.md`.
  Original logs preserved unmodified. Per source, the profiler's error path
  returns 1 (`qwengine_profile.cpp` L477-480); the recorded
  `profile-noargs-exit=0` was a capture artifact (ad-hoc capture not recorded
  in `build-script.sh`; consistent with the `tee`-masking this run already
  documented; mechanism demonstrated with harmless commands).
- **QA02 requirements recorded** (not implemented here): missing profiler
  `--help` support, hardcoded model path, safe argument handling, developer
  path removal, nonzero error propagation —
  `docs/roadmap/epics/01-foundation.md` QA02 section.

## R00-02 — Complete reference manifest

- `reference-manifest.json` (this directory) identifies: target checkpoint
  (`satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated` @
  `e0eb70d36f6607602cb8c8c709c8edb9ef282dc3`, v3, 10 files / 46,100,226,261 B);
  **MTP relationship** (a file *inside* the target repo —
  `model-fp8-mtp-ple.safetensors`, 21,286,170,818 B, sha256 pinned; loaded via
  the same `SafetensorsModel` from the target dir, `src/model/weights.cpp`
  L232); **DFlash2 checkpoint = null/unresolved** (no pin anywhere; engine
  requires explicit `--dflash-dir` or `<model_dir>/dflash2`,
  `src/engine/engine.cpp` L287-294); **loop adapter** intended
  `sliderforthewin/Looped-Qwen4-35B-A3B` (README L83/L174) with
  **revision = null/unresolved**; requested configuration (manifest serving
  section); reference benchmark seeds (greedy default = no seed; `--sample`
  seed = `request_index`, `apps/bench/qwengine_bench.cpp` L32-42; no pinned
  seed constant — null with reason); runtime manifest SHA256
  `8bb1e76e942f8ad7bcf37a1a90997b03bde93a22df2777e01f325a987a2f0471`
  (verified identical on both hosts); hardware capability information
  (RTX 4090 compute_cap 8.9 / 24,564 MiB / driver 617.42; RTX 3080 8.6;
  CPU; OSes; toolkit). Every unavailable item has an explicit null and reason.
  No weights were fetched or loaded.

## R00-03 — Build artifact identity

- **Reconstruction executed** from a pristine `git archive e9089fd` export
  (archive SHA256 `3a5a6d4f...37d2da`; tree purity verified):
  `linux-x86_64-wsl2/20261209T210246Z/reconstruct-stock-build.sh`, full log
  `build-run.log`. Release (236/236) and dev (37/37) stages built;
  **separate resolved configs** captured per stage (`config-release.txt`,
  `config-dev.txt`); **fail-closed SHA256 for all applicable executables** —
  5 CLI/server/bench/profile/ablation + 7 test executables per stage
  (`hashes-release.txt`, `hashes-dev-tests.txt`, `hashes-dev-apps.txt`);
  dev-stage app re-hash proved stage identity continuity. No
  `2>/dev/null || true` masking remains; the fail-closed path was exercised
  for real (first attempt aborted on a version-assertion bug in the script
  itself, then corrected).
- **Reproducibility finding (root-caused):** the stock CUDA build is
  source/config-reproducible but **not bit-identical across runs** — nvcc
  13.4 cudafe embeds a run-specific temp name (`tmpxft_<pid>_...`) into
  objects. Pure-C++ artifacts are bit-identical (`test_text_and_spec` matches
  the original T00-V00 evidence; link step proven deterministic). Details:
  `BUILD-REPRODUCIBILITY-NOTE.md`. Artifact identity is per-build; QA04
  freeze must record hashes of the exact binaries it freezes.

## R00-04 — Hardened manifest checks

- `tests/t00_manifest_check.py` hardened: Python-bool exclusion for every
  integer field (bool is an int subclass — `true` could previously pass as a
  size/port); safe `model.directory` (no `.`/`..`); safe `model.files`
  relative paths (no traversal/absolute/backslash/empty segments); root and
  section type validation; optional `--expect-repo-id`/`--expect-revision`
  with "unexpected reference identity" diagnostics. Invalid manifests exit
  nonzero with explicit per-field diagnostics.
- `tests/t00_manifest_check_selftest.py` added: **30 independent black-box
  cases** (3 positive incl. the real pinned manifest and expected-identity
  match; 27 negative covering every category in the review finding). All 30
  behaved as expected (`windows-host/.../t00-manifest-selftest.log`).
  Direct positive/negative identity demonstrations also captured. Registered
  in CTest behind a `Python3` guard (`tests/CMakeLists.txt`).
- **F01/F02 reproducers continue to pass**: `t00_repro` recompiled and re-run
  (exit 0, exact audit-trace match, `t00-repro-windows.log`).

## Backlog additions (recorded, not implemented)

- **T09** (`docs/roadmap/epics/04-deployment.md`): missing private-toolkit
  `libcublas.so -> libcublas.so.13` link in `scripts/install.sh` + toolkit
  completeness check.
- **QA02** (`docs/roadmap/epics/01-foundation.md`): safe profiler argument
  handling, developer-specific default path removal, nonzero error
  propagation (+ missing `--help` support per R00-01).
- **T02** (`docs/roadmap/epics/02-correctness.md`): expert-layer layout
  comment discrepancy (`expert_offload.h` L42: 452,988,928 B vs computed
  452,987,904 B, delta 1,024 B).

## Acceptance criteria status

| Criterion | Status |
| --- | --- |
| All four review findings resolved | done (R00-01..R00-04 above) |
| Existing F01/F02 host reproducers continue to pass | PASS (Windows host re-run, exit 0) |
| New manifest validation tests pass | PASS (30/30 selftest cases) |
| Reproducible stock build and artifact identity established | done (reconstruction run; per-build identity + root-caused reproducibility finding) |
| No actual model loaded | respected (no fetch/load/open anywhere) |
| No actual model inference performed | respected |
| T00-V02 remains DEFERRED-LIVE | respected (backlog row updated) |
| Changes committed with durable verification evidence | this package + repo commit |

## Files

- `reference-manifest.json` — R00-02 complete reference identity
- `linux-x86_64-wsl2/20261209T210246Z/` — R00-01 audit, R00-03 reconstruction
  (script, log, configs, hashes, entry diagnostics, metadata, ctest listing,
  reproducibility note, post-investigation hashes), manifest.json, tests.json
- `windows-host/20261209T210246Z/` — R00-04 selftest + checker logs, F01/F02
  re-run log, identity demonstrations, manifest.json, tests.json
- `evidence/T00/linux-x86_64-wsl2/e9089fd/20261209T201344Z/CORRECTION-R00-01.md`
  — R00-01 exit-status interpretation correction (originals preserved)