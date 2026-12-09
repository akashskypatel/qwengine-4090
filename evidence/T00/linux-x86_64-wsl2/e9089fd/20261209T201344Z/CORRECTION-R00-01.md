# CORRECTION — R00-01: profiler exit-status interpretation

- **Added by:** T00-R01 (independent review remediation), run 20261209T210246Z
- **Scope:** interpretation correction only. The original observations in this
  directory (`metadata.log`, `summary.md`, `tests.json`) are **preserved
  unmodified**; nothing here rewrites what was observed or recorded.

## Original observations (as recorded, preserved)

- `metadata.log` L83-87:

  ```
  === profile help ===
  error: unknown arg: --help
  === qwengine-profile (no args) ===
  error: config: cannot open /mnt/data/qwen4/nvfp4/config.json
  profile-noargs-exit=0
  ```

- `summary.md` L43: "no-args run prints `error: config: cannot open
  /mnt/data/qwen4/nvfp4/config.json` (hardcoded default path) and exits 0
  despite the error."
- `tests.json` (bench/profile step): "... with exit 0. Both recorded as stock
  behavior observations, not fixed in T00."

## Corrected interpretation

1. **Source inspection of the stock profiler contradicts an exit status of 0
   on the error path.** In `apps/profile/qwengine_profile.cpp` (stock
   `e9089fd`), `main` wraps everything in try/catch: the success path returns
   0 (L476); every exception — including the config-open failure that printed
   `error: config: cannot open ...` — is caught and returns 1 (L477-480). A
   run that printed that error **cannot** have exited 0.
2. **`profile-noargs-exit=0` is therefore not a measurement of the
   profiler's exit status.** The capture command was ad-hoc and was not
   recorded in `build-script.sh`, so it cannot be recovered. This run's own
   `summary.md` L44 documents that exit codes were masked by `tee` without
   `pipefail` during this very run ("First-attempt exit code was masked by
   `tee` (no `pipefail`)"), and the recorded value is consistent with a
   pipeline-wrapper status rather than the binary's.
3. **Mechanism demonstration** (harmless commands; the profiler was not
   invoked; captured 2026-12-09 on the T00-R01 WSL host):

   ```
   --- without pipefail (the original T00 capture condition) ---
   recorded_rc=0          # `false | tee /dev/null` — tee's status masks false's 1
   --- with pipefail ---
   recorded_rc=1
   --- direct invocation (true exit status of a failing command) ---
   recorded_rc=1
   ```

4. **What is corrected vs. what stands.** Corrected: the interpretation that
   the profiler "exits 0 despite the error" — the binary's actual error-path
   exit status is 1 per source, and the original evidence contains no valid
   measurement of it. Standing (unchanged, and re-verified against source in
   the T00-R01 entry-point audit): `qwengine-profile` has no `--help`
   support; its no-args path uses the hardcoded developer default
   `/mnt/data/qwen4/nvfp4` and would construct a real `ModelRuntime` on a host
   where that path exists; the config-open error message itself.
5. **Disposition.** The no-args invocation is removed from the pre-live
   verification procedure (see
   `evidence/T00-R01/linux-x86_64-wsl2/20261209T210246Z/entry-point-audit.md`)
   and was not repeated. The missing help support, the hardcoded default path,
   safe argument handling, developer-path removal and verified nonzero error
   propagation are recorded as **QA02 implementation requirements**. The
   downstream production fixes are explicitly out of scope for T00-R01.