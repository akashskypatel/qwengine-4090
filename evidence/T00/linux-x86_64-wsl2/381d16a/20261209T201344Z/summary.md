# T00 — Linux re-run of the F01/F02 reproducers (commit 381d16a)

- **Task:** T00; run supports T00-V00 (executed synthetic outcome) and T00-V01 (Linux re-run)
- **Run:** 20261209T201344Z
- **Source:** stock `e9089fd` + commit `381d16a` test files only (no production source modified)
- **Platform:** AlmaLinux 8.10 on WSL2, GCC 14.2.1 (gcc-toolset-14), same WSL instance as the stock build run
- **Result: PASS**

## What ran

1. Synced `tests/test_t00_repro.cpp`, `tests/t00_manifest_check.py`, `tests/CMakeLists.txt` from the Windows worktree into `~/qwengine-t00/tests/` (`repro-script.sh`).
2. Dev preset reconfigure + incremental build: `t00_repro` compiled and linked (26/26 targets).
3. `ctest --test-dir build -N` → **8 tests** (7 stock + `t00_repro`).
4. `ctest --test-dir build -R t00_repro --output-on-failure` → **Passed, exit 0**.

Explicit test selection only (`-R t00_repro`); no unrestricted CTest before QA04.

## Why this matters

- The reproducers are host-only C++20 (no CUDA, no model, no library links) and assert the **original** stock behavior from the audit: F01 stale-tag trace with `requested=28 / actual=27`, and F02 `bytes_for_slots(64)=113,246,976 B` whose inverse admits only 63 slots. They demonstrate the defects; they do not test a fix (T01/T02 will replace them with acceptance tests).
- Passing on both Windows (MSYS2 g++ 16.1.0) and Linux (GCC 14.2.1) shows the defect arithmetic is platform-independent, as expected for pure host bookkeeping.

## Files

- `repro-script.sh` — sync + rebuild + run procedure
- `t00-repro-build.log` — reconfigure/build log
- `t00-ctest-list-after.log` — 8-test listing
- `t00-repro-linux.log` — ctest run (Passed)
- `manifest.json`, `tests.json` — structured records