# T00-R01 (R00-03) — Stock-build reproducibility and artifact identity note

- **Task:** T00-R01 · **Run:** 20261209T210246Z
- **Subject:** reproducible stock-build reconstruction of qwengine-4090 @
  `e9089fd` on linux-x86_64-wsl2, and what "artifact identity" can honestly
  mean for this toolchain.

## What the reconstruction established

`reconstruct-stock-build.sh` (launcher: `reconstruction-launch.sh`, full log:
`build-run.log`) rebuilt the pure stock tree (`git archive e9089fd`, archive
SHA256 `3a5a6d4f...37d2da`, restored at `~/qwengine-t00` after verifying the
previous tree differed from stock only by the committed 381d16a test files)
end to end:

- **Release stage:** 236/236 targets; resolved config captured
  (`config-release.txt`); fail-closed SHA256 of all five executables
  (`hashes-release.txt`): `qwengine`, `qwengine-serve`, `qwengine-bench`,
  `qwengine-profile`, `qwengine-ablate`.
- **Dev stage:** reconfigured the same `build/` with `QWENGINE_BUILD_TESTS=ON`
  (resolved config `config-dev.txt`); 37/37 targets; fail-closed SHA256 of all
  seven test executables (`hashes-dev-tests.txt`); app re-hash
  (`hashes-dev-apps.txt`) confirmed the app binaries are identical between
  stages (dev only adds test targets).
- **Safe entry diagnostics** (`entry-diagnostics.log`): only the audited-safe
  `--help` invocations (see `entry-point-audit.md`); `qwengine-profile` never
  invoked.
- **ctest enumeration only** (`ctest-list.txt`): 7 stock tests listed, none
  executed. QA04 freeze respected; T00-V02 stays DEFERRED-LIVE.

Fail-closed behavior was exercised for real: the first reconstruction attempt
aborted with `FATAL: nvcc not V13.4.92` because the script's own version
assertion read the wrong `nvcc --version` line (`tail -1` catches the Build
line). The script was corrected and re-run. No `2>/dev/null || true` masking
remains anywhere in the required-artifact path — the T00-V00 capture's
`sha256sum ... || true` pattern is gone.

## Bit-reproducibility finding (root-caused)

The reconstruction hashes differ from the original T00-V00 evidence hashes for
every binary that transitively contains CUDA objects, while the pure-C++
`test_text_and_spec` matches **bit-for-bit** across all builds
(`a6ce0981...c22963b`: original evidence → reconstruction → post-investigation).

Controlled experiment (same tree, same toolchain, consecutive compilations):

| Input | Result |
| --- | --- |
| `moe_decode.cu.o` compiled twice | **CU_DIFF** — objects differ |
| `dtype.cpp.o` compiled twice | **CPP_SAME** — objects bit-identical |

Forensics on the two CUDA objects: identical section layout (`SECTIONS_SAME`);
the only differing strings are the nvcc cudafe intermediate file names
`tmpxft_00002c6c_00000000-6_moe_decode.cudafe1.cpp` vs
`tmpxft_000032c3_00000000-6_moe_decode.cudafe1.cpp` — a run-specific
(pid-bearing) temporary name embedded by the CUDA 13.4 toolchain.

Link-step determinism was confirmed in the same session: a final full relink
(during which `moe_decode.cu.o` was compiled once more, and
`libqwengine_core.a`/`libqwengine_kernels_moe.a` were re-archived) produced
**byte-identical** executables for every test that does **not** contain
`moe_decode.cu.o` (`test_ple_and_kernels`, `test_dflash2`, `test_loop`,
`test_vision_mrope`; `test_text_and_spec` was not relinked at all), while
every binary that does contain it — the five apps plus `test_nvfp4_moe` and
`test_hybrid_moe` — changed. The sole non-deterministic input is the nvcc
cudafe temporary name; the link step itself is deterministic given identical
objects.

## Conclusions

1. **The reconstruction procedure is reproducible**: pinned source revision +
   pinned toolchain + recorded flags → complete release+dev build with all
   required artifacts present and hashed fail-closed. It ran successfully
   end-to-end from a pristine stock export.
2. **The stock CUDA build is NOT bit-identical across runs** with CUDA 13.4
   (nvcc embeds a run-specific cudafe temp name). Source/config reproducibility
   holds; byte reproducibility of CUDA-linked artifacts does not, and cannot be
   claimed for this toolchain without additional build-system measures (out of
   T00 scope).
3. **Artifact identity is therefore per-build.** The hashes captured at
   reconstruction-run time (`hashes-release.txt`, `hashes-dev-tests.txt`,
   `hashes-dev-apps.txt`) are the canonical identity of the reconstruction
   run's binaries; the original T00-V00 hashes remain the identity of that
   run. QA04 freeze signoff must record the hashes of the exact binaries it
   freezes, not expect them to match any earlier run.
4. **Working-tree state caveat:** the determinism investigation restored
   pre-test objects and relinked the tree afterwards, so the current on-disk
   binaries differ from the capture-time record for CUDA-linked artifacts.
   `hashes-post-investigation.txt` records that state (captured
   2026-12-09T21:13:16Z, with a post-relink `qwengine-serve --help` health
   check, exit 0). The capture-time files remain the official record of the
   reconstruction run.

## Comparison with the original T00-V00 evidence

| Artifact | T00-V00 (e9089fd run) | T00-R01 reconstruction | Match |
| --- | --- | --- | --- |
| `test_text_and_spec` (pure C++) | `a6ce0981...` | `a6ce0981...` | **bit-identical** |
| `qwengine-serve` | `cc01d261...` | `e605433a...` | differs (CUDA objects) |
| `qwengine-bench` | `cb9c079e...` | `bd9de5e0...` | differs (CUDA objects) |
| `test_nvfp4_moe`, `test_ple_and_kernels`, `test_dflash2`, `test_loop`, `test_hybrid_moe`, `test_vision_mrope` | recorded in T00-V00 build.log | recorded in `hashes-dev-tests.txt` | differ (CUDA objects) per finding 2 |
| `qwengine`, `qwengine-profile`, `qwengine-ablate` | not hashed in T00-V00 (capture gap, fixed here) | `hashes-release.txt` | — |

Note: T00-V00 hashed only serve/bench/tests; the R00-03 remediation records
all five CLI/server/bench/profile/ablation executables plus all seven test
executables, per release/dev stage.