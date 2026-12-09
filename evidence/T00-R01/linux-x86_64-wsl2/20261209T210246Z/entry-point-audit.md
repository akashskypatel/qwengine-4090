# T00-R01 (R00-01) — Entry-point audit and corrected safe verification procedure

- **Task:** T00-R01 (independent review remediation)
- **Run:** 20261209T210246Z
- **Subject:** stock qwengine-4090 @ `e9089fdb556e0f5d9fb63fd864860b2ae87d33eb`
- **Method:** static source inspection of every executable entry point BEFORE any
  diagnostic was run, classifying each invocation as SAFE (fails or prints usage
  before any Engine/ModelRuntime construction) or UNSAFE (can construct a real
  ModelRuntime and therefore load an actual checkpoint).

Review rule applied: **do not invoke any path that constructs a real
ModelRuntime.** No model was fetched, loaded, or opened by this audit or by the
reconstruction run. QA04 freeze respected; T00-V02 stays DEFERRED-LIVE.

## Executable classification (stock e9089fd)

| Executable | Entry point | `--help` behavior | No-args behavior | Engine/ModelRuntime construction | Classification |
| --- | --- | --- | --- | --- | --- |
| `qwengine` (CLI) | `apps/cli/main.cpp` `main` | prints usage, exit 0 (`apps/cli/options.cpp` L65-68 sets `help_requested`; `apps/cli/main.cpp` L187-190 returns before any engine) | `parse_options` throws "pass exactly one of --prompt or --messages" (`apps/cli/options.cpp` L117-118), exit 1 | `qwengine::Engine` at `apps/cli/main.cpp` L209, only after full argument validation | `--help` SAFE; no-args fails validation before engine (not needed) |
| `qwengine-serve` | `apps/serve/main.cpp` `main` | prints usage, exit 0 (L39-42) | proceeds to `HttpServer` + `GenerationService` (L46-53) → model load | `GenerationService` constructor | `--help` SAFE; no-args **UNSAFE** (not invoked) |
| `qwengine-bench` | `apps/bench/qwengine_bench.cpp` `main` | prints usage, exit 0 (L121-124) | `expand_tests` then `qwengine::Engine` with empty `model_dir` (L126-128) → load error | `qwengine::Engine` at L128 | `--help` SAFE; no-args not invoked |
| `qwengine-profile` | `apps/profile/qwengine_profile.cpp` `main` | **unsupported**: throws "unknown arg: --help" in the argv loop (L410) before the runtime; exit 1 via catch (L477-480) | parses cleanly (no args to parse), then constructs `ModelRuntime` (L413) from the **hardcoded developer default** `model_dir = "/mnt/data/qwen4/nvfp4"` (L370) — on any host where that path exists this loads a real checkpoint | `ModelRuntime rt(opt)` at L413 | `--help` fails closed but unsupported (QA02 requirement); no-args **UNSAFE — removed from the verification procedure; never invoked in T00-R01** |
| `qwengine-ablate` | `apps/ablate/qwengine_ablate.cpp` `main` | unsupported (unknown-option throw, L167) | throws "--model-dir is required" (`parse_args` L170), exit before runtime | `AblationWorker` ctor builds `ModelRuntime rt_` (L187-194), only after validation | no-args fails validation (not invoked; no T00 diagnostic needs it) |

## Findings

1. **The only original-procedure invocation that could construct a real
   ModelRuntime was `qwengine-profile` with no arguments.** Its no-args path
   skips argument validation entirely (there is nothing to validate) and goes
   straight to `ModelRuntime rt(opt)` with the hardcoded default
   `/mnt/data/qwen4/nvfp4`. On the T00-V00 build host that path did not exist,
   so the observed failure was `config: cannot open .../config.json`; on any
   host where a developer default path exists, the same invocation would load
   a real checkpoint. **This invocation is removed from the pre-live
   verification procedure** (see below). It was not repeated during
   T00-R01.
2. **`qwengine-profile` has no `--help` support and no required-`--model-dir`
   contract on stock.** Recorded as QA02 implementation requirements (see
   `docs/roadmap/epics/01-foundation.md` QA02 section and `backlog.md`).
3. **Safe diagnostic set for the stock reference** (what the corrected
   procedure runs): `qwengine --help`, `qwengine-serve --help`,
   `qwengine-bench --help`. Each provably prints usage and exits 0 before any
   Engine/ModelRuntime construction — verified by execution in the
   reconstruction run (`entry-diagnostics.log`, all three exit 0 with usage
   lines) and by the static audit above.

## Corrected pre-live verification procedure (R00-01)

1. **Inspect entry points first.** Statically audit each executable's `main`
   and argument parser; classify invocations SAFE/UNSAFE with respect to
   Engine/ModelRuntime construction (table above). Never run a diagnostic
   whose classification is not established.
2. **Run only usage-level diagnostics** for the audited-safe set
   (`qwengine`, `qwengine-serve`, `qwengine-bench` `--help`). Never invoke a
   no-args or default-argument path of any binary whose no-args path reaches
   runtime construction — specifically **never `qwengine-profile` with no
   arguments** (hardcoded developer model dir). Stock `qwengine-profile
   --help` is also not run: it is unsupported (throws), and re-observing the
   known throw adds no evidence.
3. **Capture true exit statuses.** No pipeline-masked `$?`: use
   `set -o pipefail` with explicit `RC` capture, or redirect to a file and
   test `$?` directly (the reconstruction script does the latter; see
   `../../CORRECTION-R00-01.md` for why the original `profile-noargs-exit=0`
   was a capture artifact).
4. **Record environment metadata and artifact hashes fail-closed** (see
   `reconstruct-stock-build.sh`): required-file checks abort on miss; no
   `2>/dev/null || true` around required artifact hashing.
5. **No model fetch, no model load, no inference, no unrestricted CTest**
   (QA04 freeze; test enumeration `ctest -N` only).