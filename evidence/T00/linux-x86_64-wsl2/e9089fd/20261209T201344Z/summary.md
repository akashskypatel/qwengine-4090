# T00-V00 — Stock reference build on Linux x86_64 (WSL2)

- **Task:** T00 (Capture reference and preserve defect reproducers)
- **Run:** 20261209T201344Z
- **Source:** pure stock `e9089fdb556e0f5d9fb63fd864860b2ae87d33eb` (tree copied before any T00 test files existed; no production source modified)
- **Platform:** AlmaLinux 8.10 on WSL2, kernel 6.18.58.1-microsoft-standard-WSL2, AMD Ryzen 7 9800X3D (6 vCPU)
- **Result: PASS** (build + listing + metadata; suite execution deferred with recorded reason)

## What ran

| Step | Outcome |
| --- | --- |
| Pinned toolchain (uv venv: cmake 4.4.4, ninja 1.13.2) | installed/verified |
| Private CUDA toolkit wheels (nvcc 13.4.92 + 6 packages, runtime-manifest.json pins) | installed/verified, all file checks present |
| Host-compiler probe (install.sh L490-515 procedure) | GCC 14.2.1 via `/opt/rh/gcc-toolset-14` (system GCC 8.5.0 rejected; probe selects the toolset) |
| Release preset configure + build (sm_89, 6 jobs) | 236/236 targets, `RELEASE_BUILD_DONE` |
| Dev preset configure + build (tests ON) | all 7 test executables built, `DEV_BUILD_DONE` |
| `ctest --test-dir build -N` | 7 tests listed, none executed |
| `qwengine-serve --help` | ok (no model load) |
| `qwengine-bench --help` / `qwengine-profile --help` | bench usage captured; profile rejects `--help` (observation) |
| Environment capture | `metadata.log` (nvidia-smi -q summary, nvcc, OS/CPU/compiler, GPU UUIDs, free VRAM) |

Artifact sha256 (full list in `build.log`):

- `qwengine-serve` `cc01d2613988d8264a740723c91a74cbccb96d1364af58f2d5bccbff49fcbd6d`
- `qwengine-bench` `cb9c079e42b89b4fd6ed2f77146eca985e82b8a3339b7a11795ec838689ca876`

## Deviations from scripts/install.sh (recorded, surgical)

1. No huggingface_hub / model download — QA04 freeze (T00 must not fetch or load a model).
2. install.sh nvidia-smi hard gate not a blocker; GPU verified separately via `/usr/lib/wsl/lib/nvidia-smi` (RTX 4090 + RTX 3080 visible through WSL passthrough; not on default PATH).
3. release/dev presets + `-DCMAKE_CUDA_COMPILER` / `-DCUDAToolkit_ROOT` overrides pointing at the private toolkit (presets do not set these; only the install preset does).
4. **Extra `libcublas.so -> libcublas.so.13` symlink.** install.sh's `ensure_link` list (L480-482) omits it; `find_library(NAMES cublas)` cannot match `libcublas.so.13`, so `CUDA::cublas` (linked by `qwengine-ablate`, apps/CMakeLists.txt L31) is unfindable on a clean host with no system CUDA. The first build attempt failed hard exactly here (`CMake Error at apps/CMakeLists.txt:31 ... Target "qwengine-ablate" links to: CUDA::cublas but the target was not found`). **Potential stock-installer finding for the backlog — NOT fixed in T00.**

## Deferrals (explicit, per "undocumented skip = FAIL")

- The 7 registered stock suites were **not executed**: they are mixed suites without QA01 labels/allowlists; `execution.md` forbids a mixed suite's model-loading subcase before QA04; `test_loop`/`test_vision_mrope` contain conditional model/adapter load paths and `test_text_and_spec` runs inference on synthetic weights. Deferred to QA01 (classification/isolation) and QA04 (execution window).
- The model-free synthetic outcome for this gate is `t00_repro` (host-only, no CUDA, no model), executed on this same tree after commit `381d16a` — see `../381d16a/20261209T201344Z/`.
- T00-V02 (GPU stock smoke) remains **DEFERRED-LIVE** until QA04.

## Observations (recorded, not fixed in T00)

- `qwengine-profile --help` → `error: unknown arg: --help`; no-args run prints `error: config: cannot open /mnt/data/qwen4/nvfp4/config.json` (hardcoded default path) and exits 0 despite the error. Relevant to T09 (bootstrap routing).
- First-attempt exit code was masked by `tee` (no `pipefail`); later attempts use `set -o pipefail` and explicit `RC` capture.

## Files

- `build-script.sh` — authoritative build procedure (4 deviations documented in its header)
- `build.log` — full configure/build/listing/hash log (`T00_WSL_BUILD_DONE` at end)
- `metadata.log` — environment + help captures
- `manifest.json`, `tests.json` — structured records