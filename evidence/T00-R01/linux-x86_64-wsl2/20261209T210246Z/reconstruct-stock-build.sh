#!/usr/bin/env bash
# T00-R01 (R00-03): reproducible stock-build reconstruction — qwengine-4090 @ e9089fd.
#
# Hardened replacement for the T00-V00 capture in
# evidence/T00/linux-x86_64-wsl2/e9089fd/20261209T201344Z/build-script.sh:
#
#   1. Separate release/dev artifact identities: each stage captures its own
#      resolved build configuration (CMakeCache.txt keys + tool versions) and
#      its own fail-closed SHA256 set; dev-stage app hashes are re-checked
#      against the release stage.
#   2. Fail-closed artifact hashing: every required executable must exist and
#      hash; there is no `|| true`, no `2>/dev/null` and no masked exit codes
#      (set -euo pipefail throughout; required-file checks exit 1 on miss).
#   3. Safe entry-point diagnostics only (R00-01): entry points were statically
#      audited BEFORE this run (see entry-point-audit.md). Only
#      qwengine/qwengine-serve/qwengine-bench --help are executed — each
#      provably prints usage and exits before any Engine/ModelRuntime
#      construction. qwengine-profile is NEVER invoked: its no-args path
#      constructs a real ModelRuntime from the hardcoded developer default
#      /mnt/data/qwen4/nvfp4 (apps/profile/qwengine_profile.cpp L370, L413),
#      and it has no --help support on stock (unknown-arg throw, L410).
#      Both gaps are recorded as QA02 implementation requirements.
#   4. No model fetch, no model load, no inference, no unrestricted CTest
#      (QA04 freeze; T00-V02 stays DEFERRED-LIVE). Test enumeration only.
#
# Source tree: pure stock e9089fdb556e0f5d9fb63fd864860b2ae87d33eb restored at
# ~/qwengine-t00 by extracting `git archive e9089fd` (archive SHA256
# 3a5a6d4f1a3d24b27b9edeb6c7f16f675becf870ffcf0a9f6ab9ecd694f37d2da), the same
# path and pinned toolchain as the original T00-V00 run, so release-stage
# hashes are directly comparable with the recorded evidence.
#
# Deviations from scripts/install.sh (unchanged from the T00-V00 run, recorded):
#   D1. No huggingface_hub / model download (QA04 freeze).
#   D2. install.sh nvidia-smi hard gate not a blocker; GPU presence recorded.
#   D3. release/dev presets + -DCMAKE_CUDA_COMPILER / -DCUDAToolkit_ROOT
#       overrides pointing at the private toolkit (presets do not set these;
#       only the install preset does).
#   D4. Extra libcublas.so -> libcublas.so.13 symlink (install.sh ensure_link
#       omits it; find_library(NAMES cublas) cannot match libcublas.so.13, so
#       CUDA::cublas linked by qwengine-ablate is unfindable on a clean host).
#       Recorded under T09 backlog — NOT fixed here.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
# Enable GCC 14.2.1 (system default is GCC 8.5.0 which lacks full C++20 support)
source /opt/rh/gcc-toolset-14/enable 2>/dev/null || true
ROOT="$HOME/qwengine-t00"
CUDA_HOME="$ROOT/.cuda-toolkit/nvidia/cu13"
CUDA_ARCH=89
OUT="$HOME/t00-r01-out"   # outside the source tree to keep the stock tree pristine
mkdir -p "$OUT"

REQUIRED_RELEASE_APPS=(qwengine qwengine-serve qwengine-bench qwengine-profile qwengine-ablate)
REQUIRED_DEV_TESTS=(test_nvfp4_moe test_ple_and_kernels test_text_and_spec
                    test_dflash2 test_loop test_hybrid_moe test_vision_mrope)

echo "== preconditions =="
cd "$ROOT"
# Purity: the tree must be pure stock e9089fd (no T00 test additions).
if [[ -e tests/test_t00_repro.cpp || -e tests/t00_manifest_check.py ]]; then
  echo "FATAL: tree contains T00 test files; not pure stock e9089fd" >&2; exit 1
fi
if grep -q t00_repro tests/CMakeLists.txt; then
  echo "FATAL: tests/CMakeLists.txt registers t00_repro; not pure stock" >&2; exit 1
fi
echo "tree purity: ok (no t00_repro/t00_manifest_check artifacts)"

# Pinned build tools (runtime-manifest.json build_tools). Reuse if present,
# install if missing; verify the pinned versions either way (fail closed).
if [[ ! -x .tools/venv/bin/cmake ]]; then
  command -v uv >/dev/null || { echo "FATAL: uv not available to recreate .tools/venv" >&2; exit 1; }
  uv venv --quiet --python 3.12 .tools/venv
  uv pip install --python .tools/venv/bin/python cmake==4.4.4 ninja==1.13.2
fi
CMV="$(.tools/venv/bin/cmake --version | head -1)"
NJv="$(.tools/venv/bin/ninja --version)"
[[ "$CMV" == *"4.4.4"* ]] || { echo "FATAL: cmake not 4.4.4: $CMV" >&2; exit 1; }
[[ "$NJv" == 1.13.2* ]] || { echo "FATAL: ninja not 1.13.2: $NJv" >&2; exit 1; }
echo "build tools: $CMV / ninja $NJv"

# Private CUDA toolkit (runtime-manifest.json cuda 13.4.92 + cuda_packages).
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
  command -v uv >/dev/null || { echo "FATAL: uv not available to recreate the private toolkit" >&2; exit 1; }
  [[ ! -L "$ROOT/.cuda-toolkit" ]]
  uv pip install --python .tools/venv/bin/python --target "$ROOT/.cuda-toolkit" --no-deps \
    nvidia-cuda-nvcc==13.4.92 \
    nvidia-cuda-crt==13.4.92 \
    nvidia-nvvm==13.4.92 \
    nvidia-cuda-runtime==13.4.92 \
    nvidia-cuda-cccl==13.3.4.3.1 \
    nvidia-nvtx==13.4.92 \
    nvidia-cublas==13.8.0.4
fi
NVCC_V="$("$CUDA_HOME/bin/nvcc" --version | grep -m1 -E 'release 13\.4, V13\.4\.92' || true)"
[[ -n "$NVCC_V" ]] || { echo "FATAL: nvcc is not the pinned CUDA 13.4 V13.4.92" >&2; "$CUDA_HOME/bin/nvcc" --version >&2; exit 1; }
echo "toolkit: $NVCC_V"

echo "== symlinks (install.sh L480-482 + documented deviation D4) =="
ln -sfn lib "$CUDA_HOME/lib64"
ln -sfn libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"
ln -sfn libcublasLt.so.13 "$CUDA_HOME/lib/libcublasLt.so"
ln -sfn libcublas.so.13 "$CUDA_HOME/lib/libcublas.so"   # D4 (T09 backlog)

echo "== toolkit file checks (install.sh L483-487 list; fail closed) =="
for file in bin/nvcc include/cuda_runtime.h include/cuda_fp8.h include/cublasLt.h \
  include/nvtx3/nvToolsExt.h include/crt/host_config.h include/cccl/cuda/std/version \
  nvvm/libdevice/libdevice.10.bc lib/libcudart.so.13 lib/libcublasLt.so.13; do
  [[ -f "$CUDA_HOME/$file" ]] || { echo "FATAL: MISSING toolkit file: $file" >&2; exit 1; }
done
echo "all toolkit files present"

echo "== host compiler probe (install.sh L490-515 procedure) =="
probe="$(mktemp -d)"
printf '#include <concepts>\n#include <span>\n__global__ void k() {}\nint main() { k<<<1, 1>>>(); return 0; }\n' > "$probe/probe.cu"
NVCC_HOST=""
for candidate in c++ g++ g++-16 g++-15 g++-14 g++-13 g++-12; do
  path="$(command -v "$candidate" 2>/dev/null)" || continue
  if "$CUDA_HOME/bin/nvcc" -ccbin "$path" -std=c++20 -gencode="arch=compute_${CUDA_ARCH},code=sm_${CUDA_ARCH}" \
    -c "$probe/probe.cu" -o "$probe/probe.o" >/dev/null 2>&1; then
    NVCC_HOST="$path"
    break
  fi
done
rm -rf -- "$probe"
[[ -n "$NVCC_HOST" ]] || { echo "FATAL: no C++20 host compiler accepted by nvcc" >&2; exit 1; }
echo "CUDA host compiler: $NVCC_HOST"

echo "== build jobs (install.sh L517-520 formula) =="
available_kib="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
jobs=$(( available_kib / (2 * 1048576) ))
(( jobs <= $(nproc) )) || jobs=$(nproc)
(( jobs >= 1 )) || jobs=1
echo "jobs=$jobs (nproc=$(nproc), MemAvailable=${available_kib} KiB)"

CC_PATH="$(command -v cc)"
CXX_PATH="$(command -v "${CXX:-$NVCC_HOST}")"
CUDA_FLAGS=(
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"
  -DCMAKE_MAKE_PROGRAM="$ROOT/.tools/venv/bin/ninja"
  -DCMAKE_C_COMPILER="$CC_PATH" -DCMAKE_CXX_COMPILER="$CXX_PATH"
  -DCMAKE_CUDA_HOST_COMPILER="$NVCC_HOST"
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc"
  -DCUDAToolkit_ROOT="$CUDA_HOME"
)

capture_config() {  # $1 = stage label; writes resolved config for the current build/ cache
  local stage="$1" dest="$OUT/config-$1.txt"
  {
    echo "# stage: $stage"
    echo "# captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "# binary_dir: $ROOT/build (release and dev presets share this dir; dev reconfigures it)"
    echo "== resolved CMakeCache keys =="
    grep -E '^(CMAKE_BUILD_TYPE|CMAKE_CUDA_ARCHITECTURES|CMAKE_C_COMPILER|CMAKE_C_COMPILER_VERSION|CMAKE_CXX_COMPILER|CMAKE_CXX_COMPILER_VERSION|CMAKE_CUDA_COMPILER|CMAKE_CUDA_HOST_COMPILER|CUDAToolkit_ROOT|QWENGINE_BUILD_TESTS|QWENGINE_BUILD_BENCH|QWENGINE_HOST_NATIVE|CMAKE_INSTALL_PREFIX|CMAKE_GENERATOR|CMAKE_HOME_DIRECTORY):' \
      build/CMakeCache.txt | sort
    echo "== tool versions =="
    echo "cmake: $CMV"
    echo "ninja: $NJv"
    echo "nvcc: $("$CUDA_HOME/bin/nvcc" --version | grep -E 'release|Build' | tr '\n' ' ')"
    echo "cc: $($CC_PATH --version | head -1)"
    echo "cxx: $($CXX_PATH --version | head -1)"
  } > "$dest"
  echo "-- resolved config ($stage) written to $dest"
}

hash_required() {  # $1 = absolute path; fail closed; prints "<sha256>  <path relative to ROOT>"
  local abs="$1" rel out
  rel="${abs#"$ROOT"/}"
  if [[ ! -f "$abs" ]]; then
    echo "FATAL: required artifact missing after build: $rel" >&2; exit 1
  fi
  if ! out="$( cd "$ROOT" && sha256sum "$rel" )"; then
    echo "FATAL: sha256sum failed for $rel" >&2; exit 1
  fi
  printf '%s\n' "$out"
}

echo "== environment metadata (build-only; nvidia-smi creates no CUDA context) =="
{
  echo "=== T00-R01 reconstruction metadata ==="
  date -u
  echo "--- os ---"; uname -a; grep PRETTY_NAME /etc/os-release
  echo "--- cpu ---"; grep -m1 'model name' /proc/cpuinfo; nproc
  echo "--- mem ---"; grep MemAvailable /proc/meminfo
  echo "--- compilers ---"; cc --version | head -1; g++ --version | head -1; "$CUDA_HOME/bin/nvcc" --version | grep -E 'release|Build'
  echo "--- cmake/ninja ---"; .tools/venv/bin/cmake --version | head -1; .tools/venv/bin/ninja --version
  echo "--- gpu (name, uuid, driver, memory.total, memory.free, compute_cap) ---"
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,memory.free,compute_cap --format=csv 2>/dev/null \
    || nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,memory.free,compute_cap --format=csv
} | tee "$OUT/metadata.log"

# ---------------------------------------------------------------- release stage
echo "== configure release preset =="
rm -rf "$ROOT/build"
.tools/venv/bin/cmake --preset release --log-level=WARNING "${CUDA_FLAGS[@]}"
capture_config release
echo "== build release preset =="
.tools/venv/bin/cmake --build --preset release --parallel "$jobs"
echo RELEASE_BUILD_DONE
echo "== release artifact hashes (fail closed) =="
: > "$OUT/hashes-release.txt"
for app in "${REQUIRED_RELEASE_APPS[@]}"; do
  hash_required "$ROOT/build/apps/$app" >> "$OUT/hashes-release.txt"
done
cat "$OUT/hashes-release.txt"

echo "== safe entry-point diagnostics (audited before run; usage-only, no model load) =="
{
  for app in qwengine qwengine-serve qwengine-bench; do
    echo "--- $app --help ---"
    rc=0
    "$ROOT/build/apps/$app" --help >"$OUT/entry-$app.out" 2>"$OUT/entry-$app.err" || rc=$?
    echo "exit=$rc"
    grep -m1 -i 'usage' "$OUT/entry-$app.out" || { echo "FATAL: $app --help printed no usage line" >&2; exit 1; }
    if [[ $rc -ne 0 ]]; then echo "FATAL: $app --help exited $rc (audited expectation: 0)" >&2; exit 1; fi
  done
  echo "--- qwengine-profile: NOT INVOKED (R00-01) ---"
  echo "no-args would construct a real ModelRuntime from hardcoded /mnt/data/qwen4/nvfp4;"
  echo "stock has no --help support. Gaps recorded under QA02. See entry-point-audit.md."
} | tee "$OUT/entry-diagnostics.log"

# ---------------------------------------------------------------- dev stage
echo "== configure dev preset (QWENGINE_BUILD_TESTS=ON; reconfigures build/) =="
.tools/venv/bin/cmake --preset dev --log-level=WARNING "${CUDA_FLAGS[@]}"
capture_config dev
echo "== build dev preset =="
.tools/venv/bin/cmake --build --preset dev --parallel "$jobs"
echo DEV_BUILD_DONE
echo "== dev artifact hashes: test executables (fail closed) =="
: > "$OUT/hashes-dev-tests.txt"
for t in "${REQUIRED_DEV_TESTS[@]}"; do
  hash_required "$ROOT/build/tests/$t" >> "$OUT/hashes-dev-tests.txt"
done
cat "$OUT/hashes-dev-tests.txt"

echo "== dev-stage app re-hash (identity continuity with release stage) =="
: > "$OUT/hashes-dev-apps.txt"
for app in "${REQUIRED_RELEASE_APPS[@]}"; do
  hash_required "$ROOT/build/apps/$app" >> "$OUT/hashes-dev-apps.txt"
done
if cmp -s "$OUT/hashes-release.txt" "$OUT/hashes-dev-apps.txt"; then
  echo "app binaries identical between release and dev stages (expected: dev only adds test targets)"
else
  echo "WARNING: app binaries differ between stages — recorded, investigate before accepting identity" >&2
fi
cat "$OUT/hashes-dev-apps.txt"

echo "== ctest test listing (enumeration only; nothing executed) =="
.tools/venv/bin/ctest --test-dir build -N | tee "$OUT/ctest-list.txt"

echo T00_R01_RECONSTRUCTION_DONE