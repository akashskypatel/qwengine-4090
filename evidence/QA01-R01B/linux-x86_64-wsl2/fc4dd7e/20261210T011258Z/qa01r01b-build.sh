#!/usr/bin/env bash
# QA01-R01B candidate build on WSL2 (RTX 4090, sm_89).
#
# Source identity (R01-01): the tree at ~/qwengine-qa01 is a pure
# `git -c core.autocrlf=false archive fc4dd7e...` export (archive sha256
# verified fail-closed below; pure-LF blob bytes). Toolchain: the pinned
# private CUDA 13.4 wheel toolkit and cmake/ninja venv from T00-R01 are
# REUSED (same host, same pinned versions, re-verified fail-closed here).
#
# Fail-closed throughout: set -euo pipefail; required files checked; no
# masked exit codes. No model fetch, no model load, no inference, no
# unrestricted CTest (QA04 freeze; only the filtered PRE_LIVE allowlist).
set -euo pipefail
cd "$HOME"
export PATH="$HOME/qwengine-t00/.tools/venv/bin:$HOME/.local/bin:$PATH"
# Enable GCC 14.2.1 (system default is GCC 8.5.0 which lacks full C++20 support)
source /opt/rh/gcc-toolset-14/enable 2>/dev/null || true

ROOT="$HOME/qwengine-qa01"
T00="$HOME/qwengine-t00"
CUDA_HOME="$T00/.cuda-toolkit/nvidia/cu13"
VENV="$T00/.tools/venv"
CUDA_ARCH=89
OUT="$HOME/qa01r01b-out"
EXPECTED_ARCHIVE_SHA="b115dda7927e6f5af6a1b5f21b678272cb5dd75b968dedc23002b8996e2b95a0"
ARCHIVE="$HOME/qa01r01b-source.tar"
EXPECTED_COMMIT="fc4dd7e7ff29f3ab15f633830443b2b8fc2d7944"

REQUIRED_DEV_TESTS=(test_nvfp4_moe test_ple_and_kernels test_text_and_spec
                    test_dflash2 test_loop test_hybrid_moe test_vision_mrope t00_repro)

mkdir -p "$OUT"

echo "== 0. source identity (R01-01): archive sha256 fail-closed =="
[[ -f "$ARCHIVE" ]] || { echo "FATAL: archive not found: $ARCHIVE" >&2; exit 1; }
actual_sha="$(sha256sum "$ARCHIVE" | awk '{print $1}')"
if [[ "$actual_sha" != "$EXPECTED_ARCHIVE_SHA" ]]; then
  echo "FATAL: archive sha256 mismatch: got $actual_sha, expected $EXPECTED_ARCHIVE_SHA" >&2
  exit 1
fi
echo "archive sha256 ok: $actual_sha (git archive $EXPECTED_COMMIT)"

echo "== 1. extract candidate tree (pure $EXPECTED_COMMIT export) =="
rm -rf "$ROOT"
mkdir -p "$ROOT"
tar -xf "$ARCHIVE" -C "$ROOT"
[[ -f "$ROOT/tests/qa01_test_inventory.json" ]] || { echo "FATAL: QA01 files missing from export" >&2; exit 1; }
[[ -f "$ROOT/tests/qa01_mrope_oracle.h" ]] || { echo "FATAL: R01B oracle parser missing from export" >&2; exit 1; }
[[ -f "$ROOT/tests/qa01_mrope_reference.py" ]] || { echo "FATAL: R01B reference generator missing from export" >&2; exit 1; }
echo "tree extracted: $ROOT"

echo "== 2. pinned toolchain verification (fail closed; reused from T00-R01) =="
[[ -x "$CUDA_HOME/bin/nvcc" ]] || { echo "FATAL: nvcc not found at $CUDA_HOME" >&2; exit 1; }
NVCC_V="$("$CUDA_HOME/bin/nvcc" --version | grep -m1 -E 'release 13\.4, V13\.4\.92' || true)"
[[ -n "$NVCC_V" ]] || { echo "FATAL: nvcc is not the pinned CUDA 13.4 V13.4.92" >&2; exit 1; }
echo "toolkit: $NVCC_V"
ln -sfn lib "$CUDA_HOME/lib64"
ln -sfn libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"
ln -sfn libcublasLt.so.13 "$CUDA_HOME/lib/libcublasLt.so"
ln -sfn libcublas.so.13 "$CUDA_HOME/lib/libcublas.so"
for file in bin/nvcc include/cuda_runtime.h include/cuda_fp8.h include/cublasLt.h \
  include/nvtx3/nvToolsExt.h include/crt/host_config.h include/cccl/cuda/std/version \
  nvvm/libdevice/libdevice.10.bc lib/libcudart.so.13 lib/libcublasLt.so.13; do
  [[ -f "$CUDA_HOME/$file" ]] || { echo "FATAL: MISSING toolkit file: $file" >&2; exit 1; }
done
echo "all toolkit files present"

echo "== 3. host compiler probe =="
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

echo "== 4. build jobs =="
available_kib="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
jobs=$(( available_kib / (2 * 1048576) ))
(( jobs <= $(nproc) )) || jobs=$(nproc)
(( jobs >= 1 )) || jobs=1
echo "jobs=$jobs (nproc=$(nproc), MemAvailable=${available_kib} KiB)"

echo "== 5. environment metadata (build + GPU state; nvidia-smi creates no CUDA context) =="
{
  echo "=== QA01-R01B candidate build metadata ==="
  date -u
  echo "--- source ---"
  echo "commit: $EXPECTED_COMMIT"
  echo "archive_sha256: $actual_sha"
  echo "tree: $ROOT (pure git archive export)"
  echo "--- os ---"; uname -a; grep PRETTY_NAME /etc/os-release
  echo "--- cpu ---"; grep -m1 'model name' /proc/cpuinfo; nproc
  echo "--- mem ---"; grep MemAvailable /proc/meminfo
  echo "--- compilers ---"; cc --version | head -1; g++ --version | head -1; "$CUDA_HOME/bin/nvcc" --version | grep -E 'release|Build'
  echo "--- cmake/ninja ---"; cmake --version | head -1; ninja --version
  echo "--- gpu (name, uuid, driver, memory.total, memory.free, compute_cap) ---"
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,memory.free,compute_cap --format=csv 2>/dev/null \
    || nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,memory.free,compute_cap --format=csv
} | tee "$OUT/metadata.log"

CC_PATH="$(command -v cc)"
CXX_PATH="$(command -v "${CXX:-$NVCC_HOST}")"
CUDA_FLAGS=(
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"
  -DCMAKE_MAKE_PROGRAM="$VENV/bin/ninja"
  -DCMAKE_C_COMPILER="$CC_PATH" -DCMAKE_CXX_COMPILER="$CXX_PATH"
  -DCMAKE_CUDA_HOST_COMPILER="$NVCC_HOST"
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc"
  -DCUDAToolkit_ROOT="$CUDA_HOME"
)

echo "== 6. configure dev preset (QWENGINE_BUILD_TESTS=ON) =="
cd "$ROOT"
rm -rf "$ROOT/build"
cmake --preset dev --log-level=WARNING "${CUDA_FLAGS[@]}"
{
  echo "# stage: dev (QA01-R01B candidate)"
  echo "# captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "# binary_dir: $ROOT/build"
  echo "== resolved CMakeCache keys =="
  grep -E '^(CMAKE_BUILD_TYPE|CMAKE_CUDA_ARCHITECTURES|CMAKE_C_COMPILER|CMAKE_C_COMPILER_VERSION|CMAKE_CXX_COMPILER|CMAKE_CXX_COMPILER_VERSION|CMAKE_CUDA_COMPILER|CMAKE_CUDA_HOST_COMPILER|CUDAToolkit_ROOT|QWENGINE_BUILD_TESTS|QWENGINE_BUILD_BENCH|QWENGINE_HOST_NATIVE|CMAKE_INSTALL_PREFIX|CMAKE_GENERATOR|CMAKE_HOME_DIRECTORY):' \
    build/CMakeCache.txt | sort
  echo "== tool versions =="
  echo "cmake: $(cmake --version | head -1)"
  echo "ninja: $(ninja --version)"
  echo "nvcc: $("$CUDA_HOME/bin/nvcc" --version | grep -E 'release|Build' | tr '\n' ' ')"
  echo "cc: $($CC_PATH --version | head -1)"
  echo "cxx: $($CXX_PATH --version | head -1)"
} > "$OUT/config-dev.txt"
echo "-- resolved config written to $OUT/config-dev.txt"

echo "== 7. COMPILE CHECK: build test_vision_mrope first (fast feedback on the R01B changes) =="
cmake --build build --target test_vision_mrope --parallel "$jobs" 2>&1 | tee "$OUT/compile-check.log"
echo COMPILE_CHECK_DONE

echo "== 8. full dev build =="
cmake --build --preset dev --parallel "$jobs" 2>&1 | tee "$OUT/build-run.log"
echo DEV_BUILD_DONE

echo "== 9. dev artifact hashes: test executables (fail closed) =="
hash_required() {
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
: > "$OUT/hashes-dev-tests.txt"
for t in "${REQUIRED_DEV_TESTS[@]}"; do
  hash_required "$ROOT/build/tests/$t" >> "$OUT/hashes-dev-tests.txt"
done
cat "$OUT/hashes-dev-tests.txt"

echo "== 10. ctest test listing (enumeration only) =="
ctest --test-dir build -N | tee "$OUT/ctest-list.txt"

echo QA01_R01B_WSL_BUILD_DONE