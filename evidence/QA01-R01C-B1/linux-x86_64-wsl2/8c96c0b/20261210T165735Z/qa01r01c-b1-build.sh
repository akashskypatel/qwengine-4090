#!/usr/bin/env bash
# QA01-R01C-B1 candidate build on WSL2 (RTX 4090, sm_89).
#
# Source identity: the tree at ~/qwengine-qa01r01c-b1 is a pure
# `git -c core.autocrlf=false archive 414d38b...` export (archive sha256
# verified fail-closed below; pure-LF blob bytes). QA01-R01C-B1 / C-05: the
# extraction is additionally BOUND to the verified archive through the new
# --bind-extract reference check (every file byte-identical, no additions/
# deletions/modifications). Toolchain: the pinned private CUDA 13.4 wheel
# toolkit and cmake/ninja venv from T00-R01 are REUSED; the venv tool
# identities are re-verified fail-closed against the committed identity pins
# (tests/qa01_b1_identity_pins.json — C-06 / B-11b).
#
# Fail-closed throughout: set -euo pipefail; required files checked; no
# masked exit codes. No model fetch, no model load, no inference, no
# unrestricted CTest (QA04 freeze). Builds the AFFECTED targets first
# (test_vision_mrope, test_loop, test_text_and_spec, qa01_oracle_host_test,
# qa01_dispatch_host_test) for fast feedback, then ALL targets so the
# filtered PRE_LIVE CTest run has its full registry (including the new
# qa01_fixture_identity_selftest entry).
set -euo pipefail
cd "$HOME"
export PATH="$HOME/qwengine-t00/.tools/venv/bin:$HOME/.local/bin:$PATH"
# Enable GCC 14.2.1 (system default is GCC 8.5.0 which lacks full C++20 support)
source /opt/rh/gcc-toolset-14/enable 2>/dev/null || true

ROOT="$HOME/qwengine-qa01r01c-b1"
T00="$HOME/qwengine-t00"
CUDA_HOME="$T00/.cuda-toolkit/nvidia/cu13"
VENV="$T00/.tools/venv"
CUDA_ARCH=89
OUT="$HOME/qa01r01c-b1-out"
EXPECTED_ARCHIVE_SHA="1a0ca2f6447e440a920f35b9cd95e419eb4c13eb9fe8b2c157007bdd1b1d4ee6"
ARCHIVE="/mnt/c/Users/Akash/AppData/Local/Temp/qa01r01c-b1-source.tar.gz"
EXPECTED_COMMIT="8c96c0b8ab38616bb0adb1c79adbbbde4b4e7e80"

mkdir -p "$OUT"

echo "== 0. source identity: archive sha256 fail-closed =="
[[ -f "$ARCHIVE" ]] || { echo "FATAL: archive not found: $ARCHIVE" >&2; exit 1; }
actual_sha="$(sha256sum "$ARCHIVE" | cut -d' ' -f1)"
if [[ "$actual_sha" != "$EXPECTED_ARCHIVE_SHA" ]]; then
  echo "FATAL: archive sha256 mismatch: got $actual_sha, expected $EXPECTED_ARCHIVE_SHA" >&2
  exit 1
fi
echo "archive sha256 ok: $actual_sha (git archive $EXPECTED_COMMIT)"

echo "== 1. extract candidate tree (pure $EXPECTED_COMMIT export) =="
rm -rf "$ROOT"
mkdir -p "$ROOT"
tar -xf "$ARCHIVE" -C "$ROOT"
[[ -f "$ROOT/tests/test_vision_mrope.cu" ]] || { echo "FATAL: test_vision_mrope.cu missing from export" >&2; exit 1; }
[[ -f "$ROOT/tests/qa01_golden_fixture.h" ]] || { echo "FATAL: qa01_golden_fixture.h missing from export" >&2; exit 1; }
[[ -f "$ROOT/tests/qa01_oracle_host_test.cpp" ]] || { echo "FATAL: qa01_oracle_host_test.cpp missing from export" >&2; exit 1; }
[[ -f "$ROOT/tests/qa01_test_inventory.json" ]] || { echo "FATAL: QA01 inventory missing from export" >&2; exit 1; }
[[ -f "$ROOT/tests/qa01_suite_plans.h" ]] || { echo "FATAL: qa01_suite_plans.h missing from export (CA2-04)" >&2; exit 1; }
[[ -f "$ROOT/tests/qa01_dispatch_host_test.cpp" ]] || { echo "FATAL: qa01_dispatch_host_test.cpp missing from export (CA2-04)" >&2; exit 1; }
[[ -f "$ROOT/tests/qa01_bounded_file.h" ]] || { echo "FATAL: qa01_bounded_file.h missing from export (B1/C-08)" >&2; exit 1; }
[[ -f "$ROOT/tests/qa01_b1_identity_pins.json" ]] || { echo "FATAL: qa01_b1_identity_pins.json missing from export (B1)" >&2; exit 1; }
[[ -f "$ROOT/tests/qa01_fixture_identity.py" ]] || { echo "FATAL: qa01_fixture_identity.py missing from export (B1/C-08)" >&2; exit 1; }
grep -q '"version": 4' "$ROOT/tests/qa01_test_inventory.json" \
  || { echo "FATAL: inventory is not the B1 v4 schema" >&2; exit 1; }
grep -q 'SKIP_RETURN_CODE 3' "$ROOT/tests/CMakeLists.txt" \
  || { echo "FATAL: CMakeLists does not carry the reserved skip code (C-02)" >&2; exit 1; }
grep -q 'qa01_fixture_identity_selftest' "$ROOT/tests/CMakeLists.txt" \
  || { echo "FATAL: CMakeLists does not register the fixture identity selftest (B1)" >&2; exit 1; }
echo "tree extracted: $ROOT"

echo "== 1b. C-05 extraction binding: the extracted tree must match the VERIFIED archive =="
python "$ROOT/tests/qa01_reference_check.py" --mode source \
  --archive "$ARCHIVE" --expect-archive-sha256 "$EXPECTED_ARCHIVE_SHA" \
  --bind-extract "$ROOT" 2>&1 | tee "$OUT/source-identity.log"
echo "C-05 source identity (archive + extraction binding) verified"

echo "== 1c. C-06/B-11b tool identity: venv tools must match the committed pins =="
python - "$ROOT/tests/qa01_b1_identity_pins.json" <<'PYEOF' 2>&1 | tee "$OUT/tool-identity.log"
import hashlib, json, os, sys
pins = json.load(open(sys.argv[1], encoding="utf-8"))
tools = pins["qualification_host_tools"]
failed = False
for name, pin in (("cmake", tools["cmake"]), ("ctest", tools["ctest"]),
                  ("python_interpreter", tools["python_interpreter"])):
    configured = pin["configured_path"]
    if not os.path.exists(configured):
        print(f"FAIL: {name} configured path missing: {configured}")
        failed = True
        continue
    resolved = os.path.realpath(configured)
    h = hashlib.sha256(open(resolved, "rb").read()).hexdigest()
    ok = resolved == pin["resolved_path"] and h == pin["sha256"]
    print(f"{'ok  ' if ok else 'FAIL'}: {name}: configured={configured} resolved={resolved} sha256={h}")
    if not ok:
        print(f"      pin records resolved={pin['resolved_path']} sha256={pin['sha256']}")
        failed = True
sys.exit(1 if failed else 0)
PYEOF
echo "C-06/B-11b tool identities verified against the committed pins"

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
  echo "=== QA01-R01C-B1 candidate build metadata ==="
  date -u
  echo "--- source ---"
  echo "commit: $EXPECTED_COMMIT"
  echo "archive_sha256: $actual_sha"
  echo "tree: $ROOT (pure git archive export; C-05 extraction binding verified)"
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

echo "== 6. configure dev preset (SM89, QWENGINE_BUILD_TESTS=ON) =="
cd "$ROOT"
rm -rf "$ROOT/build"
cmake --preset dev --log-level=WARNING "${CUDA_FLAGS[@]}" 2>&1 | tee "$OUT/configure.log"
{
  echo "# stage: dev (QA01-R01C-B1 candidate)"
  echo "# captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "# binary_dir: $ROOT/build"
  echo "== resolved CMakeCache keys =="
  grep -E '^(CMAKE_BUILD_TYPE|CMAKE_CUDA_ARCHITECTURES|CMAKE_C_COMPILER|CMAKE_C_COMPILER_VERSION|CMAKE_CXX_COMPILER|CMAKE_CXX_COMPILER_VERSION|CMAKE_CUDA_COMPILER|CMAKE_CUDA_HOST_COMPILER|CUDAToolkit_ROOT|QWENGINE_BUILD_TESTS|QWENGINE_BUILD_BENCH|QWENGINE_HOST_NATIVE|CMAKE_INSTALL_PREFIX|CMAKE_GENERATOR|CMAKE_HOME_DIRECTORY):' \
    build/CMakeCache.txt | sort
  echo "== tool versions =="
  echo "cmake: $(cmake --version | head -1)"
  echo "ninja: $(ninja --version)"
  echo "nvcc: $("$CUDA_HOME/bin/nvcc" --version | grep -E 'release|Build' | tr '\n' ' ')"
} > "$OUT/config-dev.txt"
echo "-- resolved config written to $OUT/config-dev.txt"

echo "== 7. COMPILE CHECK: affected targets first (fast feedback) =="
cmake --build build --target test_vision_mrope test_loop test_text_and_spec qa01_oracle_host_test qa01_dispatch_host_test \
  --parallel "$jobs" 2>&1 | tee "$OUT/compile-check.log"
echo COMPILE_CHECK_DONE

echo "== 8. FULL build (all targets — the filtered PRE_LIVE registry needs them all) =="
cmake --build build --parallel "$jobs" 2>&1 | tee "$OUT/build-all.log"
echo FULL_BUILD_DONE

echo "== 9. dev artifact hashes (fail closed) =="
for artifact in build/tests/test_vision_mrope build/tests/qa01_oracle_host_test build/tests/test_loop \
                build/tests/test_text_and_spec build/tests/qa01_dispatch_host_test; do
  if [[ ! -f "$ROOT/$artifact" ]]; then
    echo "FATAL: required artifact missing after build: $artifact" >&2; exit 1
  fi
done
( cd "$ROOT" && sha256sum build/tests/test_vision_mrope build/tests/qa01_oracle_host_test build/tests/test_loop \
    build/tests/t00_repro build/tests/test_text_and_spec build/tests/qa01_dispatch_host_test ) | tee "$OUT/hashes-dev-tests.txt"

echo "== 9b. UBSan instrumentation check (B2-01 'if available') =="
{
  echo "=== host-test UBSan instrumentation ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  for binary in qa01_oracle_host_test qa01_dispatch_host_test; do
    if { nm "$ROOT/build/tests/$binary" 2>/dev/null | grep -q 'ubsan'; } || \
       { ldd "$ROOT/build/tests/$binary" 2>/dev/null | grep -q 'ubsan'; }; then
      echo "$binary: UBSan-INSTRUMENTED (ubsan symbols/runtime present)"
      nm "$ROOT/build/tests/$binary" 2>/dev/null | grep 'ubsan' | head -3 || true
    else
      echo "$binary: NOT instrumented (UBSan unavailable at configure)"
    fi
  done
} | tee "$OUT/ubsan-check.txt"

echo "== 10. ctest registry listing (enumeration only; B1 entries must appear) =="
ctest --test-dir build -N 2>/dev/null | tee "$OUT/ctest-list.txt" | tail -40
grep -E 'qa01_fixture_identity_selftest|qa01_dispatch_host_selftest|loop\.oracle_negative|vision_fixture_mock|qa01_oracle_host_selftest' "$OUT/ctest-list.txt" \
  || { echo "FATAL: B1/registry entries missing from the CTest registry" >&2; exit 1; }

echo QA01_R01C_B1_WSL_BUILD_DONE
