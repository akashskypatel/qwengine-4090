#!/usr/bin/env bash
# T00-V00: stock build of qwengine-4090 @ e9089fd on Linux x86_64 (WSL2 ManyLinux).
# Replicates the documented toolchain procedure in scripts/install.sh (L458-532)
# using the pins from runtime-manifest.json.
#
# Deliberate deviations (to be recorded in the evidence manifest):
#   1. huggingface_hub / model download skipped: T00 must not fetch or load any
#      model (QA04 freeze; T00-V02 stays DEFERRED-LIVE).
#   2. install.sh nvidia-smi hard gate skipped as a blocker; GPU presence is
#      verified separately with /usr/lib/wsl/lib/nvidia-smi (WSL GPU passthrough)
#      and recorded before the build.
#   3. release/dev presets are used with -DCMAKE_CUDA_COMPILER and
#      -DCUDAToolkit_ROOT overrides pointing at the private toolkit, because the
#      presets themselves do not set those variables (only the install preset
#      does, and it builds to build-install/ with an install RPATH). The private
#      toolkit wheels, symlinks, file checks, host-compiler probe, and job-count
#      formula are identical to install.sh.
#   4. An extra libcublas.so -> libcublas.so.13 symlink is created (see the
#      symlink section): install.sh's ensure_link list omits it, and on this
#      clean WSL host (no system CUDA) CUDA::cublas is otherwise not found.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
# Enable GCC 14.2.1 (system default is GCC 8.5.0 which lacks full C++20 support)
source /opt/rh/gcc-toolset-14/enable 2>/dev/null || true
ROOT="$HOME/qwengine-t00"
CUDA_HOME="$ROOT/.cuda-toolkit/nvidia/cu13"
CUDA_ARCH=89

echo "== host =="
uname -a
cd "$ROOT"

echo "== venv + pinned build tools (runtime-manifest.json build_tools) =="
[[ -d "$ROOT/.tools/venv" ]] || uv venv --quiet --python 3.12 .tools/venv
PYTHON="$ROOT/.tools/venv/bin/python"
"$PYTHON" -V
uv pip install --python "$PYTHON" cmake==4.4.4 ninja==1.13.2
.tools/venv/bin/cmake --version | head -1
.tools/venv/bin/ninja --version

echo "== private CUDA toolkit (runtime-manifest.json cuda 13.4.92 + cuda_packages) =="
[[ ! -L "$ROOT/.cuda-toolkit" ]]
uv pip install --python "$PYTHON" --target "$ROOT/.cuda-toolkit" --no-deps \
  nvidia-cuda-nvcc==13.4.92 \
  nvidia-cuda-crt==13.4.92 \
  nvidia-nvvm==13.4.92 \
  nvidia-cuda-runtime==13.4.92 \
  nvidia-cuda-cccl==13.3.4.3.1 \
  nvidia-nvtx==13.4.92 \
  nvidia-cublas==13.8.0.4

echo "== symlinks (install.sh L480-482) =="
ln -sfn lib "$CUDA_HOME/lib64"
ln -sfn libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"
ln -sfn libcublasLt.so.13 "$CUDA_HOME/lib/libcublasLt.so"
# DEVIATION from install.sh: the nvidia-cublas wheel ships libcublas.so.13 without an
# unversioned symlink, and install.sh's ensure_link list does not create one. CMake
# find_library(NAMES cublas) cannot match libcublas.so.13, so CUDA::cublas (linked by
# qwengine-ablate, apps/CMakeLists.txt L31) is only found when a system CUDA toolkit
# supplies an unversioned libcublas.so. This clean WSL host has no system CUDA, so the
# same symlink install.sh makes for cudart/cublasLt is added here for cublas.
ln -sfn libcublas.so.13 "$CUDA_HOME/lib/libcublas.so"

echo "== toolkit file checks (install.sh L483-487) =="
for file in bin/nvcc include/cuda_runtime.h include/cuda_fp8.h include/cublasLt.h \
  include/nvtx3/nvToolsExt.h include/crt/host_config.h include/cccl/cuda/std/version \
  nvvm/libdevice/libdevice.10.bc lib/libcudart.so.13 lib/libcublasLt.so.13; do
  [[ -f "$CUDA_HOME/$file" ]] || { echo "MISSING: $file"; exit 1; }
done
echo "all toolkit files present"
"$CUDA_HOME/bin/nvcc" --version

echo "== host compiler probe (install.sh L490-515) =="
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
[[ -n "$NVCC_HOST" ]] || { echo "PROBE FAIL: no C++20 host compiler accepted by nvcc"; exit 1; }
echo "CUDA host compiler: $NVCC_HOST"
"$NVCC_HOST" --version | head -1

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

echo "== configure release preset =="
rm -rf "$ROOT/build"
.tools/venv/bin/cmake --preset release --log-level=WARNING "${CUDA_FLAGS[@]}"
echo "== build release preset =="
.tools/venv/bin/cmake --build --preset release --parallel "$jobs"
echo RELEASE_BUILD_DONE

echo "== configure dev preset (QWENGINE_BUILD_TESTS=ON) =="
.tools/venv/bin/cmake --preset dev --log-level=WARNING "${CUDA_FLAGS[@]}"
echo "== build dev preset =="
.tools/venv/bin/cmake --build --preset dev --parallel "$jobs"
echo DEV_BUILD_DONE

echo "== ctest test listing (no tests executed) =="
.tools/venv/bin/ctest --test-dir build -N

echo "== server smoke: --help only (no model load) =="
build/apps/qwengine-serve --help >/dev/null && echo "qwengine-serve --help ok"

echo "== artifact hashes =="
sha256sum build/apps/qwengine-serve build/apps/qwengine-bench 2>/dev/null || true
find build/tests -maxdepth 1 -type f -executable -print0 2>/dev/null | xargs -0 -r sha256sum || true
echo T00_WSL_BUILD_DONE