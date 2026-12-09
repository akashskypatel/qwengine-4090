#!/usr/bin/env bash
# T00: sync reproducer files into the WSL stock tree, rebuild dev preset,
# verify t00_repro is registered and passes on Linux.
set -u
cd ~ || exit 1
SRC="/mnt/c/Users/Akash/.traycer/worktrees/akashskypatel__qwengine-4090/traycer-qwengine-4090-dapper-sparrow-98d6792cc77b"
cp "$SRC/tests/test_t00_repro.cpp" "$SRC/tests/t00_manifest_check.py" "$SRC/tests/CMakeLists.txt" "$HOME/qwengine-t00/tests/" || { echo SYNC_FAIL; exit 1; }
echo SYNC_OK
cd "$HOME/qwengine-t00" || exit 1
source /opt/rh/gcc-toolset-14/enable
{
  .tools/venv/bin/cmake --preset dev --log-level=WARNING
  .tools/venv/bin/cmake --build --preset dev --parallel 6
} > ~/t00-repro-build.log 2>&1
echo "BUILD_RC=$?"
tail -4 ~/t00-repro-build.log
.tools/venv/bin/ctest --test-dir build -N > ~/t00-ctest-list-after.log 2>&1
cat ~/t00-ctest-list-after.log
.tools/venv/bin/ctest --test-dir build -R t00_repro --output-on-failure > ~/t00-repro-linux.log 2>&1
echo "REPRO_EXIT=$?"
cat ~/t00-repro-linux.log
echo T00_REPRO_LINUX_DONE